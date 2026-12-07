"""Delay models: every test event gets an arrival time ``a_e = t_e + d_e``, the second clock of the stream.

The JODIE datasets record only when an interaction took place, so the delay before it reaches the serving system has to
be simulated. Each model is deterministic for a given seed; delays are in seconds, with 0 meaning on time.

  rand       a share ``p`` of the events is late, by LogNormal(median ``med`` hours, ``sigma``)
  burst      ``outages`` outages of ``odur`` hours each; during an outage, the events of a random share ``ofrac`` of the
             users are held back until it ends (plus a short exponential tail)
  active     the most active share ``hubq`` of users (by activity before the test period) sends half of its events
             late (lognormal), so delays pile up on busy nodes
  offline    a share ``p`` of the users is offline and uploads its events every ``upload`` hours, like a phone syncing
  itemshard  a share ``p`` of the items sits on a slow shard, and half of their events are late (lognormal)
"""
import math

import numpy as np
import torch

HOUR = 3600.0
H = HOUR                                  # name used by the scripts


def make_delays(stream, kind: str, seed: int = 0, p: float = 0.2, med: float = 2.0, sigma: float = 1.0,
                outages: int = 4, odur: float = 3.0, ofrac: float = 0.5, hubq: float = 0.05, upload: float = 6.0,
                lo: int = None, hi: int = None) -> np.ndarray:
    """Delays in seconds (float64) of the events ``lo .. hi-1`` (by default the test period) under the delay model
    ``kind``."""
    lo = stream.test0 if lo is None else lo
    hi = stream.num_events if hi is None else hi
    rng = np.random.default_rng(seed)
    count = hi - lo
    t = stream.t[lo:hi].numpy().astype(np.float64)
    src, dst = stream.src[lo:hi].numpy(), stream.dst[lo:hi].numpy()
    delay = np.zeros(count)
    users = np.unique(stream.src[:stream.test0].numpy())          # every user seen before the test period

    def lognormal(n_late):
        """``n_late`` lognormal delays whose median is ``med`` hours."""
        return rng.lognormal(math.log(med * HOUR), sigma, n_late)

    def random_subset(population, size):
        """Boolean mask over the nodes that marks ``size`` members of ``population``, drawn without replacement."""
        mask = np.zeros(stream.num_nodes, bool)
        mask[rng.choice(population, size, replace=False)] = True
        return mask

    if kind == "none":
        return delay
    if kind == "rand":
        late = rng.random(count) < p
        delay[late] = lognormal(late.sum())
    elif kind == "active":
        activity = np.bincount(stream.src[:stream.test0].numpy(), minlength=stream.num_nodes)
        n_hubs = max(1, int(hubq * len(users)))
        hubs = np.zeros(stream.num_nodes, bool)
        hubs[users[np.argsort(-activity[users])][:n_hubs]] = True
        late = hubs[src] & (rng.random(count) < 0.5)
        delay[late] = lognormal(late.sum())
    elif kind == "burst":
        outage_starts = np.sort(rng.uniform(t.min(), t.max() - odur * HOUR, outages))
        for start in outage_starts:
            affected = random_subset(users, int(ofrac * len(users)))
            held = (t >= start) & (t < start + odur * HOUR) & affected[src]
            release = start + odur * HOUR - t[held]                # held until the outage is over ...
            delay[held] = np.maximum(delay[held], release + rng.exponential(60.0, held.sum()))   # ... with a small tail
    elif kind == "offline":
        offline = random_subset(users, int(p * len(users)))
        late = offline[src]
        phase = rng.uniform(0, upload * HOUR, stream.num_nodes)    # upload times of each user
        next_upload = np.ceil((t - phase[src]) / (upload * HOUR)) * upload * HOUR + phase[src]
        delay[late] = (next_upload - t)[late] + 1.0
    elif kind == "itemshard":
        items = np.arange(stream.dst_min, stream.dst_max + 1)
        slow = random_subset(items, max(1, int(p * len(items))))
        late = slow[dst] & (rng.random(count) < 0.5)
        delay[late] = lognormal(late.sum())
    else:
        raise ValueError(kind)
    return delay


def arrival_times(stream, delay: np.ndarray, lo: int = None) -> torch.Tensor:
    """Arrival time of every event: events before ``lo`` (by default the history) arrive on time, and events from
    ``lo`` on arrive at ``t + delay``, rounded up to whole seconds."""
    lo = stream.test0 if lo is None else lo
    arrival = stream.t.clone()
    span = slice(lo, lo + len(delay))
    arrival[span] = stream.t[span] + torch.from_numpy(np.ceil(delay)).long()
    return arrival
