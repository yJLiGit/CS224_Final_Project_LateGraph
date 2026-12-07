"""Streaming evaluation of how repair policies cope with late test events.

Protocol (PyG's TGN evaluation with a second clock added):
  * the test events are processed step by step, step j covering the occurrence times [T_j, T_{j+1}) (data.BatchGrid)
  * when step j is scored, the system has received exactly the events whose receipt step r_e is at most j
    (r_e is the first step with T_j > a_e, and never earlier than one step after the event's own step)
  * at step j, each policy turns what it has received into a memory and then scores the queries of step j, ranking the
    true destination against 100 random and 100 "historical" negatives (half of the latter from the user's past items)
  * all policies use the same trained weights, the same negatives and an occurrence-ordered neighbour store, so any
    difference between them comes from how they handle the memory alone

Policies
  oracle          every event on time (an upper bound that no deployed system can reach)
  exact           insert each late event into its own step and repair the dependency cone (= S*)
  replay          the state of exact, obtained by rolling back and replaying all updates after the earliest late event
  eps:<x>         epsilon-repair with threshold x
  khop:<K>        in the style of StreamTGN: recompute only nodes within K static hops of the late events' endpoints
  arrival         apply each late event when it arrives, as part of the current step (keeping its own timestamp)
  arrival_proc    like arrival, but the late event gets its arrival time as its timestamp
  drop            ignore every event that arrives after its step
  buffer:<h>      hold events back for h hours (a watermark), then apply them in occurrence order
  A suffix @H keeps a journal of only H steps (older late events are applied on arrival), for example exact@20.
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .data import BatchGrid
from .memory import EventTable, RetroactiveTGNMemory, khop_mask_for
from .neighbors import TimeOrderedNeighborStore


def _no_ids() -> torch.Tensor:
    """An empty tensor for event ids."""
    return torch.empty(0, dtype=torch.long)


# ------------------------------------------------------------------------------------------------- stream setup
@dataclass
class StreamSetup:
    """Everything the streaming evaluation needs to know about a stream with two clocks: the step grid and the event
    table, each event's own step (by occurrence time) and receipt step (by arrival time), the events belonging to and
    received at each step, which events are late, each step's queries, and the amendments (SEC Form 4/A)."""
    stream: object
    grid: BatchGrid
    table: EventTable
    arrival: torch.Tensor
    own: torch.Tensor                 # [E] step the event belongs to (-1: history)
    recv: torch.Tensor                # [E] step at which it is received (-1: history)
    batches: list                     # step -> ids of the events that belong to it
    arrivals: list                    # step -> ids of the events received then (only steps < J)
    late: torch.Tensor                # [E] bool: received later than the step after its own
    info: dict = field(default_factory=dict)
    queries: list = None              # step -> ids of the events used as queries (by default all events of the step)
    replaces: dict = None             # amended version -> the version it supersedes (SEC Form 4/A)
    is_new: torch.Tensor = None       # [E] bool: this event is an amended version
    is_old: torch.Tensor = None       # [E] bool: a later amendment supersedes this event


def make_setup(S, arrival: torch.Tensor, bq: int = 200, max_steps=None, start=None, grid=None, replaces=None,
               dedupe_queries=False) -> StreamSetup:
    """Build the ``StreamSetup`` of stream ``S`` with arrival times ``arrival``: steps of ``bq`` events starting at
    ``start`` (by default the test period; at most ``max_steps`` steps, unless an explicit ``grid`` is given), each
    event's own step and receipt step (the first step whose predictions may use it), and the events of every step.
    ``replaces`` maps an amended version to the version it supersedes; ``dedupe_queries`` keeps one query per (user,
    item) pair and step."""
    start = S.test0 if start is None else start
    grid = grid if grid is not None else BatchGrid(S.t, start, bq, max_steps)
    E = S.num_events
    own = torch.full((E,), -1, dtype=torch.long)
    test = torch.arange(start, E)
    own[test] = grid.step_of_time(S.t[test])
    in_window = (own >= 0) & (own < grid.J)
    recv = torch.full((E,), -1, dtype=torch.long)
    recv[in_window] = grid.receipt_step(arrival[in_window], own[in_window])
    table = EventTable(S.src, S.dst, S.t, S.msg, own)
    ids = in_window.nonzero().view(-1)
    own_ids, recv_ids = own[ids], recv[ids]
    batches = [ids[own_ids == j] for j in range(grid.J)]
    arrivals = [ids[recv_ids == j] for j in range(grid.J)]
    late = torch.zeros(E, dtype=torch.bool)
    late[ids] = recv_ids > own_ids + 1
    lag = (recv_ids - own_ids - 1)[recv_ids > own_ids + 1]               # how many steps late each late event is
    info = dict(J=grid.J, test_events=int(ids.numel()), late_frac=float(late[ids].float().mean()),
                never_received=int((recv_ids >= grid.J).sum()),
                late_steps_median=float(lag.float().median()) if lag.numel() else 0.0,
                late_steps_p90=float(lag.float().quantile(0.9)) if lag.numel() else 0.0,
                late_steps_max=int(lag.max()) if lag.numel() else 0)
    is_new, is_old = torch.zeros(E, dtype=torch.bool), torch.zeros(E, dtype=torch.bool)
    if replaces:
        is_new[torch.tensor(list(replaces.keys()), dtype=torch.long)] = True
        is_old[torch.tensor(list(replaces.values()), dtype=torch.long)] = True
    queries = []
    for batch in batches:
        q = batch[~is_old[batch]]                                       # the ground truth: only final versions
        if dedupe_queries and q.numel():
            _, first = np.unique((S.src[q] * S.num_nodes + S.dst[q]).numpy(), return_index=True)
            q = q[torch.from_numpy(np.sort(first))]
        queries.append(q)
    info["queries"] = int(sum(q.numel() for q in queries))
    if replaces:
        info["amendments"] = len(replaces)
    return StreamSetup(S, grid, table, arrival, own, recv, batches, arrivals, late, info, queries, replaces, is_new, is_old)


def sample_negatives(S, setup: StreamSetup, n_neg=100, seed=1234):
    """For each step, ``[Q, n_neg]`` uniform negatives and ``[Q, n_neg]`` TGB-style negatives, half of the latter
    drawn from the user's items before the test period. The true item is never a negative."""
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_items = S.dst_max - S.dst_min + 1
    users, items = S.src[:S.test0].numpy(), S.dst[:S.test0].numpy()
    order = np.lexsort((items, users))
    users, items = users[order], items[order]
    distinct = np.r_[True, (users[1:] != users[:-1]) | (items[1:] != items[:-1])]
    users, items = users[distinct], items[distinct]
    bounds = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1, len(users)]
    past_items = {int(users[a]): items[a:b] for a, b in zip(bounds[:-1], bounds[1:])}
    uniform, historical = [], []
    for ev in setup.queries:
        pos = S.dst[ev]
        shift = torch.randint(1, n_items, (pos.numel(), n_neg), generator=gen)
        rand = (pos.view(-1, 1) - S.dst_min + shift) % n_items + S.dst_min
        hist = (pos.view(-1, 1) - S.dst_min + torch.randint(1, n_items, (pos.numel(), n_neg), generator=gen)) % n_items \
            + S.dst_min
        for i, (u, v) in enumerate(zip(S.src[ev].tolist(), pos.tolist())):
            seen = past_items.get(u)
            if seen is None:
                continue
            seen = seen[seen != v]
            k = min(len(seen), n_neg // 2)
            if k:
                hist[i, :k] = torch.from_numpy(rng.choice(seen, k, replace=False))
        uniform.append(rand)
        historical.append(hist)
    return uniform, historical


@torch.no_grad()
def score_pairs(model, mem: RetroactiveTGNMemory, store: TimeOrderedNeighborStore, events: EventTable,
                q_src: torch.Tensor, q_dst: torch.Tensor, now: int) -> torch.Tensor:
    """Link logits of the pairs ``(q_src[i], q_dst[i])`` at time ``now``, computed as the deployed model does: the
    memories in ``mem`` of the pairs' nodes and of their neighbours in ``store`` (last k by occurrence time), the
    model's embedding layer over this one-hop subgraph, and then its link decoder."""
    all_id, edge_index, e_id = store(torch.cat([q_src, q_dst]).unique())
    local = torch.empty(mem.num_nodes, dtype=torch.long)
    local[all_id] = torch.arange(all_id.numel())
    z = model.embed(mem.memory[all_id], mem.last_update[all_id], edge_index, events.t[e_id], events.msg[e_id], now=now,
                    n_id=all_id)
    return model.score(z[local[q_src]], z[local[q_dst]])


def warm_start(model, S, table: EventTable, store_size=None, horizon=None):
    """Memory and neighbour store after processing the history (training and validation events) in time order."""
    mem = RetroactiveTGNMemory.from_trained(model.memory, table, horizon=horizon)
    mem.warmup(0, S.test0)
    store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, store_size or model.cfg.n_neighbors)
    store.insert(torch.arange(S.test0))
    return mem, store


# ------------------------------------------------------------------------------------------------- the policies
class Policy:
    """One strategy for handling late events, named as in the module docstring (oracle, exact, replay, eps:<x>,
    khop:<K>, arrival, arrival_proc, drop, buffer:<h>, with an optional suffix @H for a journal of H steps). Each
    policy has its own memory and neighbour store, starting from ``base_mem`` and ``base_store``; ``step(j)`` brings
    them to the state where steps 0..j-1 are processed, using what the policy has received by step j, and counts the
    node updates and time spent."""

    def __init__(self, name: str, model, setup: StreamSetup, base_mem: RetroactiveTGNMemory, base_store):
        """The policy ``name`` on the stream ``setup``, starting from the memory ``base_mem`` and the neighbour store
        ``base_store`` as they are when the test period begins."""
        self.name, self.setup, self.model = name, setup, model
        spec, _, journal_steps = name.partition("@")
        self.kind, _, arg = spec.partition(":")
        self.arg = float(arg) if arg else None
        horizon = int(journal_steps) if journal_steps else None
        self.events = setup.table
        self.mem = RetroactiveTGNMemory.from_trained(model.memory, self.events, horizon=horizon).copy_state_from(base_mem)
        self.mem.horizon = horizon
        self.mem.normal_updates = 0
        self.store = base_store.clone()
        self.journaled = self.kind in ("exact", "replay", "eps", "khop")
        self.repair_updates, self.sec, self.fallback, self.repairs, self.skipped = 0, 0.0, 0, 0, 0
        self.max_window = 0
        if self.kind == "buffer":
            self.W = self.arg * 3600.0
            self.pending = _no_ids()
        if self.kind == "arrival_proc":                   # own clock copy: late events get new timestamps
            tb = setup.table
            self.events = EventTable(tb.src, tb.dst, tb.t.clone(), tb.msg, tb.step)
            self.mem.events = self.events
            self.store.key = self.store.key.clone()

    def _process(self, ev):
        """Apply the events ``ev`` as the next step, with no journal."""
        self.store.insert(ev)
        self.mem.advance(ev, journal=False)

    def step(self, j: int):
        """Bring the memory to the state where steps 0..j-1 are processed, using what this policy has received by
        step ``j``."""
        if j == 0:
            return
        started = time.perf_counter()
        su = self.setup
        received, own, replaces = su.arrivals[j], su.own, su.replaces
        if self.kind == "oracle":                          # with hindsight: every event on time and only final versions
            ev = su.batches[j - 1]
            if replaces:
                ev = ev[~su.is_old[ev]]
            self._process(ev)
        elif self.kind in ("arrival", "arrival_proc", "arrival_logfix"):
            if self.kind == "arrival_proc":
                late = received[own[received] < j - 1]
                if late.numel():
                    restamped = int(su.grid.T[j]) - 1
                    self.events.t[late] = restamped
                    self.events.key[late] = restamped * (1 << 22) + late
                    self.store.key[late] = self.events.key[late]
            if self.kind == "arrival_logfix" and replaces:  # amendments: remove the old version from the log only
                amended = received[su.is_new[received]]
                if amended.numel():
                    self.store.remove(torch.tensor([replaces[int(e)] for e in amended], dtype=torch.long))
            self._process(received)
        elif self.kind == "drop":
            self._process(received[own[received] == j - 1])
        elif self.kind == "buffer":
            self._buffer_step(j, received)
        else:                                              # exact, replay, eps and khop
            self._repair_step(j, received)
        self.sec += time.perf_counter() - started

    def _repair_step(self, j, received):
        """The journaled policies at step ``j``: put late events into their own steps (and delete the versions that
        amendments supersede), repair, then process step j-1 with the events that arrived on time."""
        su, own, replaces = self.setup, self.setup.own, self.setup.replaces
        delete = _no_ids()
        if replaces:                                       # an amendment supersedes an earlier version
            if not hasattr(self, "cancelled"):
                self.cancelled = torch.zeros(su.table.num_events, dtype=torch.bool)
            received = received[~self.cancelled[received]]
            amended = received[su.is_new[received]]
            if amended.numel():
                old = torch.tensor([replaces[int(e)] for e in amended], dtype=torch.long)
                held = self.store.alive[old]
                self.cancelled[old[~held]] = True          # not received yet: skip it when it arrives
                received = received[~self.cancelled[received]]
                delete = old[held]
                self.store.remove(delete)
        late, on_time = received[own[received] < j - 1], received[own[received] == j - 1]
        self.store.insert(received)
        extra = _no_ids()
        past_deletes = delete[own[delete] < j - 1] if delete.numel() else delete
        if late.numel() or past_deletes.numel():
            too_old, too_old_del = self.mem.edit(insert=late, delete=past_deletes)
            self.fallback += int(too_old.numel()) + int(too_old_del.numel())
            extra = too_old                                # older than the journal: applied now, as on arrival
            mask = None
            if self.kind == "khop":
                changed = torch.cat([late, past_deletes])
                k0 = int(own[changed].min())
                window = [self.mem.batch_events[k] for k in range(k0, j - 1) if k in self.mem.batch_events]
                seeds = torch.cat([self.events.src[changed], self.events.dst[changed]]).unique()
                mask = khop_mask_for(self.events, seeds, torch.cat(window) if window else changed, int(self.arg),
                                     self.mem.num_nodes)
            mode = {"exact": "exact", "replay": "replay", "eps": "eps", "khop": "khop"}[self.kind]   # KeyError = misspelt policy
            stats = self.mem.repair(mode, eps=self.arg or 0.0, khop_mask=mask)
            self.repair_updates += stats.recomputed
            self.skipped += stats.skipped
            self.repairs += 1
            self.max_window = max(self.max_window, stats.steps)
        self.mem.advance(torch.cat([on_time, extra]), journal=True)

    def _buffer_step(self, j, received):
        """The buffer policy at step ``j``: newly received events whose release time has passed are applied at once,
        the others are held, and held events that the window now releases are applied in occurrence order."""
        own, t = self.setup.own, self.events.t
        watermark = float(self.setup.grid.T[j]) - self.W
        previous_watermark = float(self.setup.grid.T[j - 1]) - self.W
        if received.numel():
            overdue = t[received].double() < previous_watermark     # past its release time: apply it now
            if bool(overdue.any()):
                self.mem.apply(received[overdue])
                self.store.insert(received[overdue])
            self.pending = torch.cat([self.pending, received[~overdue]])
        if self.pending.numel():
            ready = t[self.pending].double() < watermark
            ev, self.pending = self.pending[ready], self.pending[~ready]
            if ev.numel():
                ev = ev[torch.argsort(ev)]
                for b in torch.unique(own[ev]).tolist():   # release step by step, in occurrence order
                    self.mem.apply(ev[own[ev] == b])
                self.store.insert(ev)
        self.mem.step = j

    @property
    def total_updates(self):
        """The policy's compute: node updates of normal processing plus those spent in repairs."""
        return self.mem.normal_updates + self.repair_updates


# ------------------------------------------------------------------------------------------------- scoring
def _reciprocal_rank(neg, pos):
    """Reciprocal rank of each positive logit among its negatives, where ties count as one half."""
    return (1.0 / (1 + (neg > pos).sum(1) + 0.5 * (neg == pos).sum(1))).numpy()


def evaluate_stream(model, setup: StreamSetup, policies: list, negs_rand, negs_hist, ref: str = "exact",
                    log=print, log_every=25, strata: dict = None):
    """Run all ``policies`` side by side over the test steps and score every query. Returns ``(summary, arrays)``:
    per policy, the MRR against both kinds of negatives, the compute, the repairs and, relative to the policy
    ``ref``, the memory divergence, the top-1 agreement and the change of the logits; and the arrays per query."""
    S, J = setup.stream, setup.grid.J
    names = [p.name for p in policies]
    ref_i = names.index(ref) if ref in names else None
    acc = {n: dict(rr_r=[], rr_h=[], pos=[], top=[], div=[], agree=[], dlogit=[]) for n in names}
    started = time.time()
    for j in range(J):
        for p in policies:
            p.step(j)
        ev = setup.queries[j]
        if ev.numel() == 0:
            continue
        q_src, q_pos = S.src[ev], S.dst[ev]
        cand = torch.cat([q_pos.view(-1, 1), negs_rand[j], negs_hist[j]], 1)
        Q, C = cand.shape
        now = int(setup.grid.T[j])
        logits = {}
        for p in policies:
            lg = score_pairs(model, p.mem, p.store, p.events, q_src.repeat_interleave(C), cand.reshape(-1), now).view(Q, C)
            logits[p.name] = lg
            pos = lg[:, :1]
            a = acc[p.name]
            a["rr_r"].append(_reciprocal_rank(lg[:, 1:101], pos))
            a["rr_h"].append(_reciprocal_rank(lg[:, 101:], pos))
            a["pos"].append(pos.squeeze(1).numpy())
            a["top"].append(cand.gather(1, lg[:, :101].argmax(1, keepdim=True)).squeeze(1).numpy())   # top item's id
        if ref_i is not None:
            nodes = torch.cat([q_src, q_pos]).unique()
            ref_mem = policies[ref_i].mem.memory[nodes]
            for p in policies:
                a = acc[p.name]
                a["div"].append(float((p.mem.memory[nodes] - ref_mem).norm() / (ref_mem.norm() + 1e-12)))
                a["agree"].append(float((a["top"][-1] == acc[ref]["top"][-1]).mean()))
                a["dlogit"].append(float((logits[p.name] - logits[ref]).abs().mean()))
        if log and (j % log_every == 0 or j == J - 1):
            mrr = " ".join(f"{n}={np.concatenate(acc[n]['rr_r']).mean():.4f}" for n in names)
            log(f"[{time.time() - started:5.0f}s] step {j + 1}/{J} MRR {mrr}")
    oracle_updates = None
    for p in policies:
        if p.kind == "oracle":
            oracle_updates = p.mem.normal_updates
    summary, arrays = dict(info=setup.info, methods={}), {}
    for p in policies:
        a = acc[p.name]
        rr_r, rr_h = np.concatenate(a["rr_r"]), np.concatenate(a["rr_h"])
        s = dict(mrr=float(rr_r.mean()), mrr_hist=float(rr_h.mean()), total_updates=int(p.total_updates),
                 normal_updates=int(p.mem.normal_updates), repair_updates=int(p.repair_updates), sec=p.sec,
                 repairs=p.repairs, fallback=p.fallback, skipped=p.skipped, max_window=p.max_window)
        if oracle_updates:
            s["cost_x_normal"] = p.total_updates / oracle_updates
        if p.journaled:
            s["journal_MB"] = p.mem.journal_bytes() / 2**20
        if ref_i is not None:
            s.update(mem_div=float(np.mean(a["div"])), top1_agree=float(np.mean(a["agree"])),
                     dlogit=float(np.mean(a["dlogit"])))
        summary["methods"][p.name] = s
        arrays[f"rr_r__{p.name}"], arrays[f"rr_h__{p.name}"] = rr_r, rr_h
        arrays[f"pos__{p.name}"] = np.concatenate(a["pos"]).astype(np.float32)
        arrays[f"top__{p.name}"] = np.concatenate(a["top"]).astype(np.int32)
    arrays["query_event"] = torch.cat([b for b in setup.queries if b.numel()]).numpy()
    return summary, arrays


def in_transit_flags(setup: StreamSetup) -> np.ndarray:
    """For each query, in step order: whether its user has an event that already happened but has not arrived yet."""
    S, own, recv = setup.stream, setup.own, setup.recv
    late_ev = setup.late.nonzero().view(-1)
    pending_by_user = {}
    for u, o, r in zip(S.src[late_ev].numpy(), own[late_ev].numpy(), recv[late_ev].numpy()):
        pending_by_user.setdefault(int(u), []).append((int(o), int(r)))
    return np.array([any(o < j < r for o, r in pending_by_user.get(u, ()))
                     for j, ev in enumerate(setup.queries) for u in S.src[ev].tolist()], dtype=bool)
