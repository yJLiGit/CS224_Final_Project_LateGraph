"""Structural certificates for lazy deletion in noisy contractive memories, plus the Gaussian differential-privacy
conversions they rely on. They need neither the model nor any recomputation, only the record of which node was updated
with which partner in each step (under last-message aggregation).

In a noisy contractive memory, every update adds N(0, sigma^2 I) noise and contracts at rate rho in the inf-norm, and
memories are read through a clamp to [-1, 1]. Lazy deletion of an event from step k0 removes the event from the log
and the neighbour store and, once the request arrives, recomputes exactly (in O(1), from the journal) each endpoint
that has not been updated since k0, because no one has read its changed memory yet; everything else is left to the
noise. Let b_n bound the difference of node n's memory, in units of the diameter 2 of [-1, 1]: it is 1 where an
update's event, partner or last-update time differs, and becomes b_n <- rho * max(b_n, b_partner) at every other
update. Then the memories at any single later time are mu-GDP indistinguishable from exact deletion, with mu = (2
sqrt(d) / sigma) sqrt(W) and W = sum_n b_n^2. Since the whole trajectory from the request onward is a post-processing
of the memories at the request, the W at the request time covers all of it.
"""
import math

import numpy as np


def last_choice(src, dst, t, ev):
    """Numpy version of ``LastAggregator``: for each node of a step, the partner and id of its latest event (on ties,
    the larger event id)."""
    node, other, eid = np.r_[src[ev], dst[ev]], np.r_[dst[ev], src[ev]], np.r_[ev, ev]
    key = t[eid].astype(np.int64) * (1 << 22) + eid                         # same key as EventTable.key; exact in int64
    newest_first = np.argsort(-key, kind="stable")
    _, first = np.unique(node[newest_first], return_index=True)
    chosen = newest_first[first]
    return node[chosen], other[chosen], eid[chosen]


def affected_by_deletion(src, dst, t, ev, e):
    """The nodes whose update, in the step holding the events ``ev``, changes when event ``e`` is removed from that
    step (a subset of e's endpoints)."""
    before = last_choice(src, dst, t, ev)
    rest = ev[ev != e]
    after = last_choice(src, dst, t, rest) if rest.size else (np.empty(0, int),) * 3
    as_dict = lambda choice: {int(n): (int(o), int(x)) for n, o, x in zip(*choice)}
    old, new = as_dict(before), as_dict(after)
    return np.array(sorted(x for x in set(old) | set(new) if old.get(x) != new.get(x)), dtype=np.int64)


def lazy_deletion_bounds(choice, k0, affected, num_nodes, rho, gap, horizon, record=False):
    """Propagate the bounds of the module docstring after an event of step ``k0`` is deleted lazily; the request arrives
    after step ``k0 + gap``.

    ``choice[k] = (nodes, partners, events)`` describes step k (identical in both worlds for k > k0). Returns ``{w:
    W}`` with W = sum_n b_n^2, for w = 0 (at the request, once the idle endpoints have been recomputed) and for each
    w = 1..``horizon`` steps later. With ``record=True`` it also returns, under the same keys, the bound vector b (in
    units of the diameter) after each of those steps."""
    b = np.zeros(num_nodes)
    changed_time = np.zeros(num_nodes, dtype=bool)       # the worlds disagree on this node's last-update time
    idle = np.zeros(num_nodes, dtype=bool)               # an affected endpoint with no update since k0
    b[affected], changed_time[affected], idle[affected] = 1.0, True, True
    W, B = {}, {}

    def note(w):
        """Store W (and b) for the step w steps after the request."""
        W[w] = float(np.square(b).sum())
        if record:
            B[w] = b.copy()

    for k in range(k0 + 1, k0 + gap + horizon + 1):
        if k == k0 + gap + 1:                            # request time: recompute the idle endpoints in O(1)
            b[idle], changed_time[idle], idle[:] = 0.0, False, False
            note(0)
        nodes, partners, _ = choice[k]
        if nodes.size:
            hit = (b[nodes] > 0) | (b[partners] > 0) | changed_time[nodes]
            if hit.any():
                n, o = nodes[hit], partners[hit]
                b[n] = np.where(changed_time[n], 1.0, rho * np.maximum(b[n], b[o]))
            changed_time[nodes], idle[nodes] = False, False
        if k - (k0 + gap) > 0:
            note(k - (k0 + gap))
    if horizon < 1:                                      # nothing after the request: only the W at the request
        b[idle] = 0.0
        note(0)
    return (W, B) if record else W


def lazy_mu(W, d, sigma):
    """The mu of the lazy-deletion certificate: under the coupling, each node's last noisy update moves by at most 2
    b_n in every coordinate."""
    return 2.0 * math.sqrt(d) / sigma * math.sqrt(W)


def gdp_delta(eps, mu):
    """delta(eps) for mu-GDP, the exact trade-off of the Gaussian mechanism (Balle and Wang 2018; Dong, Roth and Su
    2022)."""
    if mu <= 0:
        return 0.0
    phi = lambda z: 0.5 * math.erfc(-z / math.sqrt(2))
    return phi(-eps / mu + mu / 2) - math.exp(eps) * phi(-eps / mu - mu / 2)


def gdp_mu_for(eps, delta):
    """The largest mu such that mu-GDP still implies (eps, delta)-DP (Dong, Roth and Su 2022, Corollary 2.13), found
    by bisection."""
    lo, hi = 1e-6, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if gdp_delta(eps, mid) <= delta:
            lo = mid
        else:
            hi = mid
    return lo


def lazy_idle_endpoints(src, dst, step, deleted, window_events, num_nodes):
    """The exact part of lazy deletion: within the window up to the request, the endpoints of the deleted events that
    had no update after the step of their first deleted event (so nobody, not even a later deleted event, has read
    their changed memory). Takes and returns torch long tensors."""
    import torch
    last = torch.full((num_nodes,), -1, dtype=torch.long)
    if window_events.numel():
        for side in (src, dst):
            last.scatter_reduce_(0, side[window_events], step[window_events], reduce="amax")
    first_deleted = torch.full((num_nodes,), torch.iinfo(torch.long).max, dtype=torch.long)
    for side in (src, dst):
        first_deleted.scatter_reduce_(0, side[deleted], step[deleted], reduce="amin")
    endpoints = torch.cat([src[deleted], dst[deleted]]).unique()
    return endpoints[last[endpoints] <= first_deleted[endpoints]]
