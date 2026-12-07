"""RetroactiveTGNMemory: a PyG ``TGNMemory`` that can rewrite its past and then repair itself.

TGN gives each node a memory vector ``s_n`` and updates it event by event, in batches called steps:

    s_n  <-  F(s_n, s_o, e) = GRU([ s_n || s_o || x_e || phi(t_e - tau_n) ], s_n)          (PyG's eval semantics)

Here ``e`` is node n's latest event in the step, ``o`` the partner in that event and ``tau_n`` the time of n's previous
update. All updates of a step read the memory as it was *before* the step. If an event of an earlier step ``k0`` is
inserted (it came late), deleted (a privacy request) or amended (a corrected record), every later update that read a
changed memory is now wrong. These updates make up the dependency cone C:

    (n, k) in C,  k' > k,  update (m, k') reads s_n   =>   (m, k') in C .

The memory journals its last ``horizon`` steps, as an undo and redo log: for each update it stores the node, its
partner, the chosen event, and the memory before and after. Repair modes:

    exact     recompute just the updates inside the cone and copy every other result from the journal   (gives S*)
    replay    roll back to k0 and recompute all later updates (same result; the reference)
    auto      exact repair under a time budget (a share of the predicted replay time); if the cone proves too large,
              undo it and replay (repair_auto: same result, at most (1 + budget) x the cost of a replay)
    eps       like exact, but once a recomputed memory is within eps * ||old|| (relative L2) of its journal value,
              the old value is kept and the change stops there (endpoints of the edited events are always repaired)
    cert      eps-repair with a proven bound delta on the distance to exact repair (for contractive memories)
    khop      a fixed affected set in the style of StreamTGN: only the nodes in a given mask, such as K hops around
              the edit, are recomputed, and everything else is copied from the journal

Usage (inference only; train a plain TGNMemory and load its weights):

    mem = RetroactiveTGNMemory.from_trained(model.memory, events, horizon=None)
    mem.warmup(0, stream.test0)                     # replay the history in order
    mem.advance(step_events)                        # process the next step, journaled
    mem.edit(insert=late_events, delete=removed)    # rewrite the past (steps < mem.step)
    stats = mem.repair("exact")                     # correct the memory; returns the cost and the cone's size
    s, last_update = mem(n_id)                      # same interface as TGNMemory in eval mode
"""
import copy
import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from torch_geometric.nn import TGNMemory


def _no_ids() -> torch.Tensor:
    """An empty tensor for ids."""
    return torch.empty(0, dtype=torch.long)


class EventTable:
    """Every event an experiment can access (the original events plus, for instance, amended versions), indexed by
    event id. ``step[e]`` is the step that processes event e, decided by its occurrence time (-1 for the history)."""

    def __init__(self, src, dst, t, msg, step):
        """Sources, destinations, times, features and step of each event; ``key`` sorts events by time, then by id."""
        self.src, self.dst, self.t, self.msg, self.step = src.long(), dst.long(), t.long(), msg.float(), step.long()
        self.key = self.t * (1 << 22) + torch.arange(src.numel(), dtype=torch.long)   # strict total order

    @property
    def num_events(self):
        """Number of events in the table."""
        return int(self.src.numel())


@dataclass
class StepRecord:
    """Journal entry of one step: the nodes that were updated, with which event, and their memories before and after."""
    nodes: torch.Tensor          # [n] node ids, ascending
    other: torch.Tensor          # [n] partner in the chosen event
    eid: torch.Tensor            # [n] the node's chosen (latest) event this step
    pre_mem: torch.Tensor        # [n, d] memory before the step
    pre_lu: torch.Tensor         # [n] last update before the step
    post_mem: torch.Tensor       # [n, d] memory after the step
    post_lu: torch.Tensor        # [n] last update after the step
    slack: Optional[torch.Tensor] = None   # [n, d] |kept post_mem - F(pre)| for values an approximate repair kept


@dataclass
class RepairStats:
    """What a repair did and cost, as returned by ``RetroactiveTGNMemory.repair``: the window it covered, the node
    updates it recomputed out of all updates in the window (a replay's cost), the changes it skipped (eps- and
    delta-bounded repair) and the nodes whose memory changed."""
    k0: int = -1                 # earliest step repaired
    steps: int = 0               # number of steps in the window
    recomputed: int = 0          # node updates recomputed (the cost; for mode='exact', the size of the cone)
    window_updates: int = 0      # all node updates in the window (what a rollback and full replay costs)
    skipped: int = 0             # eps-repair: recomputed updates whose change was small enough to keep the old value
    max_skipped_change: float = 0.0   # eps-repair: largest skipped ||new - old|| (r in Prop. 2)
    changed_nodes: int = 0       # nodes whose final memory is not what it was before
    unrepairable: int = 0        # edits that fall before the journal's horizon
    extra: dict = field(default_factory=dict)


class _RepairAborted(Exception):
    """Raised in ``_repair_indexed`` once repair_auto's time budget is used up (memory and journal are already
    restored)."""


def _align(old: StepRecord, nodes, other, eid):
    """Line up the updates of a step (nodes, partners, events) with the journal record of that step. Returns the size
    of the record, each node's row in it, whether the node was updated in it, and whether that update used the same
    event and partner."""
    n_old = old.nodes.numel()
    if not n_old:
        absent = torch.zeros(nodes.numel(), dtype=torch.bool)
        return n_old, torch.zeros_like(nodes), absent, absent
    pos = torch.searchsorted(old.nodes, nodes).clamp(max=n_old - 1)
    in_old = old.nodes[pos] == nodes
    same = in_old & (old.eid[pos] == eid) & (old.other[pos] == other)
    return n_old, pos, in_old, same


def _skippable(new_m, new_l, old: StepRecord, n_old: int, pos, same, eps: float):
    """The test eps-repair applies to recomputed updates: an update may keep its journal value only if its event and
    partner are unchanged, its time is the same, and its new value lies within ``eps * ||old||`` (L2) of the old one.
    Returns the journal values, the L2 changes and the boolean mask of updates that may be skipped."""
    if n_old:
        allowed = same & (new_l == old.post_lu[pos])
        ref = old.post_mem[pos]
    else:                                                       # the step was empty before the edit
        allowed = torch.zeros(new_m.size(0), dtype=torch.bool)
        ref = new_m
    change = (new_m - ref).norm(dim=1)
    return ref, change, allowed & (change <= eps * ref.norm(dim=1))


class RetroactiveTGNMemory(TGNMemory):
    """PyG's ``TGNMemory`` plus a journal, so that past events can be inserted, deleted or amended and the memory
    then repaired (see the module docstring). For inference only: create it from a trained ``TGNMemory`` with
    ``from_trained``, process the history with ``warmup`` and each step with ``advance``; ``edit`` rewrites past
    steps and ``repair`` corrects the memory ('exact' recomputes only the dependency cone; also 'replay' and the
    approximations 'eps', 'cert' and 'khop'). Called with node ids, it returns (memory, last update) like
    ``TGNMemory`` in eval mode."""

    def __init__(self, *args, horizon: Optional[int] = None, clamp_dt: bool = True, **kwargs):
        """The arguments of PyG's ``TGNMemory``, plus ``horizon`` (how many steps the journal keeps; None keeps them
        all) and ``clamp_dt`` (use ``max(t_e - tau_n, 0)``, so an out-of-order event never gets a negative age)."""
        super().__init__(*args, **kwargs)
        self.horizon = horizon
        self.clamp_dt = clamp_dt
        self.events: Optional[EventTable] = None
        self.journal = {}                 # step -> its StepRecord
        self.batch_events = {}            # step -> sorted ids of the events that make up the step now
        self.step = 0                     # index of the next step to process
        self.pending = {}                 # step -> True if edit() changed it since the last repair
        self.normal_updates = 0           # node updates performed by advance() (normal processing)
        self.update_sec = 0.0             # time those updates took (to predict a replay's cost)
        self.pad_single_rows = True       # see compute_update (off only to reproduce the float32 problem)
        self.use_index = True             # repair visits only steps that read a changed memory (False: all)
        self.count_changed = True         # replay: copy the memory first to count the nodes it changes (for the
                                          # statistics; the copy and diff dominate a short replay at scale)
        self.cert_sup = 0.0               # after delta-bounded repairs: proven bound on |memory - exact deletion
                                          # of EVERY request so far|
        self.cert_norm_used = None        # norm of that bound (the cert_norm those repairs used)

    # ------------------------------------------------------------------------------------------- creating the memory
    @classmethod
    def from_trained(cls, memory: TGNMemory, events: EventTable, horizon: Optional[int] = None, clamp_dt=True):
        """An empty memory in eval mode that uses the weights of the trained ``memory`` (message module, aggregator,
        time encoder and updater) and reads the events in ``events``; ``horizon`` and ``clamp_dt`` work as in the
        constructor."""
        fresh = cls(memory.num_nodes, memory.raw_msg_dim, memory.memory_dim, memory.time_dim,
                    message_module=copy.deepcopy(memory.msg_s_module),
                    aggregator_module=copy.deepcopy(memory.aggr_module), horizon=horizon, clamp_dt=clamp_dt)
        fresh.gru = copy.deepcopy(memory.gru)           # the updater: GRUCell (TGN), RNNCell or a contractive cell
        fresh.to(memory.memory.dtype)                    # same precision as the trained module (float64 in tests)
        fresh.load_state_dict(memory.state_dict())
        fresh.requires_grad_(False)
        super(TGNMemory, fresh).train(False)            # plain eval mode (TGNMemory.train would flush the messages)
        fresh.reset_state()
        fresh.events = events
        return fresh

    def train(self, mode: bool = True):
        """Only eval mode is supported, since this memory is for inference: ``train(True)`` raises, and
        ``train(False)`` does not flush PyG's message store into the memory."""
        if mode:
            raise RuntimeError("RetroactiveTGNMemory is for inference; train a TGNMemory and load its weights")
        return super(TGNMemory, self).train(False)

    def reset_state(self):
        """Clear the memory (all zeros, last-update times 0) and the journal, and go back to step 0."""
        super().reset_state()
        self.journal, self.batch_events, self.pending = {}, {}, {}
        self.step, self.normal_updates, self.update_sec = 0, 0, 0.0
        self.cert_sup, self.cert_norm_used = 0.0, None

    def copy_state_from(self, other: "RetroactiveTGNMemory"):
        """Turn this memory into an independent copy of ``other`` (memory, journal, step and settings). Journal
        records are never modified in place (a repair swaps in new ones), so sharing them is safe."""
        self.memory.copy_(other.memory)
        self.last_update.copy_(other.last_update)
        self.journal, self.batch_events, self.pending = dict(other.journal), dict(other.batch_events), dict(other.pending)
        self.step, self.normal_updates, self.events = other.step, other.normal_updates, other.events
        self.update_sec = other.update_sec
        self.pad_single_rows, self.use_index = other.pad_single_rows, other.use_index
        self.cert_sup, self.cert_norm_used = other.cert_sup, other.cert_norm_used
        return self

    # ------------------------------------------------------------------------------------------- the update function F
    def choose(self, ev: torch.Tensor):
        """``LastAggregator`` behaviour: each node touched by the events ``ev`` is updated once, with its latest
        event (equal times go to the larger event id). Returns the nodes in sorted order, their partners and the
        chosen events."""
        E = self.events
        node = torch.cat([E.src[ev], E.dst[ev]])
        other = torch.cat([E.dst[ev], E.src[ev]])
        eid = torch.cat([ev, ev])
        newest_first = torch.argsort(E.key[eid], descending=True)
        _, first = np.unique(node[newest_first].numpy(), return_index=True)
        chosen = newest_first[torch.from_numpy(first)]
        return node[chosen], other[chosen], eid[chosen]

    @torch.no_grad()
    def compute_update(self, nodes, other, eid, mem=None, lu=None, return_msg=False):
        """The update F for a set of (node, partner, event) triples, reading the memory ``mem`` and the last updates
        ``lu`` (by default the current ones). Returns the new memories and last-update times (and, with ``return_msg``,
        the messages).

        Batch invariance: BLAS switches to another kernel for products with a single row, and in float32 the time
        encoding ``cos(w dt + b)`` of a large ``dt`` (``w dt ~ 1e6``, where neighbouring float32 values are 0.06
        apart) can then differ by up to 0.06. Updates of a single row are therefore padded to two rows. Recomputing a
        few rows may still round differently from the full step in the last float32 bits; ``BlockInvariantTGNMemory``
        (lategraph/blockinv.py), which pads every call to a multiple of a fixed block size, makes the two
        bit-identical."""
        mem = self.memory if mem is None else mem
        lu = self.last_update if lu is None else lu
        padded = nodes.numel() == 1 and self.pad_single_rows
        if padded:
            nodes, other, eid = nodes.repeat(2), other.repeat(2), eid.repeat(2)
        E = self.events
        when = E.t[eid]
        dt = when - lu[nodes]
        if self.clamp_dt:
            dt = dt.clamp(min=0)
        msg = self.msg_s_module(mem[nodes], mem[other], E.msg[eid].to(mem.dtype), self.time_enc(dt.to(mem.dtype)))
        new_mem = self.gru(msg, mem[nodes])
        new_lu = torch.maximum(when, lu[nodes]) if self.clamp_dt else when
        if padded:
            new_mem, new_lu, msg = new_mem[:1], new_lu[:1], msg[:1]
        return (new_mem, new_lu, msg) if return_msg else (new_mem, new_lu)

    def _write(self, nodes, new_mem, new_lu):
        """Write new memories and last-update times for ``nodes``."""
        self.memory[nodes] = new_mem
        self.last_update[nodes] = new_lu

    # ------------------------------------------------------------------------------------------- processing the stream
    @torch.no_grad()
    def warmup(self, lo: int, hi: int, batch_size: int = 200):
        """Process the events ``lo .. hi-1`` in time order, in fixed batches, without journaling them (used for the
        history)."""
        for begin in range(lo, hi, batch_size):
            nodes, other, eid = self.choose(torch.arange(begin, min(begin + batch_size, hi)))
            self._write(nodes, *self.compute_update(nodes, other, eid))

    @torch.no_grad()
    def apply(self, ev: torch.Tensor) -> int:
        """One round of updates with the events ``ev``, with no journal and without advancing the step (for policies
        that run several rounds within a step, such as a buffer that releases held events in order). Returns the
        number of node updates."""
        if ev.numel() == 0:
            return 0
        nodes, other, eid = self.choose(ev.long())
        self._write(nodes, *self.compute_update(nodes, other, eid))
        self.normal_updates += int(nodes.numel())
        return int(nodes.numel())

    @torch.no_grad()
    def advance(self, ev: torch.Tensor, journal: bool = True) -> int:
        """Process step ``self.step`` with the events ``ev`` (every event the policy applies in this step) and write
        the step to the journal. Returns the number of node updates."""
        k = self.step
        ev = torch.sort(ev.long()).values if ev.numel() else ev.long()
        self.batch_events[k] = ev
        if ev.numel():
            started = time.perf_counter()
            nodes, other, eid = self.choose(ev)
            pre_m, pre_l = self.memory[nodes].clone(), self.last_update[nodes].clone()
            new_mem, new_lu = self.compute_update(nodes, other, eid)
            self._write(nodes, new_mem, new_lu)
            self.update_sec += time.perf_counter() - started
        else:
            nodes = other = eid = _no_ids()
            pre_m = new_mem = self.memory.new_empty(0, self.memory_dim)
            pre_l = new_lu = _no_ids()
        if journal:
            self.journal[k] = StepRecord(nodes, other, eid, pre_m, pre_l, new_mem, new_lu)
        self.step += 1
        self.normal_updates += int(nodes.numel())
        if self.horizon is not None:                     # drop the steps that fall outside the horizon
            for expired in [s for s in self.journal if s < self.step - self.horizon]:
                del self.journal[expired]
                self.batch_events.pop(expired, None)
        return int(nodes.numel())

    # ------------------------------------------------------------------------------------------- editing the past
    def oldest_repairable_step(self) -> int:
        """Oldest step the journal still holds; an edit of an older step cannot be repaired."""
        return min(self.journal) if self.journal else self.step

    def edit(self, insert: torch.Tensor = None, delete: torch.Tensor = None):
        """Change the events of past steps (inserted events join their step, deleted events leave it). Returns
        ``(unrepairable_insert, unrepairable_delete)``: the events whose step is older than the journal, which the
        caller has to handle, for instance by applying late events right away."""
        oldest = self.oldest_repairable_step()
        unrepairable = {"insert": _no_ids(), "delete": _no_ids()}
        for kind, ev in (("insert", insert), ("delete", delete)):
            if ev is None or ev.numel() == 0:
                continue
            ev = ev.long()
            steps = self.events.step[ev]
            assert bool((steps < self.step).all()), "edit() changes the past; steps >= mem.step have not been processed"
            repairable = steps >= oldest
            unrepairable[kind] = ev[~repairable]
            for k in torch.unique(steps[repairable]).tolist():
                current = self.batch_events.get(k, _no_ids())
                changed = ev[repairable][steps[repairable] == k]
                if kind == "insert":
                    self.batch_events[k] = torch.unique(torch.cat([current, changed]))
                else:
                    self.batch_events[k] = current[~torch.isin(current, changed)]
                self.pending[k] = True
        return unrepairable["insert"], unrepairable["delete"]

    # ------------------------------------------------------------------------------------------- repairing
    @torch.no_grad()
    def repair(self, mode: str = "exact", eps: float = 0.0, khop_mask: Optional[torch.Tensor] = None,
               hook=None, delta: float = None, rho: float = None, cert_norm: str = "l2", memo: bool = False,
               batch_exact: bool = False, bound: str = "rho") -> RepairStats:
        """Repair the memory after ``edit()``.

        The modes exact, eps and khop rely on the step index (``_repair_indexed``) and visit only the steps that contain
        an edit or read a changed memory. 'replay', a ``hook`` or ``use_index=False`` go through every step of the
        window (``_repair_walk``); both paths produce bit-identical memories and journals (tests/test_index.py). The
        callback ``hook(k, nodes, other, eid, skipped, skip_diff, mem, lu)`` runs once per step, before the new values
        are written (``mem`` and ``lu`` still hold the memory from before the step); certificates use it.

        mode='cert' is delta-certified eps-repair, for an update that provably contracts in the inf-norm with constant
        ``rho`` (for example ``ContractiveRNNCell``): a change may only be skipped while the propagated error bound
        ``b_n <- rho * max(b_n, b_partner) + skipped change`` stays at most ``delta``. Every memory then stays within
        ``delta`` (inf-norm) of exact repair at all times (tests/test_models.py). ``cert_norm='l2'`` measures a skipped
        change by its L2 norm (which bounds every norm the cells contract in), while ``cert_norm='cell'`` uses the
        cell's own norm (``self.gru.norm``), which is tighter and allows more skips. ``bound`` selects how the bound
        propagates: 'rho' (with the contraction constant), 'tight' (with the per-coordinate gains of the cell) or
        'vector' (one bound per coordinate, interval propagation).

        Across several requests, the bound refers to exact deletion of all of them: for every value a repair kept, the
        journal stores its slack (the skipped change per coordinate), and a later repair that copies the value adds the
        slack to the bound, or recomputes the value when the bound would exceed ``delta``. Exact repair and replay
        recompute every value that carries slack (from the earliest such step), after which the memory is S* for all
        requests and ``cert_sup`` returns to zero. eps- and k-hop repair keep values without a bound, so after them
        ``cert_sup`` is infinite until the next exact repair.

        ``memo=True`` (exact mode with the step index): a recomputed update with the same event, partner and time whose
        result equals the journal's bit for bit does not mark its node as changed, so the change ends there (pruning by
        value). The result is the same S*, with no extra evaluations of F.

        ``batch_exact=True`` (exact mode with the step index): each visited step is recomputed for all its nodes in a
        single call with the shapes of normal processing, so that the result matches replay bit for bit in float32
        (otherwise it agrees to about 1e-6, since a product with few rows rounds differently); the cost is the full
        updates of the visited steps."""
        if mode == "auto":
            return self.repair_auto()
        if mode in ("exact", "replay"):
            # S* of all requests so far: also recompute every journal value an earlier approximate repair kept (its
            # slack is nonzero), so exact repair after delta-bounded, eps or k-hop repairs is exact once more
            for k, rec in self.journal.items():
                if rec.slack is not None:
                    self.pending[k] = True
        if mode not in ("replay", "cert") and hook is None and self.use_index:
            stats = self._repair_indexed(mode, eps, khop_mask, memo=memo, batch_exact=batch_exact)
        else:
            stats = self._repair_walk(mode, eps, khop_mask, hook, delta, rho, cert_norm, bound)
        if mode in ("exact", "replay") and not any(rec.slack is not None for rec in self.journal.values()):
            self.cert_sup, self.cert_norm_used = 0.0, None              # no approximation remains anywhere
        elif mode in ("eps", "khop") and (stats.skipped > 0 or mode == "khop"):
            self.cert_sup = float("inf")                                # untracked error: unbounded until exact repair
        return stats

    @torch.no_grad()
    def repair_auto(self, budget: float = 0.25, sec_per_update: Optional[float] = None, policy: str = "ski",
                    cone_limit: float = 0.5, batch_exact: bool = False) -> RepairStats:
        """Exact repair or replay, whichever is cheaper, without knowing the cone beforehand.

        policy='ski' (a ski-rental rule): a replay costs roughly (updates in the window) x (seconds per update in normal
        processing, as measured by ``advance()``). Exact repair runs with a time budget of ``budget`` times that
        prediction; if it is not finished by then, it is undone (every memory it overwrote was backed up and the old
        journal records were kept) and the memory is replayed instead. The time is that of exact repair when it fits the
        budget, and at most (1 + budget) x a replay otherwise, hence at most (1 + 1/budget) x the better of the two
        (budget 1: twice).

        policy='predict': first count the cone (``structural_cone``, which evaluates no update), stopping as soon as it
        exceeds ``cone_limit`` x the updates of the window; replay if it did, repair otherwise.

        Both produce exactly S*, so the choice does not affect the result (bit for bit with ``batch_exact=True``)."""
        if not self.pending:
            return RepairStats()
        k0, K = min(self.pending), self.step
        window = sum(self.journal[k].nodes.numel() for k in range(k0, K))
        per_update = sec_per_update if sec_per_update is not None else self.update_sec / max(self.normal_updates, 1)
        started = time.perf_counter()
        if policy == "predict":
            cone = self.structural_cone(limit=int(cone_limit * window))
            if cone["stopped"]:
                stats = self._repair_walk("replay", 0.0, None, None)
            else:
                stats = self._repair_indexed("exact", 0.0, None, batch_exact=batch_exact)
            stats.extra["auto"] = "replay" if cone["stopped"] else "repair"
            stats.extra["counted"] = cone["recomputed"]
            stats.extra["predicted_replay_sec"] = window * per_update
            return stats
        try:
            stats = self._repair_indexed("exact", 0.0, None, deadline=started + budget * window * per_update,
                                         batch_exact=batch_exact)
            stats.extra["auto"] = "repair"
        except _RepairAborted as aborted:
            spent = time.perf_counter() - started
            stats = self._repair_walk("replay", 0.0, None, None)
            stats.extra["auto"] = "replay"
            stats.extra["aborted_after_sec"] = spent
            stats.extra["aborted_recomputed"], stats.extra["aborted_visited"] = aborted.args
        stats.extra["predicted_replay_sec"] = window * per_update
        return stats

    def _old_slack(self, old: StepRecord, pos, in_old, n: int):
        """Slack of the journal values the updates of a step would copy (one row per node of the step), or None if
        none of them has any. The slack of a journal value is ``|stored value - update of its stored inputs|`` per
        coordinate: 0 for a computed value, and the skipped change where an approximate repair kept an old value."""
        if old.slack is None or not old.nodes.numel():
            return None
        slack = torch.zeros(n, self.memory_dim, dtype=torch.float64)
        slack[in_old] = old.slack[pos[in_old]]
        return slack

    def _kept_slack(self, s_old, keep, reads_dirty, n: int):
        """Slack of the values a repair copies from the journal: their own, or unknown (inf) for a value copied even
        though it reads a changed memory (k-hop); a later delta-bounded repair recomputes such values."""
        stale = keep & reads_dirty
        if s_old is None and not bool(stale.any()):
            return None
        slack = torch.zeros(n, self.memory_dim, dtype=torch.float64)
        if s_old is not None:
            slack[keep] = s_old[keep]
        slack[stale] = float("inf")
        return slack

    @staticmethod
    def _slack_or_none(slack):
        """The slack to store in the journal: None unless some coordinate is positive."""
        return slack if (slack is not None and bool((slack > 0).any())) else None

    @torch.no_grad()
    def _repair_walk(self, mode, eps, khop_mask, hook, delta=None, rho=None, cert_norm="l2", bound="rho") -> RepairStats:
        """Roll the entire memory back to the earliest edited step, then walk forward through every later step."""
        stats = RepairStats()
        if not self.pending:
            return stats
        k0, K = min(self.pending), self.step
        stats.k0, stats.steps = k0, K - k0
        mem, lu = self.memory, self.last_update
        before = mem.clone() if self.count_changed else None
        for k in range(K - 1, k0 - 1, -1):                       # 1) back to the state before step k0
            rec = self.journal[k]
            if rec.nodes.numel():
                mem[rec.nodes] = rec.pre_mem
                lu[rec.nodes] = rec.pre_lu
        dirty = torch.zeros(self.num_nodes, dtype=torch.bool)    # memories that left the old trajectory
        cert = None
        if mode == "cert":
            cert = _CertifiedBound(self, delta, rho, cert_norm, bound)
            stats.extra["max_bound"] = cert.floor
        for k in range(k0, K):                                   # 2) go forward and recompute what changed
            old, ev = self.journal[k], self.batch_events.get(k, _no_ids())
            stats.window_updates += int(old.nodes.numel())
            nodes, other, eid = self.choose(ev) if ev.numel() else (_no_ids(), _no_ids(), _no_ids())
            n_old, pos, in_old, same = _align(old, nodes, other, eid)
            reads_dirty = dirty[nodes] | dirty[other]
            if mode == "replay":
                aff = torch.ones(nodes.numel(), dtype=torch.bool)
            elif mode == "khop":
                aff = ~same | (reads_dirty & khop_mask[nodes])
            else:
                aff = ~same | reads_dirty
            # a journal value kept by an earlier approximate repair is off from the update of its inputs by its slack,
            # and a copied value passes that offset on
            s_old = self._old_slack(old, pos, in_old, nodes.numel())
            if cert is not None:                                 # bound propagated by every update of the step
                cert.propagate(nodes, other)
                if s_old is not None:                            # copied value whose offset would exceed delta
                    aff = aff | (same & (cert.with_offset(s_old) > delta))
            elif mode == "exact" and s_old is not None:          # exact repair recomputes all values a repair kept
                aff = aff | (s_old.amax(1) > 0)
            pre_m, pre_l = mem[nodes].clone(), lu[nodes].clone()
            post_m, post_l = torch.empty_like(pre_m), torch.empty_like(pre_l)
            keep = ~aff
            post_m[keep], post_l[keep] = old.post_mem[pos[keep]], old.post_lu[pos[keep]]
            new_dirty = torch.zeros(nodes.numel(), dtype=torch.bool)
            slack_new = self._kept_slack(s_old, keep, reads_dirty, nodes.numel())
            recomputed = aff.nonzero().view(-1) if bool(aff.any()) else None
            skip = change = None
            if recomputed is not None:
                na = recomputed
                if cert is not None and cert.tight:
                    new_m, new_l, msg = self.compute_update(nodes[na], other[na], eid[na], mem, lu, return_msg=True)
                    cert.refine(na, nodes, other, *self.gru.decay_and_preact(msg))
                else:
                    new_m, new_l = self.compute_update(nodes[na], other[na], eid[na], mem, lu)
                stats.recomputed += int(na.numel())
                if mode in ("eps", "cert"):
                    # only an update with its old event (not an edited endpoint) and the same time
                    ref, change, skip = _skippable(new_m, new_l, old, n_old, pos[na], same[na], eps)
                    if cert is not None:                         # only while the proven bound stays at most delta
                        if cert_norm == "cell":
                            change = self.gru.norm(new_m - ref)
                        skip &= cert.prop[na] + change.double() <= delta
                    raw = new_m.clone()
                    if bool(skip.any()):
                        stats.skipped += int(skip.sum())
                        stats.max_skipped_change = max(stats.max_skipped_change, float(change[skip].max()))
                        new_m[skip] = ref[skip]
                        if slack_new is None:
                            slack_new = torch.zeros(nodes.numel(), self.memory_dim, dtype=torch.float64)
                        slack_new[na[skip]] = (raw[skip] - ref[skip]).abs().double()
                    new_dirty[na] = ~skip
                else:
                    new_dirty[na] = True                         # structural cone: a recomputed memory stays changed
                post_m[na], post_l[na] = new_m, new_l
            if cert is not None:                                 # each update of the step propagates the bound
                cert.store(nodes, keep, s_old, slack_new, recomputed, skip, change)
                stats.extra["max_bound"] = max(stats.extra["max_bound"], float(cert.bnd.max()))
            gone = old.nodes[~torch.isin(old.nodes, nodes)] if n_old else _no_ids()   # updated before, not now
            if hook is not None:
                skipped = torch.zeros(nodes.numel(), dtype=torch.bool)
                skip_diff = torch.zeros(nodes.numel(), dtype=self.memory.dtype)
                if mode == "eps" and recomputed is not None:
                    skipped[recomputed[skip]] = True
                    skip_diff[recomputed[skip]] = change[skip]
                hook(k, nodes, other, eid, skipped, skip_diff, mem, lu)
            mem[nodes], lu[nodes] = post_m, post_l
            dirty[nodes] = new_dirty
            if gone.numel():
                dirty[gone] = True
            self.journal[k] = StepRecord(nodes, other, eid, pre_m, pre_l, post_m, post_l, self._slack_or_none(slack_new))
        self.pending = {}
        if before is not None:
            stats.changed_nodes = int(((mem - before).abs().amax(dim=1) > 0).sum())
        if cert is not None:
            cert.finish(stats)
        return stats

    @torch.no_grad()
    def _repair_indexed(self, mode, eps, khop_mask, deadline: Optional[float] = None, memo: bool = False,
                        batch_exact: bool = False) -> RepairStats:
        """Repair without a global rollback: visit only the steps that are edited or that update a node whose memory
        changed.

        Invariant: a node is *clean* as long as its memory in the repaired (new) trajectory equals the old one. Each
        input of a recomputed update is the pre-step memory of a node updated in that step; for clean nodes the
        journal has it, and changed (dirty) nodes keep their current new value in ``self.memory``. Hence
        ``self.memory`` only changes for dirty nodes (their old final value is saved in ``orig`` and put back if they
        turn clean again, for example after an eps skip), and a step without any dirty node is identical in both
        trajectories and is never visited."""
        stats = RepairStats()
        if not self.pending:
            return stats
        k0, K = min(self.pending), self.step
        stats.k0, stats.steps = k0, K - k0
        old_recs = {k: self.journal[k] for k in range(k0, K)}            # old trajectory (records get swapped out)
        sizes = torch.tensor([old_recs[k].nodes.numel() for k in range(k0, K)], dtype=torch.long)
        stats.window_updates = int(sizes.sum())
        # step index of the old trajectory: for each node, the window steps that update it (CSR)
        all_nodes = torch.cat([old_recs[k].nodes for k in range(k0, K)]) if stats.window_updates else _no_ids()
        all_steps = torch.repeat_interleave(torch.arange(k0, K), sizes)
        steps_by_node = all_steps[torch.argsort(all_nodes, stable=True)].numpy()
        ptr = np.zeros(self.num_nodes + 1, dtype=np.int64)
        ptr[1:] = np.cumsum(np.bincount(all_nodes.numpy(), minlength=self.num_nodes))

        def node_steps(x):
            """Window steps that update node ``x``, in order."""
            return steps_by_node[ptr[x]:ptr[x + 1]]

        mem, lu = self.memory, self.last_update
        dirty = torch.zeros(self.num_nodes, dtype=torch.bool)
        orig = {}                                                        # node -> its old final memory and last update

        def backup(xs):
            """Save, once, the old final memory and last update of the nodes ``xs`` before the repair modifies them."""
            for x in xs.tolist():
                if x not in orig:
                    orig[x] = (mem[x].clone(), lu[x].clone())

        def row_of(rec, x):
            """Row of node ``x`` in the journal record ``rec``."""
            return int(torch.searchsorted(rec.nodes, torch.tensor(x)))

        def old_before(x, k):
            """Memory and last update of node ``x`` right before step ``k`` in the old trajectory (x is not updated
            at k)."""
            ks = node_steps(x)
            i = int(np.searchsorted(ks, k))
            if i > 0:
                rec = old_recs[int(ks[i - 1])]
                q = row_of(rec, x)
                return rec.post_mem[q], rec.post_lu[q]
            if i < len(ks):
                rec = old_recs[int(ks[i])]
                q = row_of(rec, x)
                return rec.pre_mem[q], rec.pre_lu[q]
            return orig[x] if x in orig else (mem[x], lu[x])             # never updated in the window

        heap = sorted(self.pending)
        queued = set(heap)
        visited = 0

        def push_next(xs, k):
            """For each node in ``xs``, queue the next window step after ``k`` that updates it."""
            for x in xs.tolist():
                ks = node_steps(x)
                i = int(np.searchsorted(ks, k, side="right"))
                if i < len(ks) and int(ks[i]) not in queued:
                    queued.add(int(ks[i]))
                    heapq.heappush(heap, int(ks[i]))

        while heap:
            if deadline is not None and time.perf_counter() > deadline:  # repair_auto: out of budget, undo all
                for x, (m_, l_) in orig.items():
                    mem[x] = m_
                    lu[x] = l_
                for kk, rec in old_recs.items():
                    self.journal[kk] = rec
                raise _RepairAborted(stats.recomputed, visited)
            k = heapq.heappop(heap)
            visited += 1
            old = old_recs[k]
            if k in self.pending:
                ev = self.batch_events.get(k, _no_ids())
                nodes, other, eid = self.choose(ev) if ev.numel() else (_no_ids(),) * 3
            else:
                nodes, other, eid = old.nodes, old.other, old.eid
            # the dependency cone, one update at a time: compare against the journal record of the step
            n_old = old.nodes.numel()
            if n_old:
                pos = torch.searchsorted(old.nodes, nodes).clamp(max=n_old - 1)     # row of each node in the record
                in_old = old.nodes[pos] == nodes                                    # updated in the old trajectory?
            else:
                pos, in_old = torch.zeros_like(nodes), torch.zeros(nodes.numel(), dtype=torch.bool)
            same = in_old & (old.eid[pos] == eid) & (old.other[pos] == other) if n_old else in_old   # same eid+partner
            reads_dirty = dirty[nodes] | dirty[other]                               # reads a changed memory?
            if mode == "khop":
                aff = ~same | (reads_dirty & khop_mask[nodes])
            else:
                aff = ~same | reads_dirty                                           # inside the cone: recompute
            # pre-step memory of every node of the step in the new trajectory
            was_dirty = dirty[nodes]
            pre_m = mem.new_empty(nodes.numel(), self.memory_dim)
            pre_l = torch.empty(nodes.numel(), dtype=torch.long)
            pre_m[was_dirty], pre_l[was_dirty] = mem[nodes[was_dirty]], lu[nodes[was_dirty]]
            clean_in_old = ~was_dirty & in_old
            pre_m[clean_in_old], pre_l[clean_in_old] = old.pre_mem[pos[clean_in_old]], old.pre_lu[pos[clean_in_old]]
            for i in (~was_dirty & ~in_old).nonzero().view(-1).tolist():
                pre_m[i], pre_l[i] = old_before(int(nodes[i]), k)
            post_m, post_l = torch.empty_like(pre_m), torch.empty_like(pre_l)
            keep = ~aff
            post_m[keep], post_l[keep] = old.post_mem[pos[keep]], old.post_lu[pos[keep]]
            new_dirty = torch.zeros(nodes.numel(), dtype=torch.bool)
            s_old = self._old_slack(old, pos, in_old, nodes.numel())
            if mode == "exact" and s_old is not None:     # exact repair recomputes all values an earlier repair kept
                aff = aff | (s_old.amax(1) > 0)
                keep = ~aff
                post_m[keep], post_l[keep] = old.post_mem[pos[keep]], old.post_lu[pos[keep]]
            slack_new = self._kept_slack(s_old, keep, reads_dirty, nodes.numel())
            if batch_exact and mode == "exact" and nodes.numel() and (bool(aff.any()) or k in self.pending):
                # the full step in one call with replay's shapes, so kernels and rounding match replay (an edited step
                # is recomputed even if no update changed, because with fewer rows the kernels round differently);
                # a node counts as changed iff its result differs from the journal's in any bit (the last bit included)
                post_m, post_l = self.compute_update(torch.arange(nodes.numel()), torch.searchsorted(nodes, other), eid,
                                                     pre_m, pre_l)
                stats.recomputed += int(nodes.numel())
                if n_old:
                    new_dirty = ~same | (post_l != old.post_lu[pos]) | (post_m != old.post_mem[pos]).any(1)
                else:
                    new_dirty = torch.ones(nodes.numel(), dtype=torch.bool)
                aff = torch.zeros_like(aff)                              # finished: skip the per-update path below
                slack_new = None
            if bool(aff.any()):
                na = aff.nonzero().view(-1)
                partners = torch.searchsorted(nodes, other[na])          # partners are nodes of this step
                new_m, new_l = self.compute_update(na, partners, eid[na], pre_m, pre_l)
                stats.recomputed += int(na.numel())
                if mode == "eps":
                    ref, change, skip = _skippable(new_m, new_l, old, n_old, pos[na], same[na], eps)
                    if bool(skip.any()):
                        stats.skipped += int(skip.sum())
                        stats.max_skipped_change = max(stats.max_skipped_change, float(change[skip].max()))
                        if slack_new is None:
                            slack_new = torch.zeros(nodes.numel(), self.memory_dim, dtype=torch.float64)
                        slack_new[na[skip]] = (new_m[skip] - ref[skip]).abs().double()
                        new_m[skip] = ref[skip]
                    new_dirty[na] = ~skip
                elif memo and mode == "exact" and n_old:                 # pruning by value: identical result, no change
                    unchanged = same[na] & (new_l == old.post_lu[pos[na]]) & (new_m == old.post_mem[pos[na]]).all(1)
                    new_dirty[na] = ~unchanged
                else:
                    new_dirty[na] = True                                 # structural cone (exact) or recomputed (khop)
                post_m[na], post_l[na] = new_m, new_l
            gone = old.nodes[~torch.isin(old.nodes, nodes)] if n_old else _no_ids()
            # write new values: dirty nodes hold their new value, nodes that turned clean get their old one back
            becomes = nodes[new_dirty]
            backup(becomes)
            mem[becomes], lu[becomes] = post_m[new_dirty], post_l[new_dirty]
            for x in nodes[was_dirty & ~new_dirty].tolist():
                mem[x], lu[x] = orig[x]
            dirty[nodes] = new_dirty
            if gone.numel():                                             # updated before, not now
                clean_gone = gone[~dirty[gone]]
                if clean_gone.numel():
                    rows = torch.searchsorted(old.nodes, clean_gone)
                    backup(clean_gone)
                    mem[clean_gone], lu[clean_gone] = old.pre_mem[rows], old.pre_lu[rows]
                dirty[gone] = True
            self.journal[k] = StepRecord(nodes, other, eid, pre_m, pre_l, post_m, post_l, self._slack_or_none(slack_new))
            push_next(torch.cat([becomes, gone]), k)
        self.pending = {}
        stats.changed_nodes = sum(1 for x, (m_, _) in orig.items() if not torch.equal(mem[x], m_))
        stats.extra["visited_steps"] = visited
        return stats

    @torch.no_grad()
    def structural_cone(self, limit: Optional[int] = None) -> dict:
        """The cone of the pending edits, found without computing any update: the number of updates exact repair
        would recompute (equal to ``repair('exact').recomputed``), the steps it would visit and the updates of the
        window (the cost of a replay). It reads only the node, partner and event ids of the journal and changes
        nothing, so it costs a fraction of a repair. With ``limit``, it stops once the cone exceeds ``limit``
        updates."""
        out = dict(recomputed=0, visited=0, window=0, stopped=False)
        if not self.pending:
            return out
        k0, K = min(self.pending), self.step
        recs = [self.journal[k] for k in range(k0, K)]
        sizes = np.array([r.nodes.numel() for r in recs], dtype=np.int64)
        out["window"] = int(sizes.sum())
        all_nodes = torch.cat([r.nodes for r in recs]).numpy() if out["window"] else np.empty(0, dtype=np.int64)
        steps_by_node = np.repeat(np.arange(k0, K), sizes)[np.argsort(all_nodes, kind="stable")]
        ptr = np.zeros(self.num_nodes + 1, dtype=np.int64)
        ptr[1:] = np.cumsum(np.bincount(all_nodes, minlength=self.num_nodes))
        dirty = np.zeros(self.num_nodes, dtype=bool)
        heap = sorted(self.pending)
        queued = set(heap)
        while heap:
            k = heapq.heappop(heap)
            out["visited"] += 1
            old = self.journal[k]
            o_nodes, o_other, o_eid = old.nodes.numpy(), old.other.numpy(), old.eid.numpy()
            if k in self.pending:
                ev = self.batch_events.get(k, _no_ids())
                if ev.numel():
                    nodes, other, eid = (x.numpy() for x in self.choose(ev))
                else:
                    nodes = other = eid = np.empty(0, dtype=np.int64)
            else:
                nodes, other, eid = o_nodes, o_other, o_eid
            if o_nodes.size:
                pos = np.minimum(np.searchsorted(o_nodes, nodes), o_nodes.size - 1)
                same = (o_nodes[pos] == nodes) & (o_eid[pos] == eid) & (o_other[pos] == other)
            else:
                same = np.zeros(nodes.size, dtype=bool)
            aff = ~same | dirty[nodes] | dirty[other]
            out["recomputed"] += int(aff.sum())
            dirty[nodes] = aff
            gone = o_nodes[~np.isin(o_nodes, nodes)] if o_nodes.size else o_nodes
            dirty[gone] = True
            if limit is not None and out["recomputed"] > limit:
                out["stopped"] = True
                break
            for x in np.concatenate([nodes[aff], gone]).tolist():
                later = steps_by_node[ptr[x]:ptr[x + 1]]
                i = int(np.searchsorted(later, k, side="right"))
                if i < len(later) and int(later[i]) not in queued:
                    queued.add(int(later[i]))
                    heapq.heappush(heap, int(later[i]))
        return out

    # ------------------------------------------------------------------------------------------- utilities
    def journal_bytes(self) -> int:
        """Size of the journal in bytes (node ids, partners, events, and the memories and times before and after each
        update)."""
        return sum(x.numel() * x.element_size()
                   for r in self.journal.values()
                   for x in (r.nodes, r.other, r.eid, r.pre_mem, r.pre_lu, r.post_mem, r.post_lu))


class _CertifiedBound:
    """The proven error bound of a delta-certified repair (mode 'cert' of ``RetroactiveTGNMemory._repair_walk``).

    For each node, it bounds ``|memory - exact deletion of every request so far|``. At any time, every memory is
    within ``cert_sup`` of exact deletion of the earlier requests (a contraction never pushes an error above the
    largest one it reads), so this also holds at the first edited step, where the new request has not changed
    anything yet. From there the bound is propagated update by update, adding the slack of every journal value that
    gets copied. ``bound``: 'rho' propagates with the contraction constant; 'tight' with the per-coordinate gains of
    the cell and, for recomputed updates, their own decay and tanh slope; 'vector' keeps one bound per coordinate
    (interval propagation)."""

    def __init__(self, memory: "RetroactiveTGNMemory", delta, rho, cert_norm, bound):
        """The initial bound (``memory.cert_sup`` for every node) and the cell gains that the selected ``bound``
        requires."""
        assert delta is not None and rho is not None and rho < 1, "cert needs delta and a contraction constant rho < 1"
        assert memory.cert_sup == 0 or memory.cert_norm_used == cert_norm, "use one cert_norm for all requests"
        memory.cert_norm_used = cert_norm
        self.memory, self.gru, self.rho, self.cert_norm = memory, memory.gru, rho, cert_norm
        self.floor = float(memory.cert_sup)
        self.bnd = torch.full((memory.num_nodes,), self.floor, dtype=torch.float64)
        self.vector = bound == "vector"
        self.tight = bound in ("tight", "vector")
        if self.vector:
            self.abs_w = self.gru.abs_memory_weights()                  # shape [d, 2d]
            self.bv = torch.full((memory.num_nodes, memory.memory_dim), self.floor, dtype=torch.float64)
        if self.tight:
            assert cert_norm == "cell" and hasattr(self.gru, "gains"), \
                "tight bounds need a cell with gains() and cert_norm='cell'"
            self.r_own, self.r_par, self.lam_cap = self.gru.gains()
            self.lam_known = not hasattr(self.gru, "decay")              # contractive RNN: fixed old-memory weight
            self.tanh_cell = getattr(self.gru, "kind", "tanh") == "tanh"
        self.prop = self.propv = None

    def size(self, S):
        """Size of the offsets ``S`` (``|.|`` per coordinate) in the norm of the bound: the cell's own norm or L2."""
        return (self.gru.norm(S) if self.cert_norm == "cell" else S.norm(dim=1)).double()

    def _vector_bound(self, Vn, Vo, lam=None, z=None):
        """For each coordinate: ``|s'_i - s*'_i| <= lam_i Vn_i + (1 - lam_i) L_i (|W| [Vn; Vo])_i``."""
        q = torch.cat([Vn, Vo], 1) @ self.abs_w.T
        if lam is None:
            if self.lam_known:
                return self.lam_cap[None, :] * Vn + (1 - self.lam_cap[None, :]) * q
            return torch.maximum(self.lam_cap[None, :] * Vn + (1 - self.lam_cap[None, :]) * q, q)
        lam, z = lam.double(), z.double()
        slope = 1 - torch.tanh((z.abs() - q).clamp(min=0)) ** 2 if self.tanh_cell else torch.ones_like(q)
        return lam * Vn + (1 - lam) * slope * q

    def _tight_bound(self, bn, bo, lam=None, z=None):
        """Proven inf-norm bound after an update whose inputs lie within ``bn`` (own) and ``bo`` (partner) of S*: per
        coordinate ``lam_i bn + (1 - lam_i) L_i (r_own,i bn + r_par,i bo)``, using the update's own decay
        ``lam_i(e)`` and the largest slope ``L_i`` of tanh over its possible pre-activations; without these (an
        update that is not recomputed), the worst case over ``lam_i`` in ``[0, lam_cap,i]`` with ``L_i = 1``."""
        q = self.r_own[None, :] * bn[:, None] + self.r_par[None, :] * bo[:, None]
        if lam is None:
            if self.lam_known:
                val = self.lam_cap[None, :] * bn[:, None] + (1 - self.lam_cap[None, :]) * q
            else:
                val = torch.maximum(self.lam_cap[None, :] * bn[:, None] + (1 - self.lam_cap[None, :]) * q, q)
        else:
            lam, z = lam.double(), z.double()
            slope = 1 - torch.tanh((z.abs() - q).clamp(min=0)) ** 2 if self.tanh_cell else torch.ones_like(q)
            val = lam * bn[:, None] + (1 - lam) * slope * q
        return val.max(1).values if val.numel() else bn[:0]

    def propagate(self, nodes, other):
        """Bound propagated by every update of a step before any skipping (kept in ``prop``)."""
        if self.vector:
            self.propv = self._vector_bound(self.bv[nodes], self.bv[other])
            self.prop = self.propv.max(1).values if self.propv.numel() else self.bnd[:0]
        elif self.tight:
            self.prop = self._tight_bound(self.bnd[nodes], self.bnd[other])
        else:
            self.prop = self.rho * torch.maximum(self.bnd[nodes], self.bnd[other])

    def with_offset(self, s_old):
        """Bound of each update if it copied its journal value with the offset (slack) ``s_old``."""
        return (self.propv + s_old).amax(1) if self.vector else self.prop + self.size(s_old)

    def refine(self, na, nodes, other, lam, z):
        """Sharpen the bound of the recomputed updates ``na`` using their own decay ``lam`` and pre-activations
        ``z``."""
        if self.vector:
            self.propv[na] = self._vector_bound(self.bv[nodes[na]], self.bv[other[na]], lam, z)
            self.prop[na] = self.propv[na].max(1).values
        else:
            self.prop[na] = self._tight_bound(self.bnd[nodes[na]], self.bnd[other[na]], lam, z)

    def store(self, nodes, keep, s_old, slack_new, recomputed, skip, change):
        """New bounds for the step: the propagated bound plus whatever each stored value adds on top of the update of
        its inputs (the change skipped now, or the offset of a copied value; a recomputed value adds nothing)."""
        if self.vector:
            self.bv[nodes] = self.propv + slack_new if slack_new is not None else self.propv
            self.bnd[nodes] = self.bv[nodes].max(1).values
            return
        add = torch.zeros(nodes.numel(), dtype=torch.float64)
        if s_old is not None and bool(keep.any()):
            add[keep] = self.size(s_old[keep])
        if recomputed is not None and bool(skip.any()):
            add[recomputed[skip]] = change[skip].double()
        self.bnd[nodes] = self.prop + add

    def finish(self, stats: RepairStats):
        """Store the final bounds: the memory's ``cert_sup``, the L2 bound over all memories and the bound per node."""
        memory = self.memory
        memory.cert_sup = max(memory.cert_sup, stats.extra["max_bound"])
        # ||s_n - s*_n||_2 <= sqrt(d) * b_n for inf-norm cells (the head norm bounds each head's L2: sqrt(H))
        per_node = math.sqrt(memory.memory_dim) if not getattr(self.gru, "heads", 0) else math.sqrt(self.gru.heads)
        if self.vector:
            stats.extra["bound_l2_all"] = float(self.bv.pow(2).sum().sqrt())
        else:
            stats.extra["bound_l2_all"] = float(per_node * self.bnd.double().pow(2).sum().sqrt())
        stats.extra["node_bound"] = self.bnd.clone()


def khop_mask_for(events: EventTable, seeds: torch.Tensor, ev_window: torch.Tensor, K: int, num_nodes: int):
    """Nodes within ``K`` hops of ``seeds`` in the static interaction graph of the events ``ev_window`` (an affected
    set in the style of StreamTGN: it ignores the order of time, so it can miss parts of the cone and include nodes
    outside it)."""
    mask = torch.zeros(num_nodes, dtype=torch.bool)
    mask[seeds] = True
    src, dst = events.src[ev_window], events.dst[ev_window]
    for _ in range(K):
        touched = mask[src] | mask[dst]
        mask[src[touched]] = True
        mask[dst[touched]] = True
    return mask
