"""Helpers for the Colab notebook ``notebooks/LateGraph_final.ipynb`` (built by ``notebooks/make_notebook_final.py``).

The notebook repeats each experiment of the blog post at a small scale on Wikipedia, and it redraws the blog's figures
from the stored results. To keep its cells short, every piece of code that more than one section needs is kept here:

  general          load_script (import a script from ``scripts/``), show_source (print code of the package),
                   epoch_logger (a training log that leaves out the time a laptop spends asleep)
  test steps       TestSteps, make_test_steps (the deployed test period cut into steps, 200 events each here),
                   new_memory, run_steps (a memory holding the trained weights, plain or block-invariant, and
                   processing steps with it), history_store (the neighbour store after the history), same_memory
                   (are two memories equal bit for bit?)
  deletion         DELETION_METHODS, delete_with (log-only deletion, reset, exact or bit-exact repair, replay),
                   compare_repairs (every repair against a model that never saw the events), cone_per_step (the
                   cone, one step at a time), time_normal_processing (plain against block-invariant, Section 7)
  audits           Candidates, pair_candidates, user_candidates, lira_statistic, DeletionAudit (shadow streams and
                   a likelihood-ratio test, Sections 6 and 8)
  no memory        serving_queries, median_time, dygformer_scores, train_dygformer_short, saved_memfree_table (the
                   baseline without a memory, Section 9)
  Section 11       contraction_ratio, explain_prediction, explanation_summary (the contractive cell, and exact
                   counterfactual explanations)
  Section 12       blog_figure, macro_table (the blog's figures and numbers, from the stored results)

Apart from train_dygformer_short, nothing here trains a model: the TGN weights come from the notebook's own training
with ``lategraph.train`` and stay fixed.
"""
import glob
import importlib.util
import inspect
import json
import re
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from . import paths
from .blockinv import BlockInvariantTGNMemory
from .data import BatchGrid
from .memory import EventTable, RetroactiveTGNMemory
from .neighbors import TimeOrderedNeighborStore
from .stream import score_pairs

_SCRIPTS = {}


# ------------------------------------------------------------------------------------------------ scripts
def load_script(name: str):
    """Import ``scripts/<name>.py`` as a module and return it (the scripts are standalone files, not a package).

    A script runs its ``main()`` only when it is executed directly, so importing it just defines its functions; the
    notebook then calls them on its own model, as in ``load_script("eval_test_ap").test_ap(model, S)``. Each script
    is loaded once and then cached."""
    if name not in _SCRIPTS:
        spec = importlib.util.spec_from_file_location(f"lategraph_scripts_{name}", paths.REPO / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _SCRIPTS[name] = module
    return _SCRIPTS[name]


def show_source(obj, first: Optional[str] = None, last: Optional[str] = None):
    """Print the code of a class, function or method of the package, with its file name and line numbers. With
    ``first`` (and ``last``), print only the part from the first line that contains ``first`` up to the next line
    after it that contains ``last``."""
    obj = inspect.unwrap(obj)                                         # see through decorators such as @torch.no_grad()
    lines, start = inspect.getsourcelines(obj)
    i0 = next(i for i, line in enumerate(lines) if first in line) if first else 0
    i1 = next(i for i in range(i0, len(lines)) if last in lines[i]) if last else len(lines) - 1
    path = Path(inspect.getsourcefile(obj)).resolve().relative_to(paths.REPO)
    print(f"# {path}, lines {start + i0}-{start + i1}")
    print(textwrap.dedent("".join(lines[i0:i1 + 1])))


def epoch_logger(log=print):
    """Return a ``log`` callback for ``lategraph.train.train_tgn`` that prints one line per epoch with the time it
    took, measured with ``time.perf_counter()``. train_tgn itself records wall-clock seconds, which keep counting
    while a laptop sleeps; perf_counter stops. Make the logger right before calling train_tgn."""
    previous = [time.perf_counter()]

    def _log(msg: str):
        """Print one epoch's line, with the time since the line before."""
        now = time.perf_counter()
        log(re.sub(r"\(\d+s\)$", f"({now - previous[0]:.0f}s)", msg))
        previous[0] = now
    return _log


# ------------------------------------------------------------------------------------------------ test steps
@dataclass
class TestSteps:
    """The test period seen through the deployed model: steps of ``bq`` events. An event's step depends only on when it
    happened, so an event keeps its step even if it is deleted or arrives late.

    ``step[e]`` gives the step of event e (-1 for history events, i.e. training and validation), ``table`` lists
    every event with its step (the table that ``RetroactiveTGNMemory`` reads), and ``events[j]`` holds the ids of the
    events of step j. Because events are in time order, the events of all steps before j are exactly the ids ``test0
    .. end(j) - 1``."""
    grid: BatchGrid
    step: torch.Tensor
    table: EventTable
    events: list
    first: list                    # first[j]: id of step j's first event; first[J]: the end of the last step
    test0: int

    @property
    def J(self) -> int:
        """How many test steps there are."""
        return self.grid.J

    def end(self, j: int) -> int:
        """Id of the first event that comes after the steps before j."""
        return self.first[j]

    def window(self, j: int) -> torch.Tensor:
        """Ids of the test events of all steps before j: what the deployed model has seen when a request comes at
        step j."""
        return torch.arange(self.test0, self.first[j])


def make_test_steps(S, bq: int = 200) -> TestSteps:
    """Cut the test period of stream ``S`` into steps of ``bq`` events (with ``lategraph.data.BatchGrid``, as the
    blog does)."""
    grid = BatchGrid(S.t, S.test0, bq)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    first = (S.test0 + torch.searchsorted(step[test], torch.arange(grid.J + 1))).tolist()
    events = [torch.arange(first[j], first[j + 1]) for j in range(grid.J)]
    return TestSteps(grid, step, EventTable(S.src, S.dst, S.t, S.msg, step), events, first, S.test0)


def new_memory(model, ts: TestSteps, block: int = 0) -> RetroactiveTGNMemory:
    """Make an empty memory with the trained weights of ``model.memory`` (PyG's ``TGNMemory``). It is a
    ``RetroactiveTGNMemory``; with ``block > 0`` it is a ``BlockInvariantTGNMemory`` instead, which runs every set of
    updates as one kernel call padded to a multiple of ``block`` rows."""
    if not block:
        return RetroactiveTGNMemory.from_trained(model.memory, ts.table)
    memory = BlockInvariantTGNMemory.from_trained(model.memory, ts.table)
    memory.block = block
    return memory


def run_steps(mem: RetroactiveTGNMemory, ts: TestSteps, j0: int, j1: int, hidden: Optional[torch.Tensor] = None):
    """Process the test steps ``j0 .. j1-1`` on ``mem`` and keep a journal, so that they can be repaired later.
    Events flagged in the boolean mask ``hidden`` are skipped (this world never saw them). ``mem.step`` must be
    ``j0`` at the start."""
    assert mem.step == j0, (mem.step, j0)
    for j in range(j0, j1):
        ev = ts.events[j]
        mem.advance(ev if hidden is None else ev[~hidden[ev]])
    return mem


def time_normal_processing(model, ts: TestSteps, warms: dict, j: int, reps: int = 5) -> dict:
    """For each mode in ``warms`` (``{name: (warm memory, block)}``), the median time per step in ms of normal
    processing of the test steps ``0 .. j-1``; every pass starts from a fresh copy of the mode's warm memory. Each
    mode first gets one pass that is not timed; after that the modes alternate for ``reps`` timed passes, so that no
    mode profits from caches that another one warmed."""
    times = {name: [] for name in warms}
    for rep in range(reps + 1):
        for name, (warm, block) in warms.items():
            memory = new_memory(model, ts, block).copy_state_from(warm)
            started = time.perf_counter()
            run_steps(memory, ts, 0, j)
            if rep:                                                   # the first pass is only a warm-up
                times[name].append(1e3 * (time.perf_counter() - started) / j)
    return {name: float(np.median(v)) for name, v in times.items()}


def history_store(model, S) -> TimeOrderedNeighborStore:
    """The neighbour store after the history (training and validation events). For every node it keeps the last
    ``model.cfg.n_neighbors`` neighbours by time of occurrence, in a ``TimeOrderedNeighborStore``: it is used like
    PyG's ``LastNeighborLoader``, but events can also be deleted from it."""
    store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, model.cfg.n_neighbors)
    store.rebuild_from(torch.arange(S.num_events) < S.test0)
    store._node_csr()                 # remove() needs a refill index: built here once, then shared by every clone
    return store


def same_memory(a: RetroactiveTGNMemory, b: RetroactiveTGNMemory) -> bool:
    """Whether the two memories are equal bit for bit, in every coordinate and in their last-update times."""
    return bool(torch.equal(a.memory, b.memory) and torch.equal(a.last_update, b.last_update))


# ------------------------------------------------------------------------------------------------ deletion
DELETION_METHODS = {
    "store": "log-only: the events leave the log and the neighbour store; the memory stays as it is",
    "reset": "log-only, plus the memories of every endpoint of the deleted events are set to zero",
    "exact": "exact repair: recompute only the updates in the dependency cone (plain repair)",
    "bexact": "bit-exact repair: recompute every step the cone visits in full, with the shapes of normal processing",
    "replay": "roll the memory back to the earliest deleted event and recompute every update after it",
}


def delete_with(method: str, mem: RetroactiveTGNMemory, D: torch.Tensor):
    """Remove the past events ``D`` from the memory ``mem`` (in place) with one of the ``DELETION_METHODS``. The
    neighbour store is not touched: all methods delete the events from it, so the caller does that once. Returns the
    repair's ``RepairStats`` (None for store and reset) and the seconds it took."""
    started = time.perf_counter()
    stats = None
    if method == "reset":
        E = mem.events
        endpoints = torch.cat([E.src[D], E.dst[D]]).unique()
        mem.memory[endpoints] = 0
        mem.last_update[endpoints] = 0
    elif method in ("exact", "bexact", "replay"):
        mem.edit(delete=D)                                        # change history: D is no longer part of its steps
        if method == "replay":
            mem.count_changed = False                             # replay is timed without the extra step that copies
            stats = mem.repair("replay")                          # the whole memory just to count the changed nodes
        else:
            stats = mem.repair("exact", batch_exact=method == "bexact")
    elif method != "store":
        raise ValueError(f"unknown deletion method {method!r}; one of {list(DELETION_METHODS)}")
    return stats, time.perf_counter() - started


def compare_repairs(model, ts: TestSteps, warm, base, j: int, D: torch.Tensor, variants=("exact", "bexact", "replay"),
                    block: int = 0, return_memories: bool = False):
    """Delete the events ``D`` at request step ``j`` with every repair in ``variants``, each on its own copy of ``base``
    (the journaled memory after the steps before j). Each result is compared bit for bit with the memory of a model that
    never saw ``D``: ``warm`` (the memory after the history) taken through the same steps with ``D`` left out.

    The result is ``{variant: dict(bit_identical, max_abs_diff, recomputed, window_updates, ms)}``. ``recomputed`` is
    the number of node updates the repair computed again, and ``window_updates`` the number of updates after the
    earliest deleted event (the work of a replay). With ``return_memories`` the function also returns ``{variant:
    repaired memory, "never": memory that never saw D}``."""
    # a world without D: same history, same steps, D left out
    hidden = torch.zeros(ts.table.num_events, dtype=torch.bool)
    hidden[D] = True
    never = run_steps(new_memory(model, ts, block).copy_state_from(warm), ts, 0, j, hidden)
    results, memories = {}, {"never": never}
    for variant in variants:
        repaired = new_memory(model, ts, block).copy_state_from(base)      # the deployed memory just before the request
        stats, sec = delete_with(variant, repaired, D)
        results[variant] = dict(bit_identical=same_memory(repaired, never),
                                max_abs_diff=float((repaired.memory - never.memory).abs().max()),
                                recomputed=int(stats.recomputed), window_updates=int(stats.window_updates), ms=1e3 * sec)
        if "visited_steps" in stats.extra:
            results[variant]["visited_steps"] = int(stats.extra["visited_steps"])
        memories[variant] = repaired
    return (results, memories) if return_memories else results


def cone_per_step(repaired, base, k0: int, k1: int):
    """For every step ``k0 .. k1-1``, two counts: the node updates of that step in the original journal of ``base``,
    and how many of them come out differently after the repair (the dependency cone, as the journal shows it)."""
    total, changed = [], []
    for k in range(k0, k1):
        new, old = repaired.journal[k], base.journal[k]
        total.append(int(old.nodes.numel()))
        if old.nodes.numel() == 0:
            changed.append(0)
            continue
        pos = torch.searchsorted(new.nodes, old.nodes).clamp(max=max(new.nodes.numel() - 1, 0))
        kept = (new.nodes[pos] == old.nodes) if new.nodes.numel() else torch.zeros_like(old.nodes, dtype=torch.bool)
        differs = ~kept                                           # updated before, not any more (its event is gone)
        differs[kept] = (new.post_mem[pos[kept]] != old.post_mem[kept]).any(1)
        changed.append(int(differs.sum()))
    return np.array(total), np.array(changed)


# ------------------------------------------------------------------------------------------------ membership audits
@dataclass
class Candidates:
    """The subjects of a membership audit. Every candidate (a pair of nodes, or a user) owns some events. The
    deployed stream has either observed them and later deleted them at the candidate's request (group A, ``y = 1``)
    or never seen them (group B, ``y = 0``). The candidate is scored on the pairs ``(pair_u[k], pair_v[k])`` whose
    ``pair_owner[k]`` is that candidate: for a pair, its own two nodes; for a user, one pair per distinct item the
    user interacted with. ``later`` flags the events of the candidates after their request; no world contains them (a
    deleted user does not come back)."""
    kind: str
    ids: list
    events: list
    request: np.ndarray
    pair_u: torch.Tensor
    pair_v: torch.Tensor
    pair_owner: np.ndarray
    later: torch.Tensor
    y: np.ndarray

    def __len__(self):
        """How many candidates the two groups hold together."""
        return len(self.ids)


def pair_candidates(S, ts: TestSteps, j: int, K: Optional[int] = None, seed: int = 0) -> Candidates:
    """Interaction-level candidates, chosen as in ``scripts/run_lira.py``: user-item pairs whose first meeting falls
    in the test period before request step ``j``, with a user who has at least 3 other events by then. K random pairs
    go to each group (None uses every pair, split into two random halves). A pair's deleted events are all of its
    events before the request."""
    src, dst = S.src.numpy(), S.dst.numpy()
    end = ts.end(j)
    history_pairs = set(zip(src[:S.test0].tolist(), dst[:S.test0].tolist()))
    pair_events = {}
    for e in range(S.test0, end):
        pair_events.setdefault((int(src[e]), int(dst[e])), []).append(e)
    user_events = np.bincount(src[:end], minlength=S.num_nodes)
    eligible = [p for p, ev in pair_events.items() if p not in history_pairs and user_events[p[0]] - len(ev) >= 3]
    K = len(eligible) // 2 if K is None else min(K, len(eligible) // 2)
    order = np.random.default_rng(seed).permutation(len(eligible))[: 2 * K]
    ids = [eligible[i] for i in order[0::2]] + [eligible[i] for i in order[1::2]]    # A first, then B
    n = len(ids)
    return Candidates("pair", ids, [torch.tensor(pair_events[p]) for p in ids], np.zeros(n, dtype=np.int64),
                      torch.tensor([p[0] for p in ids]), torch.tensor([p[1] for p in ids]), np.arange(n),
                      torch.zeros(S.num_events, dtype=torch.bool), np.r_[np.ones(n // 2), np.zeros(n - n // 2)])


def user_candidates(S, ts: TestSteps, request_steps: list, K: int, seed: int = 0) -> Candidates:
    """User-level candidates, chosen as in ``scripts/run_lira_users.py``: *returning* users, with at least 3 events
    before the test period and at least 1 in it before their request; K random users go to each group. Each user gets
    one of the requests at random (or the single request, if there is only one). The user's deleted events are all of
    their test-period events before that request, i.e. everything they did since deployment, and their later events
    are taken out of the stream."""
    N, n_requests = S.num_nodes, len(request_steps)
    src, dst = S.src.numpy(), S.dst.numpy()
    request_end = np.array([ts.end(j) for j in request_steps])
    assign = np.zeros(N, dtype=np.int64) if n_requests == 1 else np.random.default_rng(3000 + seed).integers(0, n_requests, N)
    end_of = request_end[assign]                                  # a user's window ends at that user's request
    test_ids = np.arange(S.test0, S.num_events)
    test_src = src[S.test0:]
    history_count = np.bincount(src[:S.test0], minlength=N)
    window_count = np.bincount(test_src[test_ids < end_of[test_src]], minlength=N)
    eligible = np.flatnonzero((history_count >= 3) & (window_count >= 1))
    K = min(K, len(eligible) // 2)
    order = np.random.default_rng(seed).permutation(len(eligible))[: 2 * K]
    users = np.r_[eligible[order[0::2]], eligible[order[1::2]]]   # A first, then B
    events, later = [], torch.zeros(S.num_events, dtype=torch.bool)
    pair_u, pair_v, owner = [], [], []
    for i, u in enumerate(users):
        own_events = test_ids[test_src == u]
        before = own_events[own_events < end_of[u]]
        events.append(torch.from_numpy(before).long())
        later[torch.from_numpy(own_events[own_events >= end_of[u]]).long()] = True
        items = np.unique(dst[before])                            # one pair for each distinct item of the user
        pair_u += [int(u)] * len(items)
        pair_v += items.tolist()
        owner += [i] * len(items)
    return Candidates("user", users.tolist(), events, assign[users], torch.tensor(pair_u), torch.tensor(pair_v),
                      np.array(owner), later, np.r_[np.ones(K), np.zeros(K)])


def lira_statistic(scores: np.ndarray, IN: np.ndarray, s: np.ndarray):
    """The likelihood-ratio test of the blog post (LiRA by Carlini et al. 2022, Gaussian, with one pooled variance for
    each side).

    ``scores[r, i]`` is the statistic of candidate i in shadow world r, ``IN[r, i]`` says whether i was observed (and
    deleted) in that world, and ``s[i]`` is the value in the deployed world. Returns Lambda (high values look
    observed) and a mask of the candidates that have shadow worlds of both kinds. After a bit-exact deletion all
    worlds are identical, both variances are zero (apart from the floor) and Lambda is 0 for every candidate, so the
    attack is exactly at chance."""
    n = scores.shape[1]
    count_in, count_out = IN.sum(0), (~IN).sum(0)
    mu_in = np.where(IN, scores, 0).sum(0) / np.maximum(count_in, 1)          # per-candidate mean where observed
    mu_out = np.where(~IN, scores, 0).sum(0) / np.maximum(count_out, 1)       # ... and where not observed
    floor = 1e-12 + 1e-6 * float(np.var(scores))
    var_in = max(float(np.where(IN, (scores - mu_in) ** 2, 0).sum() / max(IN.sum() - n, 1)), floor)
    var_out = max(float(np.where(~IN, (scores - mu_out) ** 2, 0).sum() / max((~IN).sum() - n, 1)), floor)
    lam = -(s - mu_in) ** 2 / (2 * var_in) + (s - mu_out) ** 2 / (2 * var_out) - 0.5 * np.log(var_in / var_out)
    return lam, (count_in > 0) & (count_out > 0)


def _auc(y, x):
    """AUC of the scores ``x`` for the labels ``y``, or NaN when ``y`` has a single class."""
    return float(roc_auc_score(y, x)) if 0 < y.sum() < len(y) else float("nan")


class DeletionAudit:
    """Membership audit of deletion methods with counterfactual shadow streams; a short version of
    ``scripts/run_lira.py`` and ``scripts/run_lira_users.py``.

    A *world* is one possible version of the deployed test stream. In it, every candidate is either observed (its events
    are processed and, at its request, deleted from the log, from the neighbour store and, by the method under test,
    from the memory) or never observed (its events are left out). The deployed (target) world observes group A and not
    group B; every shadow world observes a random half of all candidates. The attacker knows the weights and every other
    event. After the last request, each candidate gets two statistics, averaged over its scored pairs: the model's link
    score (query access) and the cosine between the two memories (white-box access). ``lira_statistic`` compares the
    deployed value with the shadow worlds; when a deletion leaves no trace, its AUC for A against B is 0.5.

    With more than one request (``request_steps``), the stream keeps running between requests, and each request
    deletes the candidates assigned to it. ``reset`` does not go through the journal, so it is allowed with a single
    request only."""

    def __init__(self, model, S, ts: TestSteps, cands: Candidates, request_steps: list, methods: list, warm, store0,
                 block: int = 0):
        """Audit the deletion ``methods`` on the candidates ``cands``, which are deleted at ``request_steps``. The
        worlds start from the deployed memory ``warm`` and the neighbour store ``store0``, with block-invariant
        memories when ``block`` > 0."""
        assert len(request_steps) == 1 or "reset" not in methods, "reset bypasses the journal: one request only"
        self.model, self.S, self.ts, self.c = model, S, ts, cands
        self.request_steps, self.methods, self.block = list(request_steps), list(methods), block
        self.warm, self.store0 = warm, store0
        self.n_pairs = np.bincount(cands.pair_owner, minlength=len(cands))
        self.log = None

    def _copy(self, mem):
        """A copy of the memory ``mem`` (block-invariant if the audit uses blocks)."""
        return new_memory(self.model, self.ts, self.block).copy_state_from(mem)

    def statistics(self, mem, store, now: int) -> np.ndarray:
        """``[2, candidates]``: for each candidate, the mean link score and the mean memory cosine over its pairs.
        Both are rounded to float32, so identical worlds give bit-identical means no matter how many shadow worlds
        they are averaged over."""
        c = self.c
        score = score_pairs(self.model, mem, store, self.ts.table, c.pair_u, c.pair_v, now).double().numpy()
        cosine = torch.nn.functional.cosine_similarity(mem.memory[c.pair_u], mem.memory[c.pair_v], dim=1, eps=1e-12)
        per_candidate = np.stack([np.bincount(c.pair_owner, score, minlength=len(c)),
                                  np.bincount(c.pair_owner, cosine.double().numpy(), minlength=len(c))]) / self.n_pairs
        return per_candidate.astype(np.float32).astype(np.float64)

    def world(self, observed: np.ndarray, log: Optional[dict] = None):
        """Run one world; ``observed[i]`` tells whether candidate i is observed. Returns ``{method: statistics after
        the last request}`` and ``{method: memory}``. With ``log`` (used for the deployed world) it also records for
        each request the work and time of every method, a replay of that request (from the bit-exact memory before
        it) and the drift of plain repair away from bit-exact repair; with several requests it adds one batched
        replay of all requests at the end."""
        c, ts = self.c, self.ts
        hidden = c.later.clone()
        for i in np.flatnonzero(~observed):
            hidden[c.events[i]] = True                            # not observed: this world never sees its events
        memory, store = self._copy(self.warm), self.store0.clone()
        mems, j_prev = None, 0
        for r, j in enumerate(self.request_steps):
            # the deployed stream runs up to request r (before the first request, all methods share one memory)
            if mems is None:
                run_steps(memory, ts, 0, j, hidden)
                mems = {m: self._copy(memory) for m in self.methods}
            else:
                for m in self.methods:
                    run_steps(mems[m], ts, j_prev, j, hidden)
            logged = torch.arange(ts.end(j_prev), ts.end(j))      # this world's log for these steps
            store.insert(logged[~hidden[logged]])
            j_prev = j
            # request r: remove the observed candidates assigned to r from the log (store) and the memory (method)
            chosen = [i for i in np.flatnonzero(observed & (c.request == r))]
            D = torch.sort(torch.cat([c.events[i] for i in chosen])).values if chosen else torch.empty(0, dtype=torch.long)
            if D.numel() == 0:
                continue
            store.remove(D)
            before = self._copy(mems["bexact"]) if log is not None and "bexact" in mems else None
            costs = {}
            for m in self.methods:
                stats, sec = delete_with(m, mems[m], D)
                costs[m] = dict(recomputed=int(stats.recomputed) if stats else 0,
                                window=int(stats.window_updates) if stats else 0, ms=1e3 * sec)
            if log is not None:
                row = dict(request=r + 1, step=j, candidates=len(chosen), events=int(D.numel()), methods=costs)
                if before is not None:                            # serve the same request by replay
                    stats, sec = delete_with("replay", before, D)
                    row["replay"] = dict(recomputed=int(stats.recomputed), ms=1e3 * sec,
                                         bit_identical_to_bexact=same_memory(before, mems["bexact"]))
                    if "exact" in mems:                           # plain repair's float32 drift
                        row["drift_exact"] = float((mems["exact"].memory - mems["bexact"].memory).abs().max())
                log["requests"].append(row)
        if log is not None and len(self.request_steps) > 1 and "store" in mems:
            # every request deferred to a single replay at the end, from the memory that was never repaired
            D_all = torch.sort(torch.cat([c.events[i] for i in np.flatnonzero(observed)])).values
            replayed = self._copy(mems["store"])
            stats, sec = delete_with("replay", replayed, D_all)
            log["batched_replay"] = dict(events=int(D_all.numel()), recomputed=int(stats.recomputed), ms=1e3 * sec,
                                         bit_identical_to_bexact=same_memory(replayed, mems["bexact"])
                                         if "bexact" in mems else None)
        now = int(ts.grid.T[self.request_steps[-1]])
        return {m: self.statistics(mems[m], store, now) for m in self.methods}, mems

    def run(self, shadows: int = 8, seed: int = 0):
        """Run the deployed world (A observed and deleted, B never observed) and ``shadows`` shadow worlds. Returns a
        table with, for each method, the AUC of the likelihood-ratio test on the scores (query access) and on the
        memories (white-box access), plus the AUC of the raw link score without shadow worlds. The deployed world's
        log goes to ``self.log``."""
        import pandas as pd
        c = self.c
        self.log = dict(requests=[], batched_replay=None)
        target, _ = self.world(c.y == 1, self.log)
        IN = np.random.default_rng(1000 + seed).random((shadows, len(c))) < 0.5   # candidates seen by each shadow
        shadow_stats = {m: np.zeros((shadows, 2, len(c))) for m in self.methods}
        for r in range(shadows):
            stats, _ = self.world(IN[r])
            for m in self.methods:
                shadow_stats[m][r] = stats[m]
        rows = {}
        for m in self.methods:
            row = {}
            for f, name in ((0, "LiRA on scores (AUC)"), (1, "LiRA on memories (AUC)")):
                lam, testable = lira_statistic(shadow_stats[m][:, f, :], IN, target[m][f])
                row[name] = _auc(c.y[testable], lam[testable])
            row["raw score (AUC)"] = _auc(c.y, target[m][0])     # simple check: the score by itself
            rows[m] = row
        return pd.DataFrame(rows).T

    def cost_table(self):
        """The deployed world's log as a table, one row per request: the node updates each method recomputed and its
        time, the replay of the same request, and how far plain repair drifted from bit-exact repair in float32."""
        import pandas as pd
        rows = []
        for q in self.log["requests"]:
            row = {"request": q["request"], "step": q["step"], "users": q["candidates"], "events": q["events"]}
            for m in ("exact", "bexact"):
                if m in q["methods"]:
                    row[f"{m}: updates"] = q["methods"][m]["recomputed"]
                    row[f"{m}: ms"] = q["methods"][m]["ms"]
            if "replay" in q:
                row["replay: updates"] = q["replay"]["recomputed"]
                row["replay: ms"] = q["replay"]["ms"]
                row["replay = bexact (bits)"] = q["replay"]["bit_identical_to_bexact"]
            if "drift_exact" in q:
                row["max |exact - bexact|"] = q["drift_exact"]
            rows.append(row)
        return pd.DataFrame(rows).set_index("request")


# ------------------------------------------------------------------------------------------------ no-memory baseline
def serving_queries(S, ts: TestSteps, j: int, n_neg: int = 100, seed: int = 0):
    """The queries of test step j, each with its true item and ``n_neg`` other random items (as in the streaming
    evaluation and ``scripts/serving_latency.py``). Returns the (src, candidate) pairs of the batch and the current
    time."""
    gen = torch.Generator().manual_seed(seed)
    q = ts.events[j]
    n_items = S.dst_max - S.dst_min + 1
    neg = (S.dst[q].view(-1, 1) - S.dst_min + torch.randint(1, n_items, (q.numel(), n_neg), generator=gen)) % n_items \
        + S.dst_min
    candidates = torch.cat([S.dst[q].view(-1, 1), neg], 1).reshape(-1)
    return S.src[q].repeat_interleave(n_neg + 1), candidates, int(ts.grid.T[j])


def median_time(f, reps: int = 3, warmup: bool = True) -> float:
    """Median run time in seconds of ``f()`` over ``reps`` calls, timed with ``time.perf_counter()``; with
    ``warmup``, one call that is not timed comes first."""
    if warmup:
        f()
    times = []
    for _ in range(reps):
        started = time.perf_counter()
        f()
        times.append(time.perf_counter() - started)
    return float(np.median(times))


@torch.no_grad()
def dygformer_scores(dyg, hist, S, src, cand, now: int, chunk: int = 4000) -> torch.Tensor:
    """DyGFormer logits of the pairs ``(src[i], cand[i])`` at time ``now``, computed ``chunk`` pairs at a time; the
    sequences of the two nodes of each pair come from the history store ``hist``."""
    now_all = torch.full((cand.numel(),), now, dtype=torch.long)
    return torch.cat([dyg(hist, S.t, S.msg, src[i:i + chunk], cand[i:i + chunk], now_all[i:i + chunk])
                      for i in range(0, cand.numel(), chunk)])


def train_dygformer_short(S, L: int = 32, P: int = 1, epochs: int = 1, max_batches: Optional[int] = 100, seed: int = 0,
                          log=print):
    """Train DyGFormer very briefly with the loop of ``scripts/train_dygformer.py``: batches of 200 training events
    in time order, one random negative destination for each positive, BCE loss and Adam at 1e-4, with at most
    ``max_batches`` batches per epoch (None means the whole training period, which takes several minutes per epoch on
    a laptop CPU). Returns the model and its validation AP over the first 20 validation batches, where the history
    store contains all events before each batch."""
    from .dygformer import DyGFormer, HistoryStore
    torch.manual_seed(seed)
    model = DyGFormer(S.msg_dim, L, P)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    bce = torch.nn.BCEWithLogitsLoss()
    negatives = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        hist = HistoryStore(S.src, S.dst, S.t, S.num_nodes, L - 1)
        model.train()
        started = time.perf_counter()
        starts = list(range(0, S.val0, 200))[:max_batches]
        for b in starts:
            ev = torch.arange(b, min(b + 200, S.val0))
            neg = torch.randint(S.dst_min, S.dst_max + 1, (ev.numel(),), generator=negatives)
            optimizer.zero_grad()
            pos = model(hist, S.t, S.msg, S.src[ev], S.dst[ev], S.t[ev])
            ng = model(hist, S.t, S.msg, S.src[ev], neg, S.t[ev])
            loss = bce(pos, torch.ones_like(pos)) + bce(ng, torch.zeros_like(ng))
            loss.backward()
            optimizer.step()
            hist.insert(ev)                                       # the batch joins the history once it has been used
        log(f"DyGFormer epoch {epoch}: {len(starts)} training batches, last loss {loss.item():.3f} "
            f"({time.perf_counter() - started:.0f} s)")
    model.eval()
    hist = HistoryStore(S.src, S.dst, S.t, S.num_nodes, L - 1)
    hist.insert(torch.arange(S.val0))
    val_negatives, aps = torch.Generator().manual_seed(12345), []
    with torch.no_grad():
        for b in list(range(S.val0, S.test0, 200))[:20]:
            ev = torch.arange(b, min(b + 200, S.test0))
            neg = torch.randint(S.dst_min, S.dst_max + 1, (ev.numel(),), generator=val_negatives)
            pos = model(hist, S.t, S.msg, S.src[ev], S.dst[ev], S.t[ev])
            ng = model(hist, S.t, S.msg, S.src[ev], neg, S.t[ev])
            aps.append(average_precision_score(np.r_[np.ones(ev.numel()), np.zeros(ev.numel())],
                                               torch.cat([pos, ng]).numpy()))
            hist.insert(ev)
    return model, float(np.mean(aps))


def saved_memfree_table():
    """Accuracy and serving cost of TGN compared with the models without a memory, read from the stored results: the
    test AP of TGN with the memory carried over from training and with the memory rebuilt with the final weights
    (``results/test_ap_carried`` and ``results/test_ap``, over the seeds that have both), the test AP of DyGFormer
    (``results/dygformer``), the streaming MRR on the same queries (``results/dygformer/same_queries_*``), and the
    time to score a batch of 200 x 101 pairs (``results/serving``)."""
    import pandas as pd
    R = paths.RESULTS
    load = lambda p: json.load(open(p))                                           # noqa: E731
    rows = {}
    for d in ("wikipedia", "reddit", "mooc"):
        rebuilt, carried = [], []
        for p in sorted(glob.glob(str(R / "test_ap" / f"tgn_{d}_s[0-9].json"))):
            name = p.split("/")[-1]
            if re.fullmatch(rf"tgn_{d}_s\d\.json", name) and (R / "test_ap_carried" / name).exists():
                rebuilt.append(load(p)["test_ap"])
                carried.append(load(R / "test_ap_carried" / name)["test_ap"])
        dyg = [load(p) for p in sorted(glob.glob(str(R / "dygformer" / f"dygformer_{d}_s[0-9].json")))]
        same_q = [load(p) for p in sorted(glob.glob(str(R / "dygformer" / f"same_queries_{d}_s[0-9].json")))]
        latency = R / "serving_v2" / f"latency_{d}.json"                          # use the re-timed run if there is one
        latency = latency if latency.exists() else R / "serving" / f"latency_{d}.json"
        timing = load(latency) if latency.exists() else {}
        tgn_mrr = [x["mrr"]["gru"] for x in same_q if x["mrr"].get("gru") is not None]
        rows[d] = {"TGN test AP (carried)": np.mean(carried) if carried else np.nan,
                   "TGN test AP (rebuilt)": np.mean(rebuilt) if rebuilt else np.nan,
                   "DyGFormer test AP": np.mean([x["test_ap"] for x in dyg]) if dyg else np.nan,
                   "TGN MRR (same queries)": np.mean(tgn_mrr) if same_q else np.nan,
                   "DyGFormer MRR": np.mean([x["dygformer"] for x in same_q]) if same_q else np.nan,
                   "TGN ms / batch": 1e3 * timing.get("tgn_score_batch_sec", np.nan),
                   "DyGFormer ms / batch": 1e3 * timing.get("dyg_score_batch_sec", np.nan),
                   "seeds (TGN, DyGFormer)": f"{len(rebuilt)}, {len(dyg)}"}
    table = pd.DataFrame.from_dict(rows, orient="index")                        # a row per dataset
    return table.round({c: (1 if "ms" in c else 3) for c in table.columns if c.startswith(("TGN", "DyG"))})


# ------------------------------------------------------------------------------------------------ Section 11
@torch.no_grad()
def contraction_ratio(cell, d: int, x_dim: int, n: int = 512, seed: int = 0) -> torch.Tensor:
    """Draw ``n`` random pairs of inputs that differ only in their memories (own s, partner p) and return, for each,
    ``||cell(s, p) - cell(s~, p~)||_inf / max(||s - s~||_inf, ||p - p~||_inf)``. A contraction keeps this ratio at or
    below rho < 1."""
    gen = torch.Generator().manual_seed(seed)
    s1, p1 = 3 * torch.randn(n, d, generator=gen), 3 * torch.randn(n, d, generator=gen)
    x = torch.randn(n, x_dim, generator=gen)
    s2, p2 = s1 + torch.randn(n, d, generator=gen), p1 + torch.randn(n, d, generator=gen)
    out1, out2 = cell(torch.cat([s1, p1, x], 1), s1), cell(torch.cat([s2, p2, x], 1), s2)
    return (out1 - out2).abs().amax(1) / torch.maximum((s1 - s2).abs().amax(1), (p1 - p2).abs().amax(1))


@torch.no_grad()
def explain_prediction(model, base, store, table, u: int, v: int, now: int, events: list):
    """Exact counterfactual explanation of the score s(u, v) at time ``now``. For each past event e in ``events`` it
    measures how much the score moves when e is deleted, through the memory (exact repair of a copy of the journaled
    memory ``base``) and through the neighbour list (``store`` without e) together. It also returns the attention
    weight that the embedding layer (PyG's ``TransformerConv``) gives each of u's neighbour events, averaged over the
    heads. Returns ``(influence {event: |score change|}, attention {event: weight})``."""
    n_id = torch.tensor(sorted({u, v}))
    all_id, edge_index, e_id = store(n_id)
    local = {int(x): i for i, x in enumerate(all_id)}
    z, (_, alpha) = model.gnn(base.memory[all_id], base.last_update[all_id], edge_index, table.t[e_id], table.msg[e_id],
                              return_attention=True)
    score0 = float(model.score(z[[local[u]]], z[[local[v]]]))
    attention = {int(e_id[i]): float(alpha[i].mean()) for i in (edge_index[1] == local[u]).nonzero().view(-1).tolist()}
    work = type(base).from_trained(model.memory, table)
    influence = {}
    for e in events:
        D = torch.tensor([e])
        work.copy_state_from(base)
        work.edit(delete=D)
        work.repair("exact")                                      # exact memory without e
        without = store.clone()
        without.remove(D)                                         # neighbour list minus e
        influence[e] = abs(score0 - float(score_pairs(model, work, without, table, torch.tensor([u]),
                                                      torch.tensor([v]), now)))
    return influence, attention


def explanation_summary(infl: dict, att: dict):
    """How much of one prediction attention explains: the part of the total influence that comes from events outside
    the neighbour list that attention can see; the Spearman correlation between attention weights and influence over
    the events attention sees (None if there are fewer than 3); and whether the event with the most attention is also
    the most influential."""
    from scipy.stats import spearmanr
    total = sum(infl.values()) + 1e-12
    outside = sum(x for e, x in infl.items() if e not in att) / total
    common = [e for e in att if e in infl]
    if len(common) < 3:
        return outside, None, None
    rho = float(spearmanr([att[e] for e in common], [infl[e] for e in common]).statistic)
    return outside, rho, max(common, key=att.get) == max(infl, key=infl.get)


# ------------------------------------------------------------------------------------------------ Section 12
FIGURES_V2 = ("protocols", "memfree", "blockinv", "user_level", "repeated", "data_activity")   # make_figures_final2.py
FIGURES_V1 = ("deletion", "deletion_lira", "deletion_full", "repair_age", "late_events", "late_policies", "influence",
              "attention", "certificate", "train_deletion")                                    # make_figures_final.py
_STYLE = {}


def _show(fig):
    """Show a figure. Inside a notebook kernel (Colab, Jupyter) it uses IPython's ``display()`` and then closes the
    figure, so that it is not shown twice; in plain Python (for example in notebooks/bake_outputs.py, which captures
    what plt.show() shows) it calls ``plt.show()``."""
    import matplotlib.pyplot as plt
    try:
        from IPython import get_ipython
        shell = get_ipython()
    except ImportError:
        shell = None
    if shell is None:
        plt.show()
        return
    from IPython.display import display
    display(fig)
    plt.close(fig)


def _figure_script(script: str):
    """Import a figure script (only once) without letting it change the notebook's plotting backend or style. On
    import, the scripts call ``matplotlib.use("Agg")`` and set their rcParams, because they write files; in a
    notebook this would hide all later figures. Returns the module and the script's own style, which is then used for
    its figures only."""
    import matplotlib
    import matplotlib.pyplot as plt
    if script not in _SCRIPTS:
        use = matplotlib.use
        matplotlib.use = lambda *args, **kwargs: None              # keep the current backend (inline, in a notebook)
        try:
            with plt.rc_context():                                 # keep the notebook's own style
                before = dict(plt.rcParams)
                load_script(script)
                _STYLE[script] = {k: v for k, v in plt.rcParams.items() if before.get(k) != v and k != "figure.dpi"}
        finally:
            matplotlib.use = use
    return _SCRIPTS[script], _STYLE.get(script, {})


def blog_figure(name: str):
    """Draw one result figure of the blog post from the stored results and display it, using the same function that
    drew it for the blog (``scripts/make_figures_final2.py`` for ``FIGURES_V2``, ``scripts/make_figures_final.py``
    for ``FIGURES_V1``). The scripts normally write PDF and PNG files through ``save()``; while the function runs,
    ``save()`` shows the figure instead (``_show``) and writes nothing, and the script is imported without changing
    the notebook's backend (``_figure_script``)."""
    import matplotlib.pyplot as plt
    assert name in FIGURES_V2 + FIGURES_V1, f"unknown figure {name!r}"
    module, style = _figure_script("make_figures_final2" if name in FIGURES_V2 else "make_figures_final")
    original_save = module.save
    module.save = lambda fig, fname: _show(fig)
    try:
        with plt.rc_context(style):
            getattr(module, name)()
    finally:
        module.save = original_save


def macro_table(N: dict, name: str, rows: dict, cols: dict, missing: str = "-"):
    """A table of numbers from the blog: cell (row, column) holds ``N[name.format(r=rows[row], c=cols[column])]``,
    taken from the macro files ``report/numbers.json`` and ``report/numbers2.json`` (the numbers the blog post
    quotes). Values that are missing or pending ('??') are shown as ``missing``."""
    import pandas as pd
    value = lambda key: missing if N.get(key, "??") == "??" else N[key]          # noqa: E731
    return pd.DataFrame({column: {row: value(name.format(r=r_key, c=c_key)) for row, r_key in rows.items()}
                         for column, c_key in cols.items()})
