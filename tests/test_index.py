"""Repair with the step index (the default) produces exactly what walking every step produces: the same memory,
last-update times and journal, bit for bit, for exact, eps and k-hop repair, for chains of repairs and for a short
journal. Also covers repair_auto, the structural count of the cone, memoized repair and bit-exact repair."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_core import build, synthetic_stream                          # noqa: E402 (after the path setup)
from lategraph.data import BatchGrid                                   # noqa: E402 (after the path setup)
from lategraph.memory import EventTable, RetroactiveTGNMemory, khop_mask_for   # noqa: E402 (after the path setup)
from lategraph.model import TGN, TGNConfig                             # noqa: E402 (after the path setup)


def same_state(a, b, atol=None):
    """``a`` and ``b`` hold the same memory, last-update times and journal: bit for bit, or (with ``atol``)
    floating-point values within ``atol`` and all the rest (nodes, partners, events, times) exactly."""
    def equal(x, y):
        if atol is None or not x.is_floating_point():
            return torch.equal(x, y)
        return torch.allclose(x, y, rtol=0, atol=atol)
    assert equal(a.memory, b.memory) and torch.equal(a.last_update, b.last_update)
    assert set(a.journal) == set(b.journal)
    for k in a.journal:
        for f in ("nodes", "other", "eid", "pre_mem", "pre_lu", "post_mem", "post_lu"):
            assert equal(getattr(a.journal[k], f), getattr(b.journal[k], f)), (k, f)


def deployed(S, model, steps, held=None, bq=20):
    """The test period in ``steps`` steps of ``bq`` events and a memory journaled through all of them, without the
    events in ``held``. Returns (event table, step of each event, the test events of the window, the memory)."""
    grid = BatchGrid(S.t, S.test0, bq, steps)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    window = test[step[test] < grid.J]
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    base.warmup(0, S.test0)
    for k in range(grid.J):
        events = window[step[window] == k]
        base.advance(events if held is None else events[~torch.isin(events, held)])
    return table, step, window, base


def fresh(model, table, n=2):
    """``n`` empty memories carrying the model's weights."""
    return [RetroactiveTGNMemory.from_trained(model.memory, table) for _ in range(n)]


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("horizon", [None, 12])
def test_indexed_repair_is_bitwise_equal_to_the_full_walk(ties, horizon):
    """Random edits repaired once with the step index and once by walking every step: the states and statistics are
    identical, also for a second edit made on the repaired state (which reads the journal written by the first
    repair)."""
    S = synthetic_stream(ties=ties, seed=3)
    model, grid, table, step, test = build(S, steps=30, std=0.2)
    rng = np.random.default_rng(1)
    window = test[step[test] < grid.J]
    missing = torch.zeros(S.num_events, dtype=torch.bool)
    missing[window[torch.from_numpy(rng.random(window.numel()) < 0.15)]] = True
    base = RetroactiveTGNMemory.from_trained(model.memory, table, horizon=horizon)
    base.warmup(0, S.test0)
    for k in range(grid.J):
        base.advance(window[(step[window] == k) & ~missing[window]])
    repairable = step[window] >= base.oldest_repairable_step()
    present = window[repairable & ~missing[window]].numpy()
    absent = window[repairable & missing[window]].numpy()
    indexed, walked = (RetroactiveTGNMemory.from_trained(model.memory, table, horizon=horizon) for _ in range(2))
    for trial in range(40):
        insert = torch.from_numpy(rng.choice(absent, int(rng.integers(0, 4)), replace=False)).long()
        delete = torch.from_numpy(rng.choice(present, int(rng.integers(1 if insert.numel() == 0 else 0, 4)),
                                             replace=False)).long()
        mode = ["exact", "eps", "khop"][trial % 3]
        mask = None
        if mode == "khop":
            edited = torch.cat([insert, delete])
            mask = khop_mask_for(table, torch.cat([S.src[edited], S.dst[edited]]).unique(), window, 1, S.num_nodes)
        indexed.copy_state_from(base)
        walked.copy_state_from(base)
        walked.use_index = False
        for memory in (indexed, walked):
            memory.edit(insert=insert, delete=delete)
        si = indexed.repair(mode, eps=0.05, khop_mask=mask)
        sw = walked.repair(mode, eps=0.05, khop_mask=mask)
        same_state(indexed, walked)
        assert (si.recomputed, si.skipped, si.window_updates, si.changed_nodes) == \
            (sw.recomputed, sw.skipped, sw.window_updates, sw.changed_nodes)
        assert si.extra["visited_steps"] <= si.steps
        if present.size > 8:                       # a second edit, made on the repaired state
            second = torch.from_numpy(rng.choice(present, 2, replace=False)).long()
            second = second[~torch.isin(second, delete)]
            for memory in (indexed, walked):
                memory.edit(delete=second)
                memory.repair(mode, eps=0.05, khop_mask=mask)
            same_state(indexed, walked)


@pytest.mark.parametrize("batch_exact", [True, False])
def test_auto_repair_equals_exact_whichever_way_it_goes(batch_exact):
    """repair_auto either completes exact repair within its budget or undoes it and replays (forced here with a huge
    and a zero budget). With batch_exact=True, memory and journal equal bit-exact repair's either way, on any BLAS.
    Plain exact repair recomputes only the cone's rows, and a product with fewer rows can round differently from the
    whole steps of a replay (in float64 it does with Intel MKL, not with the laptop's default BLAS), in which case both
    ways agree up to rounding."""
    S = synthetic_stream(seed=11)
    S.msg = S.msg.double()
    torch.manual_seed(0)
    model = TGN(S.num_nodes, S.msg_dim, TGNConfig()).double()
    model.memory.reset_state()
    model.eval()
    table, step, window, base = deployed(S, model, steps=20)
    rng = np.random.default_rng(5)
    exact, auto = fresh(model, table)
    outcomes = set()
    for trial in range(12):
        delete = torch.from_numpy(rng.choice(window.numpy(), 2, replace=False)).long()
        exact.copy_state_from(base)
        exact.edit(delete=delete)
        exact.repair("exact", batch_exact=batch_exact)
        for budget in (1e9, 0.0):
            auto.copy_state_from(base)
            auto.edit(delete=delete)
            outcomes.add(auto.repair_auto(budget=budget, batch_exact=batch_exact).extra["auto"])
            same_state(exact, auto, atol=None if batch_exact else 1e-12)
    assert outcomes == {"repair", "replay"}


def test_structural_cone_counts_what_exact_repair_recomputes():
    """structural_cone() walks the same steps as exact repair without computing any update: same cone, same steps,
    same window, and the memory is left untouched."""
    S = synthetic_stream(seed=11)
    model = TGN(S.num_nodes, S.msg_dim).eval()
    grid = BatchGrid(S.t, S.test0, 20, 30)
    test = torch.arange(S.test0, S.num_events)
    window = test[grid.step_of_time(S.t[test]) < grid.J]
    rng = np.random.default_rng(5)
    held = window[torch.from_numpy(rng.random(window.numel()) < 0.1)]
    table, step, window, base = deployed(S, model, steps=30, held=held)
    present = window[~torch.isin(window, held)]
    (memory,) = fresh(model, table, 1)
    for trial in range(40):
        insert = held[torch.from_numpy(rng.choice(held.numel(), int(rng.integers(0, 3)), replace=False)).long()]
        delete = present[torch.from_numpy(rng.choice(present.numel(), int(rng.integers(1, 3)), replace=False)).long()]
        memory.copy_state_from(base)
        memory.edit(insert=insert, delete=delete)
        cone = memory.structural_cone()
        untouched = memory.memory.clone()
        stats = memory.repair("exact")
        assert (cone["recomputed"], cone["visited"], cone["window"]) == \
            (stats.recomputed, stats.extra["visited_steps"], stats.window_updates)
        memory.copy_state_from(base)
        memory.edit(insert=insert, delete=delete)
        assert torch.equal(memory.memory, untouched)                    # the count changed nothing


def test_memoized_repair_gives_the_same_state_with_at_most_the_same_work():
    """Pruning by value (memo=True) ends a change where a recomputed update matches the journal bit for bit; memory,
    last updates and journal stay exactly those of exact repair."""
    S = synthetic_stream(seed=12)
    model = TGN(S.num_nodes, S.msg_dim).eval()
    table, step, window, base = deployed(S, model, steps=30)
    rng = np.random.default_rng(6)
    plain, memo = fresh(model, table)
    for trial in range(30):
        delete = window[torch.from_numpy(rng.choice(window.numel(), int(rng.integers(1, 4)), replace=False)).long()]
        plain.copy_state_from(base)
        plain.edit(delete=delete)
        sp = plain.repair("exact")
        memo.copy_state_from(base)
        memo.edit(delete=delete)
        sm = memo.repair("exact", memo=True)
        same_state(plain, memo)
        assert sm.recomputed <= sp.recomputed


def test_batch_exact_repair_is_bit_identical_to_replay_in_float32():
    """batch_exact=True recomputes each visited step for all its nodes in a single call, so even in float32 the
    repaired memory equals the replay's bit for bit."""
    S = synthetic_stream(seed=13)
    model = TGN(S.num_nodes, S.msg_dim).eval()
    table, step, window, base = deployed(S, model, steps=30)
    rng = np.random.default_rng(9)
    bit_exact, replayed = fresh(model, table)
    for trial in range(30):
        delete = window[torch.from_numpy(rng.choice(window.numel(), int(rng.integers(1, 4)), replace=False)).long()]
        bit_exact.copy_state_from(base)
        bit_exact.edit(delete=delete)
        bit_exact.repair("exact", batch_exact=True)
        replayed.copy_state_from(base)
        replayed.edit(delete=delete)
        replayed.repair("replay")
        assert torch.equal(bit_exact.memory, replayed.memory) and torch.equal(bit_exact.last_update, replayed.last_update)


def test_count_then_decide_with_bit_exact_repair_equals_replay_bit_for_bit():
    """repair_auto(policy='predict', batch_exact=True) counts the cone and then repairs or replays: in float32 it
    produces the replay's memory bit for bit whatever it decides (cone limits 0, 0.5 and 1), and turning off the
    instrumentation of the replay path (count_changed) changes no memory."""
    S = synthetic_stream(E=3000, users=60, items=30, seed=4)
    model, grid, table, step, test = build(S, steps=20, bq=20, seed=1)
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    base.warmup(0, S.test0)
    for k in range(grid.J):
        base.advance(test[step[test] == k])
    rng = np.random.default_rng(0)
    for trial in range(8):
        deleted = torch.tensor([int(rng.choice(test.numpy()))])
        replayed = RetroactiveTGNMemory.from_trained(model.memory, table).copy_state_from(base)
        replayed.count_changed = False
        replayed.edit(delete=deleted)
        replayed.repair("replay")
        for limit in (0.0, 0.5, 1.0):
            auto = RetroactiveTGNMemory.from_trained(model.memory, table).copy_state_from(base)
            auto.edit(delete=deleted)
            auto.repair_auto(policy="predict", cone_limit=limit, batch_exact=True)
            assert torch.equal(auto.memory, replayed.memory) and torch.equal(auto.last_update, replayed.last_update)
        instrumented = RetroactiveTGNMemory.from_trained(model.memory, table).copy_state_from(base)
        instrumented.edit(delete=deleted)
        instrumented.repair("replay")
        assert torch.equal(instrumented.memory, replayed.memory)
