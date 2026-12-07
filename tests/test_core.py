"""Unit tests of the memory kernel, exact repair and the neighbour store, on a small synthetic stream (no downloads).

Run them with:  pytest -q tests/

The helpers ``synthetic_stream`` and ``build`` are also used by the other test files.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph.data import BatchGrid, EventStream                     # noqa: E402 (after the path setup)
from lategraph.memory import EventTable, RetroactiveTGNMemory         # noqa: E402 (after the path setup)
from lategraph.model import TGN                                       # noqa: E402 (after the path setup)
from lategraph.neighbors import TimeOrderedNeighborStore              # noqa: E402 (after the path setup)


def synthetic_stream(E=3000, users=60, items=30, seed=0, ties=False):
    """A random bipartite stream of ``E`` events between ``users`` users and ``items`` items, with 8 features per
    event and a 70 / 15 / 15 split by position; timestamps increase strictly, or (with ``ties``) many of them are
    equal."""
    gen = torch.Generator().manual_seed(seed)
    src = torch.randint(0, users, (E,), generator=gen)
    dst = torch.randint(users, users + items, (E,), generator=gen)
    if ties:
        t = torch.sort(torch.randint(0, E // 3, (E,), generator=gen)).values
    else:
        t = torch.arange(E) * 7 + torch.randint(0, 5, (E,), generator=gen)
    msg = torch.randn(E, 8, generator=gen)
    return EventStream("synthetic", src, dst, t.long(), msg, users + items, users, users + items - 1, int(E * .7),
                       int(E * .85))


def build(S, steps=20, bq=20, seed=0, std=0.3, double=False):
    """A TGN with random weights of standard deviation ``std`` (large enough for non-trivial updates), in eval mode
    and optionally in float64, plus the test period cut into ``steps`` steps of ``bq`` events. Returns ``(model,
    grid, event table, step of each event (-1 for the history), test event ids)``."""
    torch.manual_seed(seed)
    model = TGN(S.num_nodes, S.msg_dim)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=std)
    if double:
        model = model.double()
        S.msg = S.msg.double()
        model.memory.reset_state()                    # otherwise PyG's message store holds float32 placeholders
    model.eval()
    grid = BatchGrid(S.t, S.test0, bq, steps)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    return model, grid, EventTable(S.src, S.dst, S.t, S.msg, step), step, test


def copy_of(model, table, base):
    """A new memory with the model's weights and the same state as ``base``."""
    return RetroactiveTGNMemory.from_trained(model.memory, table).copy_state_from(base)


def test_kernel_matches_pyg_tgnmemory():
    """Without equal timestamps, our update equals PyG's TGNMemory in eval mode, batch after batch. Run in float64,
    so that the rounding differences of the two summation orders do not grow through the random, chaotic weights."""
    S = synthetic_stream()
    model, grid, table, step, test = build(S, double=True)
    ours = RetroactiveTGNMemory.from_trained(model.memory, table)
    pyg = model.memory
    pyg.reset_state()
    for begin in range(0, 2000, 40):
        batch = torch.arange(begin, begin + 40)
        pyg.update_state(S.src[batch], S.dst[batch], S.t[batch], S.msg[batch])
        ours.apply(batch)
        assert torch.allclose(pyg.memory, ours.memory, atol=1e-10)
        assert torch.equal(pyg.last_update, ours.last_update)


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exact_repair_equals_sequential_recomputation(ties, dtype):
    """Random insertions and deletions of past events: exact repair and replay both reproduce the memory obtained by
    processing the corrected steps from the first edited one. Tested in float32 with realistic weights (reordered
    sums differ by about 1e-7) and in float64 with large weights, where any logic error would far exceed the 1e-12
    tolerance."""
    S = synthetic_stream(ties=ties)
    double = dtype == torch.float64
    model, grid, table, step, test = build(S, std=0.3 if double else 0.05, double=double)
    rng = np.random.default_rng(0)
    window = test[step[test] < grid.J]
    missing = torch.zeros(S.num_events, dtype=torch.bool)            # events held back at first (inserted later on)
    missing[window[torch.from_numpy(rng.random(window.numel()) < 0.1)]] = True
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    base.warmup(0, S.test0)
    before_step, step_events = [], []                                # the state before each step, and its events
    for k in range(grid.J):
        events = window[(step[window] == k) & ~missing[window]]
        before_step.append((base.memory.clone(), base.last_update.clone()))
        step_events.append(events)
        base.advance(events)
    work = RetroactiveTGNMemory.from_trained(model.memory, table)
    reference = RetroactiveTGNMemory.from_trained(model.memory, table)
    present, absent = window[~missing[window]].numpy(), window[missing[window]].numpy()
    tolerance = 1e-12 if double else 1e-5
    for trial in range(60):
        insert = torch.from_numpy(rng.choice(absent, int(rng.integers(0, 3)), replace=False)).long()
        delete = torch.from_numpy(rng.choice(present, int(rng.integers(1 if insert.numel() == 0 else 0, 3)),
                                             replace=False)).long()
        k0 = int(torch.cat([step[insert], step[delete]]).min())
        for mode in ("exact", "replay"):
            work.copy_state_from(base)
            work.edit(insert=insert, delete=delete)
            work.repair(mode)
            reference.memory.copy_(before_step[k0][0])               # the corrected steps from k0 onward, one at a time
            reference.last_update.copy_(before_step[k0][1])
            for k in range(k0, grid.J):
                kept = step_events[k][~torch.isin(step_events[k], delete)]
                reference.apply(torch.unique(torch.cat([kept, insert[step[insert] == k]])))
            assert (work.memory - reference.memory).abs().max() <= tolerance, (trial, mode)
            assert torch.equal(work.last_update, reference.last_update)


def test_eps_zero_equals_exact_and_eps_saves_work():
    """eps-repair with eps = 0 equals exact repair (up to float32 rounding), and a large eps never recomputes more
    than exact repair."""
    S = synthetic_stream()
    model, grid, table, step, test = build(S)
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    base.warmup(0, S.test0)
    window = test[step[test] < grid.J]
    for k in range(grid.J):
        base.advance(window[step[window] == k])
    deleted = window[:3]
    repaired = {}
    for name, kwargs in (("exact", dict(mode="exact")), ("eps0", dict(mode="eps", eps=0.0)),
                         ("eps.5", dict(mode="eps", eps=0.5))):
        memory = copy_of(model, table, base)
        memory.edit(delete=deleted)
        repaired[name] = (memory, memory.repair(**kwargs))
    assert (repaired["exact"][0].memory - repaired["eps0"][0].memory).abs().max() <= 1e-6
    assert torch.equal(repaired["exact"][0].last_update, repaired["eps0"][0].last_update)
    assert repaired["eps.5"][1].recomputed <= repaired["exact"][1].recomputed


def test_neighbor_store_is_order_invariant_and_supports_deletion():
    """The store's rows depend only on the set of events it holds: the same events inserted in shuffled order give
    the same rows, and removing events gives the rows of a store that never had them."""
    S = synthetic_stream(E=800)
    events = torch.arange(S.num_events)
    in_order = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, 5)
    in_order.insert(events)
    scrambled = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, 5)
    for chunk in events[torch.randperm(events.numel(), generator=torch.Generator().manual_seed(1))].split(37):
        scrambled.insert(chunk)
    assert torch.equal(in_order.e_id, scrambled.e_id)
    removed = events[::7]
    in_order.remove(removed)
    keep = torch.ones(S.num_events, dtype=torch.bool)
    keep[removed] = False
    rebuilt = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, 5)
    rebuilt.rebuild_from(keep)
    assert torch.equal(in_order.e_id, rebuilt.e_id)
