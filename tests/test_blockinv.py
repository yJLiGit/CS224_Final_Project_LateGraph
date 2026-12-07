"""Block-invariant memory updates (lategraph/blockinv.py): once every call is padded to a multiple of the block size,
plain exact repair matches, bit for bit in float32, both replay and a model that never saw the deleted events."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lategraph.blockinv import BlockInvariantTGNMemory                # noqa: E402 (after the path setup)
from lategraph.memory import RetroactiveTGNMemory                     # noqa: E402 (after the path setup)
from test_core import build, synthetic_stream                         # noqa: E402 (after the path setup)


def test_fixed_shape_rows_do_not_depend_on_the_other_rows():
    """The kernel property the class depends on: with a fixed number of rows per call, the result for a row is the
    same whatever the other rows contain and wherever the row is placed."""
    torch.manual_seed(0)
    cell, rows_per_call = torch.nn.GRUCell(64, 32), 16
    x, h = torch.randn(rows_per_call, 64), torch.randn(rows_per_call, 32)
    reference = cell(x, h)
    for _ in range(50):
        m = int(torch.randint(1, rows_per_call, (1,)))
        rows, positions = torch.randperm(rows_per_call)[:m], torch.randperm(rows_per_call)[:m]
        x_other, h_other = torch.randn(rows_per_call, 64), torch.randn(rows_per_call, 32)
        x_other[positions], h_other[positions] = x[rows], h[rows]
        assert torch.equal(cell(x_other, h_other)[positions], reference[rows])


def test_rows_do_not_depend_on_the_number_of_blocks():
    """The class pads to a multiple of the block size and issues one call: a row's result must depend neither on the
    number of blocks in the call nor on which block holds the row."""
    torch.manual_seed(1)
    cell, block = torch.nn.GRUCell(64, 32), 16
    for _ in range(20):
        k1, k2 = int(torch.randint(1, 9, (1,))), int(torch.randint(1, 9, (1,)))
        x1, h1 = torch.randn(k1 * block, 64), torch.randn(k1 * block, 32)
        x2, h2 = torch.randn(k2 * block, 64), torch.randn(k2 * block, 32)
        row, position = int(torch.randint(0, k1 * block, (1,))), int(torch.randint(0, k2 * block, (1,)))
        x2[position], h2[position] = x1[row], h1[row]
        assert torch.equal(cell(x2, h2)[position], cell(x1, h1)[row])


def processed(cls, model, table, test, step, steps, left_out=None, block=8):
    """A memory of class ``cls`` (with ``block`` rows per block) after the first ``steps`` test steps, leaving out
    the events in ``left_out``."""
    memory = cls.from_trained(model.memory, table)
    memory.block = block
    for k in range(steps):
        events = test[step[test] == k]
        if left_out is not None:
            events = events[~torch.isin(events, left_out)]
        memory.advance(events)
    return memory


def test_block_invariant_repair_equals_never_seeing_the_events_bit_for_bit():
    """float32 with 2 threads (where BLAS rounding depends on the shape of a call): after deleting between 1 and 40
    random past events, exact repair of the block-invariant memory, recomputing only the cone, matches replay and a
    fresh run on the corrected stream bit for bit."""
    torch.set_num_threads(2)                         # tests/conftest.py restores it after the test
    S = synthetic_stream(E=4000, users=80, items=40, seed=3)
    model, grid, table, step, test = build(S, steps=30, bq=40, seed=1)
    steps = 30
    rng = np.random.default_rng(0)
    base = processed(BlockInvariantTGNMemory, model, table, test, step, steps)
    window = test[(step[test] >= 0) & (step[test] < steps)]
    for trial in range(12):
        n_deleted = int(rng.choice([1, 3, 10, 40]))
        deleted = torch.from_numpy(np.sort(rng.choice(window.numpy(), n_deleted, replace=False)))
        repaired = BlockInvariantTGNMemory.from_trained(model.memory, table).copy_state_from(base)
        repaired.edit(delete=deleted)
        stats = repaired.repair("exact")
        replayed = BlockInvariantTGNMemory.from_trained(model.memory, table).copy_state_from(base)
        replayed.edit(delete=deleted)
        replayed.repair("replay")
        never = processed(BlockInvariantTGNMemory, model, table, test, step, steps, left_out=deleted)
        for other in (replayed, never):
            assert torch.equal(repaired.memory, other.memory) and torch.equal(repaired.last_update, other.last_update)
        assert stats.recomputed <= stats.window_updates


def test_block_invariant_memory_computes_the_same_function():
    """Only the rounding differs: the block-invariant memory matches the plain one to float32 precision.

    With a single thread the two agree bit for bit. With several threads BLAS rounds a padded call differently from
    an unpadded one, and these last-bit differences (around 1e-7 at first) build up over the 20 recurrent steps to
    around 1e-5 (measured: 1.05e-5 with 2 threads on the laptop's default BLAS). The tolerance of 1e-4 allows for that
    drift, whereas a real bug would be far larger: keeping the wrong rows of a padded call (a padding error) produces
    differences of 2.0."""
    S = synthetic_stream(E=3000, seed=5)
    model, grid, table, step, test = build(S, steps=20, bq=30, seed=2)
    plain = processed(RetroactiveTGNMemory, model, table, test, step, 20)
    padded = processed(BlockInvariantTGNMemory, model, table, test, step, 20)
    assert float((plain.memory - padded.memory).abs().max()) < 1e-4
    assert torch.equal(plain.last_update, padded.last_update)
