"""After exact repair of a deletion, the journal holds no trace of the deleted events either: the memory, the
last-update times and every journal record (nodes, partners, events, and the memories before and after each update)
equal those of a memory that never saw them. Checked in float64 on the synthetic stream: bit for bit with
block-invariant updates (on every BLAS we tried); for the plain memory, nodes, partners, events and times match
exactly and memories up to float64 rounding (a product with fewer rows may round differently, as it does with Intel
MKL but not with the laptop's default BLAS)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_core import build, synthetic_stream                          # noqa: E402 (after the path setup)
from test_index import same_state                                      # noqa: E402 (after the path setup)
from lategraph.blockinv import BlockInvariantTGNMemory                 # noqa: E402 (after the path setup)
from lategraph.memory import RetroactiveTGNMemory                      # noqa: E402 (after the path setup)


def journaled(cls, model, table, S, window, step, steps, keep=None):
    """A memory of class ``cls`` that has processed the history and ``steps`` test steps of ``window`` with a journal
    (restricted to the events where ``keep`` is true, when given)."""
    memory = cls.from_trained(model.memory, table)
    memory.reset_state()
    memory.warmup(0, S.test0)
    for k in range(steps):
        in_step = step[window] == k
        memory.advance(window[in_step if keep is None else in_step & keep])
    return memory


@pytest.mark.parametrize("cls", [BlockInvariantTGNMemory, RetroactiveTGNMemory])
def test_exact_repair_purges_the_journal(cls):
    """Ten random deletions of 1 to 5 events, each repaired exactly and compared against a memory that never saw
    them."""
    S = synthetic_stream(ties=False, seed=5)
    model, grid, table, step, test = build(S, steps=30, std=0.2, double=True)
    rng = np.random.default_rng(2)
    window = test[step[test] < grid.J]
    for trial in range(10):
        deleted = torch.from_numpy(rng.choice(window.numpy(), int(rng.integers(1, 6)), replace=False)).long()
        repaired = journaled(cls, model, table, S, window, step, grid.J)
        repaired.edit(delete=deleted)
        repaired.repair("exact")
        never = journaled(cls, model, table, S, window, step, grid.J, keep=~torch.isin(window, deleted))
        same_state(repaired, never, atol=None if cls is BlockInvariantTGNMemory else 1e-12)
