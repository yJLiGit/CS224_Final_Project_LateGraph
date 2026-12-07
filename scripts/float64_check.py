"""In float64, does plain exact repair match never having seen the deleted events bit for bit? That depends on the BLAS.

  python scripts/float64_check.py          -> results/blockinv_mkl/float64_<blas>.json   (blas: default, mkl)

Uses the synthetic stream of the unit tests (tests/test_core.py: a float64 TGN, 30 steps) and ten random deletions of
1-5 events. Plain exact repair (RetroactiveTGNMemory) and block-invariant exact repair (BlockInvariantTGNMemory) are
each compared bit for bit with a fresh run on the corrected stream, as in tests/test_journal_purge.py. With the laptop's
default BLAS both are bit-identical; with Intel's MKL only the block-invariant memory is.
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
from test_core import build, synthetic_stream                         # noqa: E402
from lategraph.blockinv import BlockInvariantTGNMemory                # noqa: E402
from lategraph.memory import RetroactiveTGNMemory                     # noqa: E402


def journaled(cls, model, table, S, window, step, steps, keep=None):
    """A memory of class ``cls`` that processed the history and the test steps of ``window`` (restricted to events
    where ``keep`` holds)."""
    memory = cls.from_trained(model.memory, table)
    memory.reset_state()
    memory.warmup(0, S.test0)
    for k in range(steps):
        in_step = step[window] == k
        memory.advance(window[in_step if keep is None else in_step & keep])
    return memory


def main():
    """Run ten deletions with each memory class and write how many repairs were bit-identical to never seeing the
    events."""
    blas = "mkl" if "BLAS_INFO=mkl" in torch.__config__.show() else "default"     # MKL, else the default
    S = synthetic_stream(ties=False, seed=5)
    model, grid, table, step, test = build(S, steps=30, std=0.2, double=True)
    window = test[step[test] < grid.J]
    out = dict(env=dict(torch=torch.__version__, blas=blas, machine=platform.machine()), trials=10)
    for cls in (RetroactiveTGNMemory, BlockInvariantTGNMemory):
        rng = np.random.default_rng(2)                                # both memories get the same deletions
        identical, largest = 0, 0.0
        for _ in range(10):
            deleted = torch.from_numpy(rng.choice(window.numpy(), int(rng.integers(1, 6)), replace=False)).long()
            repaired = journaled(cls, model, table, S, window, step, grid.J)
            repaired.edit(delete=deleted)
            repaired.repair("exact")
            never = journaled(cls, model, table, S, window, step, grid.J, keep=~torch.isin(window, deleted))
            identical += bool(torch.equal(repaired.memory, never.memory) and torch.equal(repaired.last_update, never.last_update))
            largest = max(largest, float((repaired.memory - never.memory).abs().max()))
        out[cls.__name__] = dict(bit_identical=identical, max_abs_diff=largest)
        print(f"{blas}: {cls.__name__} bit-identical in {identical} of 10 deletions (largest difference {largest:.1e})")
    folder = REPO / "results" / "blockinv_mkl"
    folder.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(folder / f"float64_{blas}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
