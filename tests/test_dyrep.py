"""The DyRep-style memory (lategraph/dyrep.py): exact repair, whose cone passes through a node's own memory, its
partner's, its partner's neighbours' and changed neighbour lists, matches recomputing the corrected stream from the
beginning."""
import contextlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_core import synthetic_stream                                  # noqa: E402 (after the path setup)
from lategraph.data import BatchGrid                                    # noqa: E402 (after the path setup)
from lategraph.dyrep import DyRep, RetroactiveDyRepMemory               # noqa: E402 (after the path setup)
from lategraph.memory import EventTable                                 # noqa: E402 (after the path setup)


@contextlib.contextmanager
def default_dtype(dtype):
    """Use ``dtype`` as torch's default floating-point type within the block."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def test_dyrep_exact_repair_equals_recomputation():
    """Random insertions and deletions, in float64: exact repair and replay both reproduce the memory (and exact
    repair also the last-update times and neighbour lists) of a memory that processed the corrected steps from the
    start, and on average exact repair recomputes less than replay."""
    with default_dtype(torch.float64):
        S = synthetic_stream(seed=11)
        S.msg = S.msg.double()
        torch.manual_seed(0)
        model = DyRep(S.num_nodes, S.msg_dim, memory_dim=16, time_dim=8, emb_dim=16, n_neighbors=4).eval()
        grid = BatchGrid(S.t, S.test0, 20, 20)
        step = torch.full((S.num_events,), -1, dtype=torch.long)
        test = torch.arange(S.test0, S.num_events)
        step[test] = grid.step_of_time(S.t[test])
        table = EventTable(S.src, S.dst, S.t, S.msg, step)
        window = test[step[test] < grid.J]
        rng = np.random.default_rng(0)
        missing = torch.zeros(S.num_events, dtype=torch.bool)       # events held back at first (inserted later on)
        missing[window[torch.from_numpy(rng.random(window.numel()) < 0.1)]] = True
        step_events = [window[(step[window] == k) & ~missing[window]] for k in range(grid.J)]
        base = RetroactiveDyRepMemory(model, table, S.test0)
        for events in step_events:
            base.advance(events)
        present, absent = window[~missing[window]].numpy(), window[missing[window]].numpy()
        work = RetroactiveDyRepMemory(model, table, S.test0)
        cone_share = []
        for trial in range(25):
            insert = torch.from_numpy(rng.choice(absent, int(rng.integers(0, 3)), replace=False)).long()
            delete = torch.from_numpy(rng.choice(present, int(rng.integers(1 if insert.numel() == 0 else 0, 3)),
                                                 replace=False)).long()
            work.copy_state_from(base)
            work.edit(insert=insert, delete=delete)
            exact = work.repair("exact")
            reference = RetroactiveDyRepMemory(model, table, S.test0)
            for k, events in enumerate(step_events):
                kept = events[~torch.isin(events, delete)]
                reference.advance(torch.unique(torch.cat([kept, insert[step[insert] == k]])))
            assert (work.memory - reference.memory).abs().max() <= 1e-10, trial
            assert torch.equal(work.last_update, reference.last_update)
            assert torch.equal(work.store.e_id, reference.store.e_id)
            work.copy_state_from(base)
            work.edit(insert=insert, delete=delete)
            replay = work.repair("replay")
            assert (work.memory - reference.memory).abs().max() <= 1e-10
            cone_share.append(exact.recomputed / max(replay.recomputed, 1))
        assert np.mean(cone_share) < 1.0
