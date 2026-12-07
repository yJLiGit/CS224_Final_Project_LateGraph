"""The other memory models: the contractive cells are true contractions, exact repair remains exact for the RNN
updater (of JODIE and DyRep) and for the contractive cells, and the bounds of eps- and delta-bounded repair hold,
including over sequences of requests."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_core import synthetic_stream                                 # noqa: E402 (after the path setup)
from lategraph.data import BatchGrid                                   # noqa: E402 (after the path setup)
from lategraph.memory import EventTable, RetroactiveTGNMemory          # noqa: E402 (after the path setup)
from lategraph.model import TGN, TGNConfig, ContractiveRNNCell, ContractiveSSMCell     # noqa: E402 (sys.path)


def deployed(S, model, steps=25, bq=20):
    """The test period in ``steps`` steps of ``bq`` events and a memory journaled through all of them. Returns (event
    table, step of each event, the test events of the window, the memory)."""
    grid = BatchGrid(S.t, S.test0, bq, steps)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    window = test[step[test] < grid.J]
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    base.warmup(0, S.test0)
    for k in range(grid.J):
        base.advance(window[step[window] == k])
    return table, step, window, base


def contractive_model(S, kw, seed, double):
    """A TGN in eval mode whose memory cell is given by ``kw``, with large random cell weights (std 0.5)."""
    torch.manual_seed(seed)
    model = TGN(S.num_nodes, S.msg_dim, TGNConfig(**kw))
    if double:
        model = model.double()
        model.memory.reset_state()                    # before eval(): otherwise PyG keeps float32 message placeholders
    model.eval()
    for p in model.memory.gru.parameters():
        torch.nn.init.normal_(p, std=0.5)
    return model


def repaired(memory, base, deleted, mode, **kw):
    """Repair a copy of ``base`` after deleting ``deleted`` and return the repair statistics."""
    memory.copy_state_from(base)
    memory.edit(delete=deleted)
    return memory.repair(mode, **kw)


def assert_contraction(cell, rho, inputs, norm, tol):
    """``||cell(s, p) - cell(s~, p~)|| <= rho * max(||s - s~||, ||p - p~||)`` for 200 random pairs of inputs."""
    d, extra, x_scale = inputs
    for _ in range(200):
        s, p, x = torch.randn(64, d) * 3, torch.randn(64, d) * 3, torch.randn(64, extra) * x_scale
        s2, p2 = s + torch.randn(64, d) * 0.5, p + torch.randn(64, d) * 0.5
        gap = norm(cell(torch.cat([s, p, x], 1), s) - cell(torch.cat([s2, p2, x], 1), s2))
        assert bool((gap <= rho * torch.maximum(norm(s - s2), norm(p - p2)) + tol).all())


def test_contractive_cell_is_a_contraction_for_any_input():
    """ContractiveRNNCell with large weights: rho respects its guarantee and each update is a contraction (inf-norm)."""
    torch.manual_seed(0)
    d, extra = 16, 12
    cell = ContractiveRNNCell(2 * d + extra, d, a_min=0.3, c=0.6)
    for p in cell.parameters():
        torch.nn.init.normal_(p, std=2.0)             # large weights, so the constraint must do the work
    rho = cell.rho()
    assert rho <= 1 - 0.3 * (1 - 0.6) + 1e-6
    assert_contraction(cell, rho, (d, extra, 1.0), lambda v: v.abs().amax(1), 1e-6)


@pytest.mark.parametrize("heads", [0, 1, 4])
def test_ssm_cell_is_a_contraction_for_any_input(heads):
    """The selective state-space memory: its decay varies from event to event, yet the bound holds (in the inf-norm
    with a decay per dimension, in the largest L2 norm of a head with a decay per head)."""
    torch.manual_seed(1)
    d, extra = 16, 12
    cell = ContractiveSSMCell(2 * d + extra, d, l_max=0.7, c=0.6, heads=heads)
    for p in cell.parameters():
        torch.nn.init.normal_(p, std=2.0)
    rho = cell.rho()
    assert rho <= 0.7 + 0.3 * 0.6 + 1e-6
    assert_contraction(cell, rho, (d, extra, 3.0), cell.norm, 1e-5)
    if heads == 1:                                    # spectral bound: larger (dense) weights than row L1
        assert float(cell.weight().detach().abs().sum(1).max()) > 1.5 * cell.c


def test_mixer_reads_no_memory_but_reads_the_neighbour_list():
    """GraphMixer's embedding does not use the memories at all, but it changes when a neighbour event is removed."""
    S = synthetic_stream(seed=6)
    torch.manual_seed(0)
    model = TGN(S.num_nodes, S.msg_dim, TGNConfig(emb="mixer")).eval()
    n, k = 30, 40
    edge_index = torch.stack([torch.randint(0, n, (k,)), torch.randint(0, n, (k,))])
    t_e, msg_e = torch.randint(0, 1000, (k,)), torch.randn(k, S.msg_dim)
    mem1, mem2, lu = torch.randn(n, 100), torch.randn(n, 100), torch.zeros(n, dtype=torch.long)
    z1 = model.embed(mem1, lu, edge_index, t_e, msg_e, now=1000)
    assert torch.equal(z1, model.embed(mem2, lu, edge_index, t_e, msg_e, now=1000))
    z3 = model.embed(mem1, lu, edge_index[:, 1:], t_e[1:], msg_e[1:], now=1000)
    centre = edge_index[1, 0]
    assert not torch.allclose(z1[centre], z3[centre])


@pytest.mark.parametrize("updater,emb", [("rnn", "proj"), ("crnn", "attn"), ("ssm", "attn")])
def test_exact_repair_is_exact_for_other_updaters(updater, emb):
    """Exact repair matches recomputing the corrected steps for the RNN, contractive RNN and SSM updaters (float64)."""
    S = synthetic_stream(seed=5)
    S.msg = S.msg.double()
    torch.manual_seed(0)
    model = TGN(S.num_nodes, S.msg_dim, TGNConfig(updater=updater, emb=emb)).double()
    model.memory.reset_state()
    model.eval()
    grid = BatchGrid(S.t, S.test0, 20, 20)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    window = test[step[test] < grid.J]
    rng = np.random.default_rng(0)
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    base.warmup(0, S.test0)
    before_step, step_events = [], []
    for k in range(grid.J):
        events = window[step[window] == k]
        before_step.append((base.memory.clone(), base.last_update.clone()))
        step_events.append(events)
        base.advance(events)
    work, reference = (RetroactiveTGNMemory.from_trained(model.memory, table) for _ in range(2))
    for trial in range(20):
        deleted = torch.from_numpy(rng.choice(window.numpy(), 2, replace=False)).long()
        repaired(work, base, deleted, "exact")
        k0 = int(step[deleted].min())
        reference.memory.copy_(before_step[k0][0])
        reference.last_update.copy_(before_step[k0][1])
        for k in range(k0, grid.J):
            reference.apply(step_events[k][~torch.isin(step_events[k], deleted)])
        assert (work.memory - reference.memory).abs().max() <= 1e-12


CONTRACTIVE = [dict(updater="crnn", crnn_amin=0.4, crnn_c=0.5), dict(updater="ssm", ssm_lmax=0.6, crnn_c=0.5),
               dict(updater="ssm", ssm_lmax=0.6, crnn_c=0.5, ssm_heads=1),
               dict(updater="ssm", ssm_lmax=0.6, crnn_c=0.5, ssm_heads=4)]
IDS = ["crnn", "ssm", "ssm-l2", "ssm-4heads"]


@pytest.mark.parametrize("kw", CONTRACTIVE, ids=IDS)
def test_rigorous_eps_bound_holds_for_contractive_memory(kw):
    """eps-repair on a contractive memory: the error of every node (in the cell's norm) stays below the propagated
    bound b_n <- rho * max(b_n, b_partner) + skipped change, and below the global bound r / (1 - rho)."""
    S = synthetic_stream(seed=7)
    S.msg = S.msg.double()                           # float64: the bound concerns the arithmetic, not float32 rounding
    model = contractive_model(S, kw, seed=1, double=True)
    rho = model.memory.gru.rho()
    table, step, window, base = deployed(S, model)
    rng = np.random.default_rng(3)
    memory = RetroactiveTGNMemory.from_trained(model.memory, table)
    skipped_any = False
    for trial in range(30):
        deleted = torch.from_numpy(rng.choice(window.numpy(), 3, replace=False)).long()
        repaired(memory, base, deleted, "exact")
        exact = memory.memory.clone()
        bound = torch.zeros(S.num_nodes, dtype=torch.float64)

        def hook(k, nodes, other, eid, skipped, skip_diff, mem_, lu_):
            """Carry the bound through one step of the repair walk."""
            bound[nodes] = rho * torch.maximum(bound[nodes], bound[other]) + skip_diff

        stats = repaired(memory, base, deleted, "eps", eps=0.3, hook=hook)
        skipped_any |= stats.skipped > 0
        error = model.memory.gru.norm(memory.memory - exact)
        assert bool((error <= bound + 1e-6).all())
        assert float(error.max()) <= stats.max_skipped_change / (1 - rho) + 1e-6
    assert skipped_any


@pytest.mark.parametrize("kw", CONTRACTIVE, ids=IDS)
def test_delta_certified_repair_keeps_every_memory_within_delta(kw):
    """Delta-certified repair keeps each memory within delta of exact repair, never recomputes more, and actually
    skips work with a loose delta."""
    S = synthetic_stream(seed=8)
    model = contractive_model(S, kw, seed=2, double=False)
    rho = model.memory.gru.rho()
    table, step, window, base = deployed(S, model)
    rng = np.random.default_rng(4)
    memory = RetroactiveTGNMemory.from_trained(model.memory, table)
    for delta in (0.02, 0.2):
        skipped = 0
        for trial in range(15):
            deleted = torch.from_numpy(rng.choice(window.numpy(), 3, replace=False)).long()
            se = repaired(memory, base, deleted, "exact")
            exact = memory.memory.clone()
            sc = repaired(memory, base, deleted, "cert", eps=0.5, delta=delta, rho=rho)
            assert float(model.memory.gru.norm(memory.memory - exact).max()) <= delta + 1e-6
            assert sc.extra["max_bound"] <= delta + 1e-6 and sc.recomputed <= se.recomputed
            skipped += sc.skipped
        if delta == 0.2:
            assert skipped > 0                       # a loose tolerance really saves work


@pytest.mark.parametrize("kw", CONTRACTIVE, ids=IDS)
def test_certified_repair_in_the_cells_own_norm(kw):
    """cert_norm='cell' measures skipped changes in the norm the cell contracts in: every memory remains within
    delta, and the work never exceeds that of measuring them in L2."""
    S = synthetic_stream(seed=9)
    model = contractive_model(S, kw, seed=3, double=False)
    rho = model.memory.gru.rho()
    table, step, window, base = deployed(S, model)
    rng = np.random.default_rng(5)
    memory = RetroactiveTGNMemory.from_trained(model.memory, table)
    for trial in range(15):
        deleted = torch.from_numpy(rng.choice(window.numpy(), 3, replace=False)).long()
        repaired(memory, base, deleted, "exact")
        exact = memory.memory.clone()
        s_l2 = repaired(memory, base, deleted, "cert", eps=0.5, delta=0.1, rho=rho)
        s_cell = repaired(memory, base, deleted, "cert", eps=0.5, delta=0.1, rho=rho, cert_norm="cell")
        assert float(model.memory.gru.norm(memory.memory - exact).max()) <= 0.1 + 1e-6
        assert s_cell.recomputed <= s_l2.recomputed


def sequential_setup(kw, seed=1, users=20, items=10):
    """A float64 contractive memory with random weights on a small, dense stream (few pairs, so requests often hit
    the same pair). Returns (stream, model, table, window, deployed memory)."""
    S = synthetic_stream(E=3000, users=users, items=items, seed=seed)
    S.msg = S.msg.double()
    model = contractive_model(S, kw, seed=seed, double=True)
    table, step, window, base = deployed(S, model)
    return S, model, table, window, base


SEQ = [(kw, "rho") for kw in CONTRACTIVE] + [(kw, b) for kw in CONTRACTIVE[:2] for b in ("tight", "vector")]
SEQ_IDS = [f"{i}-rho" for i in IDS] + [f"{i}-{b}" for i in IDS[:2] for b in ("tight", "vector")]


@pytest.mark.parametrize("kw,bound", SEQ, ids=SEQ_IDS)
def test_delta_bound_holds_across_a_sequence_of_requests(kw, bound):
    """Requests repaired one after the other with delta-bounded repair, each deleting one event of the same pair, so
    that a later request walks over journal values an earlier one kept: every memory stays within its tracked bound,
    and within delta, of the memory after exact deletion of all of them, in either order."""
    S, model, table, window, base = sequential_setup(kw)
    rho = model.memory.gru.rho()
    by_pair = {}
    for e in window.tolist():
        by_pair.setdefault((int(S.src[e]), int(S.dst[e])), []).append(e)
    repeated = [events for events in by_pair.values() if len(events) >= 2]
    rng = np.random.default_rng(0)
    bounded, exact = (RetroactiveTGNMemory.from_trained(model.memory, table) for _ in range(2))
    for delta in (0.02, 0.1, 0.3):
        for trial in range(8):
            events = repeated[int(rng.integers(len(repeated)))]
            chosen = [int(e) for e in rng.choice(events, min(len(events), int(rng.integers(2, 5))), replace=False)]
            for order in (sorted(chosen), sorted(chosen, reverse=True)):
                bounded.copy_state_from(base)
                for e in order:
                    bounded.edit(delete=torch.tensor([e]))
                    stats = bounded.repair("cert", eps=1e9, delta=delta, rho=rho, cert_norm="cell", bound=bound)
                repaired(exact, base, torch.tensor(sorted(chosen)), "exact")
                error = model.memory.gru.norm(bounded.memory - exact.memory)
                assert bool((error <= stats.extra["node_bound"] + 1e-9).all())
                assert float(error.max()) <= bounded.cert_sup + 1e-9 and bounded.cert_sup <= delta + 1e-9


@pytest.mark.parametrize("use_index", [True, False], ids=["index", "walk"])
def test_exact_repair_after_bounded_repairs_is_exact_again(use_index):
    """Once delta-bounded (and eps) repairs have kept journal values, exact repair recomputes every value that
    carries slack: the memory equals the replay of all requests, no slack remains, and the carried bound is reset."""
    S, model, table, window, base = sequential_setup(dict(updater="ssm", ssm_lmax=0.6, crnn_c=0.5))
    rho = model.memory.gru.rho()
    rng = np.random.default_rng(3)
    memory, replayed = (RetroactiveTGNMemory.from_trained(model.memory, table) for _ in range(2))
    kept_any = False
    for trial in range(6):
        requests = [torch.from_numpy(rng.choice(window.numpy(), 2, replace=False)).long() for _ in range(3)]
        memory.copy_state_from(base)
        memory.use_index = use_index
        for i, request in enumerate(requests):
            memory.edit(delete=request)
            if i == 1:                               # an eps-repair in between: if it skips, the bound is voided
                before = memory.cert_sup
                stats = memory.repair("eps", eps=0.5)
                assert memory.cert_sup == (float("inf") if stats.skipped > 0 else before)
            elif memory.cert_sup < float("inf"):
                memory.repair("cert", eps=1e9, delta=0.3, rho=rho, cert_norm="cell")
            else:
                memory.repair("exact")
        kept_any |= any(record.slack is not None for record in memory.journal.values())
        memory.repair("exact")
        repaired(replayed, base, torch.unique(torch.cat(requests)), "replay")
        assert float((memory.memory - replayed.memory).abs().max()) <= 1e-12
        assert not any(record.slack is not None for record in memory.journal.values()) and memory.cert_sup == 0.0
    assert kept_any


def test_eps_repair_voids_the_carried_bound():
    """eps-repair keeps values without tracking any bound, so a later delta-bounded repair cannot assume one:
    cert_sup becomes infinite exactly when something was skipped."""
    S, model, table, window, base = sequential_setup(dict(updater="crnn", crnn_amin=0.4, crnn_c=0.5))
    rng = np.random.default_rng(4)
    memory = RetroactiveTGNMemory.from_trained(model.memory, table)
    for trial in range(10):
        stats = repaired(memory, base, torch.from_numpy(rng.choice(window.numpy(), 3, replace=False)).long(), "eps",
                         eps=0.5)
        assert (memory.cert_sup == float("inf")) == (stats.skipped > 0)


def test_delta_bound_regression_two_requests_on_one_pair():
    """The case an audit uncovered: the walk of the second request copied a value kept by the first (whose skipped
    change was not carried along), and one memory ended 0.302 away from exact deletion of both events with delta 0.3."""
    S, model, table, window, base = sequential_setup(dict(updater="crnn", crnn_amin=0.3, crnn_c=0.6))
    rho = model.memory.gru.rho()
    bounded = RetroactiveTGNMemory.from_trained(model.memory, table).copy_state_from(base)
    for e in (2868, 2737):
        bounded.edit(delete=torch.tensor([e]))
        bounded.repair("cert", eps=1.0, delta=0.3, rho=rho, cert_norm="cell")
    exact = RetroactiveTGNMemory.from_trained(model.memory, table)
    repaired(exact, base, torch.tensor([2737, 2868]), "exact")
    error = float(model.memory.gru.norm(bounded.memory - exact.memory).max())
    assert error <= bounded.cert_sup + 1e-9 <= 0.3 + 1e-9


@pytest.mark.parametrize("bound", ["tight", "vector"])
@pytest.mark.parametrize("kw", CONTRACTIVE[:2], ids=IDS[:2])
def test_tight_bounds_are_rigorous_and_save_work(kw, bound):
    """bound='tight' and bound='vector' (per-coordinate gains, the update's own decay, the slope of tanh on the
    reachable interval): every memory's true error stays under its tracked bound, the L2 error under the reported L2
    bound, every memory stays within delta, and neither recomputes more than bound='rho'."""
    S = synthetic_stream(seed=14)
    S.msg = S.msg.double()
    model = contractive_model(S, kw, seed=5, double=True)
    rho = model.memory.gru.rho()
    table, step, window, base = deployed(S, model)
    rng = np.random.default_rng(11)
    memory = RetroactiveTGNMemory.from_trained(model.memory, table)
    for trial in range(15):
        deleted = torch.from_numpy(rng.choice(window.numpy(), 3, replace=False)).long()
        repaired(memory, base, deleted, "exact")
        exact = memory.memory.clone()
        s_rho = repaired(memory, base, deleted, "cert", eps=0.5, delta=0.1, rho=rho, cert_norm="cell")
        stats = repaired(memory, base, deleted, "cert", eps=0.5, delta=0.1, rho=rho, cert_norm="cell", bound=bound)
        error = model.memory.gru.norm(memory.memory - exact)
        assert bool((error <= stats.extra["node_bound"] + 1e-9).all())
        assert float((memory.memory - exact).norm()) <= stats.extra["bound_l2_all"] + 1e-9   # L2 bound of the noise
        assert float(error.max()) <= 0.1 + 1e-9
        assert stats.recomputed <= s_rho.recomputed
