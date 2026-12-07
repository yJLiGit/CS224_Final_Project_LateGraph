"""Tests of the lazy-deletion certificate (lategraph/certify.py) and of the facts behind it, on small synthetic streams.

A noisy contractive memory cell adds Gaussian noise to each update and reads memories through a clamp to [-1, 1].
When a request arrives, lazy deletion recomputes only those endpoints of the deleted event that no update has read
since (the idle endpoints) and lets every other difference fade. The bound b_n of node n (in units of the diameter 2
of [-1, 1]) starts at 1 for the nodes the deletion touches and evolves as b_n <- rho * max(b_n, b_partner) at each
later update; W = sum_n b_n^2 yields the Gaussian-DP parameter mu = (2 sqrt(d) / sigma) sqrt(W).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph.certify import (affected_by_deletion, gdp_delta, gdp_mu_for, last_choice,  # noqa: E402 (sys.path)
                               lazy_deletion_bounds, lazy_idle_endpoints, lazy_mu)
from lategraph.model import ContractiveSSMCell                       # noqa: E402 (after the path setup)

RHO = 0.5 + 0.5 * 0.6          # contraction rate of the cell in noisy_cell: l_max + (1 - l_max) c = 0.8


def noisy_cell(noise, clamp, d=6, extra=6, seed=0):
    """A contractive SSM cell (l_max 0.5, c 0.6, tanh) on d-dimensional memories with ``extra`` further inputs,
    Gaussian noise with standard deviation ``noise``, memories read through a clamp to [-clamp, clamp] (0 for no
    clamp), and random weights with standard deviation 1."""
    torch.manual_seed(seed)
    cell = ContractiveSSMCell(2 * d + extra, d, l_max=0.5, c=0.6, kind="tanh", noise=noise, clamp=clamp)
    for p in cell.parameters():
        torch.nn.init.normal_(p, std=1.0)
    return cell


def random_stream(rng, N=40, E=900, per=12):
    """E events among N nodes (without self-loops) at increasing integer times, grouped in steps of ``per`` events
    and drawn from ``rng``. Returns (src, dst, t, steps, choice), where choice[k] = (nodes, partners, events) of step
    k."""
    src = rng.integers(0, N, E)
    dst = (src + rng.integers(1, N, E)) % N
    t = np.cumsum(rng.integers(1, 4, E)).astype(np.int64)
    steps = [np.arange(i, min(i + per, E)) for i in range(0, E, per)]
    return src, dst, t, steps, [last_choice(src, dst, t, events) for events in steps]


def time_features(dt):
    """Three cosine features of a time difference, in float64."""
    return torch.cos(dt.view(-1, 1) * torch.tensor([1.0, 0.1, 0.01], dtype=torch.float64))


def lazy_vs_exact(src, dst, t, X, steps, k0, e, gap, horizon, sigma=0.3, clamp=1.0, d=6, seed=0):
    """Two worlds run the noisy cell over the stream with coupled noise (a node's update at a given step gets the
    same draw in both): L sees every event and, once the request arrives after step k0 + gap, recomputes the idle
    endpoints of event e exactly (by copying them from E); E never sees event e of step k0. Returns {w: inf-norm
    difference of every node} at the request (w = 0) and after each of the ``horizon`` following steps."""
    cell = noisy_cell(sigma, clamp, d=d, seed=seed).double()
    cell.noise_on = False                            # noise is added further down, with the same draw in both worlds
    N = int(max(src.max(), dst.max())) + 1
    noise = torch.randn(len(steps), N, d, generator=torch.Generator().manual_seed(seed + 7), dtype=torch.float64)
    worlds = {name: (torch.zeros(N, d, dtype=torch.float64), torch.zeros(N, dtype=torch.float64)) for name in "LE"}
    request = k0 + gap + 1                           # first step after the request
    updated_since = set()                            # nodes updated after step k0 and before the request
    differences = {}
    for k in range(request + horizon):
        if k == request:                             # lazy deletion recomputes the idle endpoints
            (mem_l, lu_l), (mem_e, lu_e) = worlds["L"], worlds["E"]
            for n in affected_by_deletion(src, dst, t, steps[k0], e).tolist():
                if n not in updated_since:
                    mem_l[n], lu_l[n] = mem_e[n], lu_e[n]
            differences[0] = (mem_l - mem_e).abs().amax(1).numpy()
        for name, (mem, lu) in worlds.items():
            events = steps[k][steps[k] != e] if (name == "E" and k == k0) else steps[k]
            if not events.size:
                continue
            nodes, partners, chosen = map(torch.from_numpy, last_choice(src, dst, t, events))
            t_chosen = torch.from_numpy(t[chosen.numpy()]).double()
            inputs = torch.cat([mem[nodes], mem[partners], X[chosen], time_features(t_chosen - lu[nodes])], 1)
            with torch.no_grad():
                mem[nodes] = cell(inputs, mem[nodes]) + sigma * noise[k, nodes]
            lu[nodes] = t_chosen
        if k0 < k < request:
            updated_since |= set(src[steps[k]].tolist()) | set(dst[steps[k]].tolist())
        if k >= request:
            differences[k - request + 1] = (worlds["L"][0] - worlds["E"][0]).abs().amax(1).numpy()
    return differences


def test_noisy_cell_reads_clamped_memories_and_adds_gaussian_noise():
    """The cell reads memories only through the clamp, maps into [-1, 1]^d and adds standard Gaussian noise scaled by
    sigma (mean and standard deviation checked over 24,000 draws)."""
    cell = noisy_cell(0.3, 1.0)
    gen = torch.Generator().manual_seed(1)
    x, h = 3 * torch.randn(4000, 18, generator=gen), 3 * torch.randn(4000, 6, generator=gen)
    x_clamped = x.clone()
    x_clamped[:, :12] = x_clamped[:, :12].clamp(-1, 1)      # both memories of the input, after the clamp
    with torch.no_grad():
        cell.noise_on = False
        without_noise = cell(x, h)
        assert torch.equal(without_noise, cell(x_clamped, h.clamp(-1, 1)))
        assert float(without_noise.abs().max()) <= 1.0
        cell.noise_on = True
        z = (cell(x, h) - without_noise) / 0.3
    assert abs(float(z.mean())) < 0.02 and abs(float(z.std()) - 1.0) < 0.02


@pytest.mark.parametrize("gap", [0, 3, 8])
def test_lazy_deletion_bound_holds_for_the_noisy_clamped_cell(gap):
    """Under the coupling (the same noise draw for every update that exists in both worlds), each memory under lazy
    deletion differs from its counterpart under exact deletion by at most 2 b_n, at the request and at every step
    after it. The bound is not empty: with a gap, some differences go above 5% of it; without a gap both endpoints
    are idle and lazy deletion is exact."""
    rng = np.random.default_rng(3)
    src, dst, t, steps, choice = random_stream(rng)
    X = torch.from_numpy(rng.normal(size=(src.size, 3)))
    horizon, checked, largest_share = 25, 0, 0.0
    for trial in range(6):
        k0 = int(rng.integers(2, len(steps) - gap - horizon - 1))
        e = int(rng.choice(steps[k0]))
        affected = affected_by_deletion(src, dst, t, steps[k0], e)
        _, bounds = lazy_deletion_bounds(choice, k0, affected, 40, RHO, gap, horizon, record=True)
        for w, difference in lazy_vs_exact(src, dst, t, X, steps, k0, e, gap, horizon).items():
            allowed = 2 * bounds[w]
            assert np.all(difference <= allowed + 1e-9), (trial, w, float((difference - allowed).max()))
            checked += 1
            positive = bounds[w] > 0
            if positive.any():
                largest_share = max(largest_share, float((difference[positive] / allowed[positive]).max()))
    assert checked == 6 * (horizon + 1)
    assert (largest_share == 0.0) if gap == 0 else (largest_share > 0.05)


def test_lazy_deletion_bound_needs_the_clamp():
    """Without the clamp (and with more noise) the memories leave [-1, 1] and the bound fails, which shows that the
    test above can fail."""
    rng = np.random.default_rng(3)
    src, dst, t, steps, choice = random_stream(rng)
    X = torch.from_numpy(rng.normal(size=(src.size, 3)))
    violations = 0
    for trial in range(6):
        k0 = int(rng.integers(2, len(steps) - 30))
        e = int(rng.choice(steps[k0]))
        _, bounds = lazy_deletion_bounds(choice, k0, affected_by_deletion(src, dst, t, steps[k0], e), 40, RHO, 3, 25,
                                         record=True)
        differences = lazy_vs_exact(src, dst, t, X, steps, k0, e, 3, 25, sigma=1.5, clamp=0.0)
        violations += sum(int(np.sum(difference > 2 * bounds[w] + 1e-9)) for w, difference in differences.items())
    assert violations > 0


def test_lazy_mu_and_the_trajectory():
    """mu = (2 sqrt(d) / sigma) sqrt(W), with W reported at the request and after each later step of the horizon.
    (That the whole trajectory is a post-processing of the memories at the request is proved, not checked here.)"""
    assert math.isclose(lazy_mu(4e-6, 100, 0.2), 2 * 10 / 0.2 * 2e-3)
    rng = np.random.default_rng(0)
    N, J = 30, 60
    src = rng.integers(0, N, J * 8)
    dst = (src + rng.integers(1, N, J * 8)) % N
    t = np.arange(J * 8, dtype=np.int64)
    steps = [np.arange(i, i + 8) for i in range(0, J * 8, 8)]
    choice = [last_choice(src, dst, t, events) for events in steps]
    k0, e = 5, int(steps[5][3])
    W = lazy_deletion_bounds(choice, k0, affected_by_deletion(src, dst, t, steps[k0], e), N, 0.5, 4, 40)
    assert set(W) == set(range(41)) and all(value >= 0 for value in W.values())


@pytest.mark.parametrize("mu", [0.2, 0.5, 1.0, 2.0])
def test_gdp_delta_matches_the_privacy_loss_distribution(mu):
    """delta(eps) of mu-GDP equals E_P[(1 - e^(eps - L))_+] for the privacy loss L = mu X - mu^2 / 2 with X ~ N(mu,
    1) (checked by Monte Carlo with 2 million draws)."""
    x = np.random.default_rng(0).normal(mu, 1.0, 2_000_000)
    loss = mu * x - mu ** 2 / 2
    for eps in (0.0, 0.5, 1.0, 2.0):
        monte_carlo = float(np.mean(np.clip(1 - np.exp(eps - loss), 0, None)))
        assert abs(gdp_delta(eps, mu) - monte_carlo) < 3e-3 + 0.02 * monte_carlo


def test_gdp_mu_for_is_the_largest_mu():
    """gdp_mu_for(eps, delta) is the largest mu with delta(eps) <= delta (0.268 for eps = 1 and delta = 1e-5), and it
    increases with eps and with delta."""
    mu = gdp_mu_for(1.0, 1e-5)
    assert abs(mu - 0.268) < 5e-4
    assert gdp_delta(1.0, mu) <= 1e-5 < gdp_delta(1.0, mu * 1.001)
    assert gdp_mu_for(1.0, 1e-3) > gdp_mu_for(1.0, 1e-5) > gdp_mu_for(0.5, 1e-5)


@pytest.mark.parametrize("rho", [0.3, 0.7, 0.9])
def test_weighted_cone_step_bound(rho):
    """One step of propagating the bounds, with u_n = 1 when node n is updated and R_n the number of updates that
    read node n as their partner: W' - W <= sum_n b_n^2 (rho^2 (u_n + R_n) - u_n), with equality when no update joins
    two nodes of positive bound, and W' >= sum_n (1 - u_n (1 - rho^2)) b_n^2."""
    src, dst, t, steps, choice = random_stream(np.random.default_rng(3))
    rng = np.random.default_rng(1)
    N = 40
    for trial in range(10):
        b = np.zeros(N)
        b[rng.choice(N, 3, replace=False)] = rng.random(3)
        nodes, partners, _ = choice[int(rng.integers(0, len(steps)))]
        updated = np.zeros(N)
        updated[nodes] = 1
        readers = np.zeros(N)
        np.add.at(readers, partners, 1)
        after = b.copy()
        after[nodes] = rho * np.maximum(b[nodes], b[partners])
        change = np.square(after).sum() - np.square(b).sum()
        upper = float(np.sum(np.square(b) * (rho ** 2 * (updated + readers) - updated)))
        assert change <= upper + 1e-12
        if not np.any((b[nodes] > 0) & (b[partners] > 0)):
            assert abs(change - upper) < 1e-12
        assert np.square(after).sum() >= float(np.sum((1 - updated * (1 - rho ** 2)) * np.square(b))) - 1e-12


def test_waiting_needs_updates():
    """A node with bound 1 keeps b >= rho^j after j further updates, so reaching W <= W* takes at least j = ln(1/W*)
    / (2 ln(1/rho)) of them: once W has dropped to W*, every affected node updated before the request has had that
    many updates since its first one."""
    src, dst, t, steps, choice = random_stream(np.random.default_rng(3), N=30, E=1200)
    rho, w_star, gap, horizon = 0.5, 1e-4, 3, 30
    needed = int(np.ceil(np.log(1 / w_star) / (2 * np.log(1 / rho))))
    updated_in = [set(nodes.tolist()) for nodes, _, _ in choice]
    rng = np.random.default_rng(0)
    checked = 0
    for trial in range(20):
        k0 = int(rng.integers(1, len(steps) - 40))
        e = int(rng.choice(steps[k0]))
        affected = affected_by_deletion(src, dst, t, steps[k0], e)
        W = lazy_deletion_bounds(choice, k0, affected, 30, rho, gap, horizon)
        for w, value in W.items():
            if value > w_star:
                continue
            for x in affected.tolist():
                if any(x in updated_in[k] for k in range(k0 + 1, k0 + gap + 1)):     # busy at the request
                    updates = sum(x in updated_in[k] for k in range(k0 + 1, k0 + gap + w + 1))
                    assert updates - 1 >= needed
                    checked += 1
    assert checked > 0


def test_fading_memory_bound_for_the_contractive_cell():
    """Two trajectories that start from arbitrary memories in [-1, 1]^d and pass through the same events (noiseless
    cell, no clamp) remain within 2 rho^c_n of each other, where c_n <- 1 + min(c_n, c_partner) at each update."""
    src, dst, t, steps, choice = random_stream(np.random.default_rng(3))
    cell = noisy_cell(0.0, 0.0).double()
    cell.noise_on = False
    X = torch.from_numpy(np.random.default_rng(2).normal(size=(len(src), 3)))
    gen = torch.Generator().manual_seed(5)
    m1 = torch.rand(40, 6, generator=gen, dtype=torch.float64) * 2 - 1
    m2 = torch.rand(40, 6, generator=gen, dtype=torch.float64) * 2 - 1
    lu = torch.zeros(40, dtype=torch.float64)
    depth = np.zeros(40)
    for nodes, partners, events in choice:
        n, o = torch.from_numpy(nodes), torch.from_numpy(partners)
        dt = time_features(torch.from_numpy(t[events]).double() - lu[n])
        x = X[torch.from_numpy(events)]
        with torch.no_grad():
            new1 = cell(torch.cat([m1[n], m1[o], x, dt], 1), m1[n])
            new2 = cell(torch.cat([m2[n], m2[o], x, dt], 1), m2[n])
        m1[n], m2[n] = new1, new2
        lu[n] = torch.from_numpy(t[events]).double()
        depth[nodes] = 1 + np.minimum(depth[nodes], depth[partners])
        assert np.all((m1 - m2).abs().amax(1).numpy() <= 2 * RHO ** depth + 1e-9)


def test_lazy_rule_recomputes_every_idle_endpoint():
    """Lazy deletion recomputes, endpoint by endpoint, each endpoint that had no update after its first deleted
    event."""
    #   event (src,dst): 0:(0,5) 1:(1,6) 2:(0,7) 3:(2,6); their steps: 0, 0, 1, 2
    src, dst, step = torch.tensor([0, 1, 0, 2]), torch.tensor([5, 6, 7, 6]), torch.tensor([0, 0, 1, 2])
    window = torch.arange(4)
    idle = set(lazy_idle_endpoints(src, dst, step, torch.tensor([0, 1]), window, 8).tolist())
    assert idle == {1, 5}                            # nodes 0 and 6 are updated again later: busy
    assert set(lazy_idle_endpoints(src, dst, step, torch.tensor([3]), window, 8).tolist()) == {2, 6}
    # node 0 loses events of steps 0 and 1; its step-1 update read the step-0 change, so it is busy
    assert 0 not in set(lazy_idle_endpoints(src, dst, step, torch.tensor([0, 2]), window, 8).tolist())


@pytest.mark.parametrize("rho,K", [(0.3, 3), (0.5, 8), (0.9, 20), (0.9, 60)])
def test_certificate_against_the_exact_law_of_a_linear_chain(rho, K):
    """For s_{k+1} = rho s_k + xi_k, two streams whose first inputs differ by Delta have means that differ by rho^K
    Delta after K steps, with variance sigma^2 (1 - rho^2K) / (1 - rho^2), so the exact mu is known: attributing the
    shift to the last noise draw alone only gives an upper bound, and spreading it over the whole chain attains it."""
    delta, sigma = 1.7, 0.3
    exact = rho ** K * delta / (sigma * math.sqrt((1 - rho ** (2 * K)) / (1 - rho ** 2)))
    last_only = rho ** K * delta / sigma
    spread = rho ** K * delta * math.sqrt((1 - rho ** 2) / (1 - rho ** (2 * K))) / sigma
    assert last_only >= exact - 1e-12 and abs(spread - exact) < 1e-12
