"""What would a formal guarantee cost? Output perturbation: Gaussian noise added to the memories, with its scale set by
the delta bound.

  python scripts/run_noise_utility.py --data wikipedia --model tgn_wikipedia_s0_ssm0.9c0.8 --trials 50

After delta-bounded repair every memory lies within delta of exact deletion (measured in the cell's norm), yet the
leftover difference is deterministic, so an attacker could still spot it. If the memories are published once with N(0,
sigma^2) noise added to each coordinate, the Gaussian mechanism converts the bound into (epsilon,
delta')-indistinguishability from an exact deletion that received the same noise, and every later prediction is mere
post-processing. The noise scale is sigma = Delta sqrt(2 ln(1.25/delta')) / epsilon, with Delta the L2 distance between
the two memory matrices. The script measures Delta twice: over all memories, and over the 22 memories that one score
depends on (both endpoints plus 10 neighbours of each), which covers an attacker who sees a single score. It also
measures the MRR of the next step's queries (100 random negatives) once noise of a given sigma is on the memories.
Setting the noise from a measured distance is only an empirical calibration; a rigorous L2 bound, and with it a
guarantee, comes from the proven bounds of delta-bounded repair.

The mechanism fixes a budget Delta_max (and so sigma) beforehand and runs delta-bounded repair; whenever the proven
L2 distance is over the budget, exact repair runs instead; then the memories are published once with N(0, sigma^2)
noise. For every budget the script reports how often the fallback is needed, what the mechanism costs (recomputed
updates, and wall-clock time compared with exact repair using the step index and with replay) and how accurate it
stays (MRR with noise, measured on the memories from before the request). Writes
results/noise_utility/noise_<model>[_<bound>][_d<delta>].json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                       # noqa: E402
from lategraph.data import BatchGrid, load                        # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory     # noqa: E402
from lategraph.model import load_checkpoint                       # noqa: E402
from lategraph.neighbors import TimeOrderedNeighborStore          # noqa: E402
from lategraph.stream import score_pairs                          # noqa: E402

BUDGETS = (0.005, 0.01, 0.02, 0.05)                  # Delta_max: fixes the noise scale in advance


def gaussian_delta(eps, c):
    """The smallest delta' for which noise N(0, sigma^2) with sigma = c * (L2 sensitivity) gives (eps, delta')-DP, by
    the exact condition of Balle and Wang (2018, Thm. 8):

        delta' = Phi(1/(2c) - eps c) - e^eps Phi(-1/(2c) - eps c)."""
    Phi = lambda z: 0.5 * math.erfc(-z / math.sqrt(2))
    return Phi(1 / (2 * c) - eps * c) - math.exp(eps) * Phi(-1 / (2 * c) - eps * c)


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="The accuracy cost of noise calibrated to delta-bounded repair.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--delta", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--draws", type=int, default=20, help="noise draws per sigma for the MRR (mean and standard error)")
    p.add_argument("--bound", default="rho", choices=["rho", "tight", "vector"], help="delta-bounded repair: rho, "
                   "per-update tight bounds, or coordinate-wise bounds")
    return p.parse_args()


def main():
    """Measure the distances, the noise they require and what that noise costs in accuracy, then write the record."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    rng = np.random.default_rng(args.seed)
    S = load(args.data)
    model = load_checkpoint(paths.CKPT / f"{args.model}.pt")
    rho = model.memory.gru.rho()
    grid = BatchGrid(S.t, S.test0, 200)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    W = min(args.steps, grid.J - 1)
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    base.warmup(0, S.test0)
    for k in range(W):
        base.advance(test[step[test] == k])
    window, following = test[step[test] < W].numpy(), test[step[test] == W]
    n_items, n_q = S.dst_max - S.dst_min + 1, following.numel()
    negatives = (S.dst[following].view(-1, 1) - S.dst_min
                 + torch.randint(1, n_items, (n_q, 100), generator=torch.Generator().manual_seed(1234))) % n_items + S.dst_min
    sources = torch.cat([S.src[following], S.src[following].repeat_interleave(100)])
    destinations = torch.cat([S.dst[following], negatives.reshape(-1)])
    store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, model.cfg.n_neighbors)
    store.rebuild_from(torch.arange(S.num_events) < int(following.min()))
    now = int(grid.T[W])

    def mrr(memory):
        """MRR of the next step's queries, computed from ``memory``."""
        scores = score_pairs(model, memory, store, table, sources, destinations, now)
        positive, others = scores[:n_q], scores[n_q:].view(n_q, -1)
        return float((1.0 / (1 + (others > positive.view(-1, 1)).sum(1) + 0.5 * (others == positive.view(-1, 1)).sum(1))).mean())

    certified, exact = (RetroactiveTGNMemory.from_trained(model.memory, table) for _ in range(2))
    distances_all, distances_22, changed, bounds_l2, recomputed, recomputed_exact = [], [], [], [], [], []
    sec_exact, sec_cert, sec_replay = [], [], []        # wall-clock time of each repair (exact: step index; cert: walk)
    for _ in range(args.trials):
        deleted = torch.from_numpy(rng.choice(window, size=int(rng.integers(1, 6)), replace=False)).long()
        exact.copy_state_from(base)
        exact.edit(delete=deleted)
        t0 = time.perf_counter()
        exact.repair("replay")
        sec_replay.append(time.perf_counter() - t0)
        exact.copy_state_from(base)
        exact.edit(delete=deleted)
        t0 = time.perf_counter()
        exact_stats = exact.repair("exact")
        sec_exact.append(time.perf_counter() - t0)
        certified.copy_state_from(base)
        certified.edit(delete=deleted)
        t0 = time.perf_counter()
        stats = certified.repair("cert", eps=0.2, delta=args.delta, rho=rho, cert_norm="cell", bound=args.bound)
        sec_cert.append(time.perf_counter() - t0)
        bounds_l2.append(stats.extra["bound_l2_all"])
        recomputed.append(stats.recomputed)
        recomputed_exact.append(exact_stats.recomputed)
        difference = (certified.memory - exact.memory).double()
        per_node = difference.norm(dim=1)
        changed.append(int((per_node > 0).sum()))
        distances_all.append(float(difference.norm()))
        distances_22.append(float(per_node.sort(descending=True).values[:22].pow(2).sum().sqrt()))     # 22 largest ones
    c = math.sqrt(2 * math.log(1.25 / 1e-5))
    # the theorem of the classic calibration requires epsilon < 1; at epsilon = 1, the exact condition for the Gaussian
    # mechanism (Balle and Wang 2018, Thm. 8) yields the delta' that sigma = c * Delta really achieves
    delta_exact = gaussian_delta(1.0, c)
    assert delta_exact <= 1e-5
    recomputed, recomputed_exact = np.array(recomputed), np.array(recomputed_exact)
    exact_total = max(int(recomputed_exact.sum()), 1)       # cost: work as a share of exact repair's, same requests
    sigma_all = float(np.max(distances_all)) * c            # epsilon = 1, delta' = 1e-5
    sigma_22 = float(np.max(distances_22)) * c
    sigma_rigorous = float(np.max(bounds_l2)) * c           # from proven per-node bounds: guaranteed, not measured
    noiseless = mrr(base)
    noise = torch.Generator().manual_seed(7)
    curve = []
    sigma_budget = [b * c for b in BUDGETS]
    for sigma in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, sigma_22, sigma_all, sigma_rigorous, *sigma_budget):
        values = []
        for _ in range(args.draws):
            noisy = RetroactiveTGNMemory.from_trained(model.memory, table).copy_state_from(base)
            noisy.memory.add_(sigma * torch.randn(noisy.memory.shape, generator=noise, dtype=noisy.memory.dtype))
            values.append(mrr(noisy))
        curve.append(dict(sigma=float(sigma), mrr=float(np.mean(values)), mrr_std=float(np.std(values)),
                          mrr_se=float(np.std(values, ddof=1) / np.sqrt(len(values)))))
        print(f"[{time.time() - started:.0f}s] sigma {sigma:.3g}: MRR {np.mean(values):.4f} (noiseless {noiseless:.4f})", flush=True)
    mechanism = []
    se, sc = np.array(sec_exact), np.array(sec_cert)
    for budget, sigma in zip(BUDGETS, sigma_budget):
        fallback = np.array(bounds_l2) > budget             # proven distance over budget: use exact repair
        cost = float((recomputed.sum() + recomputed_exact[fallback].sum()) / exact_total)   # fallback runs both
        point = [x for x in curve if abs(x["sigma"] - sigma) < 1e-12][0]
        mechanism.append(dict(budget=budget, sigma=sigma, fallback=float(fallback.mean()), cost_vs_exact=cost,
                              sec_vs_exact=float((sc.sum() + se[fallback].sum()) / se.sum()),
                              sec_vs_replay=float((sc.sum() + se[fallback].sum()) / np.sum(sec_replay)), mrr=point["mrr"],
                              mrr_loss=float(1 - point["mrr"] / noiseless), mrr_loss_se=float(point["mrr_se"] / noiseless)))
        print(f"budget {budget}: sigma {sigma:.3f}, falls back to exact repair in {100 * fallback.mean():.0f}% of requests, cost "
              f"{cost:.2f}x exact, MRR {point['mrr']:.4f} ({100 * (1 - point['mrr'] / noiseless):.1f}% loss)", flush=True)
    out = dict(config=vars(args), rho=rho, queries=int(n_q), mechanism=mechanism, bounds_l2=[float(x) for x in bounds_l2],
               recomputed=recomputed.tolist(), recomputed_exact=recomputed_exact.tolist(),
               empty_cone_trials=int((recomputed_exact == 0).sum()), sec_exact=sec_exact, sec_cert=sec_cert, sec_replay=sec_replay,
               delta_prime_exact_eps1=delta_exact, changed_nodes_median=float(np.median(changed)),
               changed_nodes_max=int(np.max(changed)), delta_l2_all_max=float(np.max(distances_all)),
               delta_l2_22_max=float(np.max(distances_22)), sigma_for_eps1_all=sigma_all, sigma_for_eps1_one_score=sigma_22,
               bound_l2_all_max=float(np.max(bounds_l2)), sigma_for_eps1_rigorous=sigma_rigorous,
               cost_vs_exact=float(recomputed.sum() / exact_total), mrr_noiseless=noiseless, curve=curve,
               wall_sec=time.time() - started)
    print(json.dumps({k: v for k, v in out.items() if k != "curve"}, indent=1))
    folder = paths.RESULTS / "noise_utility"
    folder.mkdir(parents=True, exist_ok=True)
    tag = ("" if args.bound == "rho" else "_" + args.bound) + ("" if args.delta == 0.005 else f"_d{args.delta:g}")
    json.dump(out, open(folder / f"noise_{args.model}{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
