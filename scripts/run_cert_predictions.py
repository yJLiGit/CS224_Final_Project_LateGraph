"""How a certified repair changes the predictions, beyond the memories.

  python scripts/run_cert_predictions.py --data wikipedia --model tgn_wikipedia_s0_ssm0.9c0.8 --trials 100

Applies to memories that contract with a proven constant rho (ContractiveRNNCell, ContractiveSSMCell). The script
takes the windows and random deletions of run_contraction.py (1-5 events from the first 60 test steps) and repairs
them both exactly and with delta-certified repair (delta 0.005, 0.02 and 0.05, with the same deletions for each
delta). After each repair, the queries of the following step (at most 500; the true destination plus 100 random
negative items) are scored with both memories and the same neighbour store. Reported are the largest memory error (in
the norm the cell contracts in), the largest change of a link score, how often the top-1 prediction or the rank of
the true destination changes, and the change in MRR. Writes
results/cert_predictions/cert_pred_<model>[_<bound>].json.
"""
import argparse
import json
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

DELTAS = (0.005, 0.02, 0.05)


def cost_ratio(recomputed, recomputed_exact):
    """Total work as a fraction of exact repair's over the same requests (requests where exact repair has nothing to
    do add nothing to either total, whereas an average of per-request ratios would count each as a 100% saving)."""
    return float(np.sum(recomputed) / max(np.sum(recomputed_exact), 1))


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="The effect of delta-certified repair on the predictions.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--queries", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--cert_norm", default="cell", choices=["l2", "cell"], help="norm of a skipped change (memory.repair)")
    p.add_argument("--bound", default="rho", choices=["rho", "tight", "vector"], help="error bound of delta-bounded repair")
    return p.parse_args()


class Queries:
    """Queries of the step after the window, each paired with its true destination and 100 random items, scored with
    the window's neighbour store."""

    def __init__(self, model, S, table, test, step, W, n_queries, rng):
        self.model, self.table = model, table
        following = test[step[test] == W]
        self.q = following[torch.from_numpy(rng.choice(following.numel(), min(n_queries, following.numel()), replace=False))]
        n_items = S.dst_max - S.dst_min + 1
        negatives = (S.dst[self.q].view(-1, 1) - S.dst_min
                     + torch.randint(1, n_items, (self.q.numel(), 100), generator=torch.Generator().manual_seed(1234))) \
            % n_items + S.dst_min
        self.sources = torch.cat([S.src[self.q], S.src[self.q].repeat_interleave(100)])
        self.destinations = torch.cat([S.dst[self.q], negatives.reshape(-1)])
        self.items = torch.cat([S.dst[self.q].view(-1, 1), negatives], 1)      # [Q, 101] item ids, true one in column 0
        self.store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, model.cfg.n_neighbors)
        self.store.rebuild_from(torch.arange(S.num_events) < int(following.min()))
        self.now = None

    def scores(self, memory):
        """Every link score, each query's reciprocal rank, its top-1 item (as an item id) and the rank of the true
        item."""
        n = self.q.numel()
        scores = score_pairs(self.model, memory, self.store, self.table, self.sources, self.destinations, self.now)
        positive, negative = scores[:n], scores[n:].view(n, -1)
        rank = (negative > positive.view(-1, 1)).sum(1) + 0.5 * (negative == positive.view(-1, 1)).sum(1)
        top = self.items.gather(1, torch.cat([positive.view(-1, 1), negative], 1).argmax(1, keepdim=True)).view(-1)
        return scores, 1.0 / (1 + rank), top, rank


def main():
    """Repair random deletions exactly and with each delta, compare the predictions, and write the record."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    rng = np.random.default_rng(args.seed)
    S = load(args.data)
    model = load_checkpoint(paths.CKPT / f"{args.model}.pt")
    cell = model.memory.gru
    assert hasattr(cell, "rho"), "a memory that contracts by construction is needed"
    rho = cell.rho()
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
    window = test[step[test] < W].numpy()
    queries = Queries(model, S, table, test, step, W, args.queries, rng)
    queries.now = int(grid.T[W])
    work = RetroactiveTGNMemory.from_trained(model.memory, table)
    rows = {delta: [] for delta in DELTAS}
    for _ in range(args.trials):                                      # identical deletions for each delta (paired)
        deleted = torch.from_numpy(rng.choice(window, size=int(rng.integers(1, 6)), replace=False)).long()
        work.copy_state_from(base)
        work.edit(delete=deleted)
        exact_stats = work.repair("exact")
        exact = work.memory.clone()
        s_exact, rr_exact, top_exact, rank_exact = queries.scores(work)
        for delta in DELTAS:
            work.copy_state_from(base)
            work.edit(delete=deleted)
            stats = work.repair("cert", eps=0.2, delta=delta, rho=rho, cert_norm=args.cert_norm, bound=args.bound)
            s_cert, rr_cert, top_cert, rank_cert = queries.scores(work)
            rows[delta].append(dict(mem_err=float(cell.norm(work.memory - exact).max()),
                                    max_dscore=float((s_cert - s_exact).abs().max()),
                                    top1_changed=float((top_cert != top_exact).float().mean()),
                                    dmrr=float(rr_cert.mean() - rr_exact.mean()),
                                    rank_changed=float((rank_cert != rank_exact).float().mean()), rec=stats.recomputed,
                                    rec_exact=exact_stats.recomputed))
    results = {}
    for delta in DELTAS:
        rs = rows[delta]
        results[str(delta)] = c = dict(
            trials=len(rs), max_mem_err=float(max(r["mem_err"] for r in rs)), max_dscore=float(max(r["max_dscore"] for r in rs)),
            median_max_dscore=float(np.median([r["max_dscore"] for r in rs])),
            top1_changed_mean=float(np.mean([r["top1_changed"] for r in rs])),
            top1_changed_max=float(max(r["top1_changed"] for r in rs)), max_abs_dmrr=float(max(abs(r["dmrr"]) for r in rs)),
            rank_changed_mean=float(np.mean([r["rank_changed"] for r in rs])),
            rank_changed_max=float(max(r["rank_changed"] for r in rs)),
            cost_vs_exact=cost_ratio([r["rec"] for r in rs], [r["rec_exact"] for r in rs]),
            empty_cone_trials=int(sum(r["rec_exact"] == 0 for r in rs)), recomputed=[r["rec"] for r in rs],
            recomputed_exact=[r["rec_exact"] for r in rs])
        print(f"[{time.time() - started:.0f}s] delta {delta}: memory error <= {c['max_mem_err']:.4f}; largest score change "
              f"{c['max_dscore']:.4f} (median {c['median_max_dscore']:.4f}); top-1 item differs for "
              f"{100 * c['top1_changed_mean']:.2f}% of queries (max {100 * c['top1_changed_max']:.1f}%); rank of the true item "
              f"differs for {100 * c['rank_changed_mean']:.2f}%; |dMRR| <= {c['max_abs_dmrr']:.5f}; cost {c['cost_vs_exact']:.2f}x",
              flush=True)
    folder = paths.RESULTS / "cert_predictions"
    folder.mkdir(parents=True, exist_ok=True)
    json.dump(dict(config=vars(args), rho=rho, queries=int(queries.q.numel()), results=results, wall_sec=time.time() - started),
              open(folder / f"cert_pred_{args.model}{'' if args.bound == 'rho' else '_' + args.bound}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
