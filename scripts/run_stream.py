"""Streaming evaluation with late arrivals: all late-event policies for one dataset, model and delay setting.

  python scripts/run_stream.py --data wikipedia --model tgn_wikipedia_s0 --delay rand --seed 0
  python scripts/run_stream.py --data mooc --model tgn_mooc_s1 --delay active --bq 50 --methods oracle,exact,eps:0.05,arrival

Writes results/stream/<out>.json, with the summary, paired bootstrap intervals against exact repair and strata
(queries whose user has an event in transit, hub items and tail items), and <out>.npz with the reciprocal ranks of
every query.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                                  # noqa: E402
from lategraph.data import BatchGrid, load                                   # noqa: E402
from lategraph.delays import arrival_times, make_delays                      # noqa: E402
from lategraph.model import load_checkpoint                                  # noqa: E402
from lategraph.stats import paired_diff_ci                                   # noqa: E402
from lategraph.stream import (Policy, evaluate_stream, in_transit_flags, make_setup,   # noqa: E402
                              sample_negatives, warm_start)

DEFAULT = "oracle,exact,replay,eps:0.01,eps:0.05,eps:0.2,khop:1,khop:2,arrival,arrival_proc,drop,buffer:1,buffer:4"


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Streaming evaluation of the late-event policies.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--delay", default="rand")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--p", type=float, default=0.2)
    p.add_argument("--med", type=float, default=2.0)
    p.add_argument("--bq", type=int, default=200)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--methods", default=DEFAULT)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--amend", type=int, default=1, help="SEC: apply Form 4/A amendments as edits")
    p.add_argument("--max_queries", type=int, default=None, help="score at most this many queries per step (fixed sample)")
    p.add_argument("--no_index", action="store_true", help="repair by walking every step (timing comparison)")
    p.add_argument("--out", default=None)
    return p.parse_args()


def build_setup(S, args):
    """The deployment setup: arrival times (from real or simulated delays) and the steps (one per day for daily
    data)."""
    if S.arrival is not None and args.delay == "real":
        arrival = S.arrival
    else:
        arrival = arrival_times(S, make_delays(S, args.delay, seed=args.seed, p=args.p, med=args.med))
    if args.data.startswith("sec") or args.data.startswith("tgbl-"):    # daily timestamps: one step per calendar day
        first_day, end = int(S.t[S.test0]), int(S.t[-1]) + 86400
        J = (end - first_day) // 86400
        if args.max_steps:
            J = min(J, args.max_steps)
        grid = BatchGrid.from_boundaries([first_day + 86400 * j for j in range(J + 1)])
        replaces = dict(zip(S.extra["amend_new"].tolist(), S.extra["amend_old"].tolist())) \
            if args.amend and "amend_new" in S.extra else None
        setup = make_setup(S, arrival, grid=grid, replaces=replaces, dedupe_queries=True)
    else:
        setup = make_setup(S, arrival, bq=args.bq, max_steps=args.max_steps)
    if args.max_queries:                            # for large streams, a fixed random sample of each step's queries
        sample = torch.Generator().manual_seed(77)
        setup.queries = [q[torch.randperm(q.numel(), generator=sample)[:args.max_queries].sort().values]
                         if q.numel() > args.max_queries else q for q in setup.queries]
        setup.info["queries"] = int(sum(q.numel() for q in setup.queries))
    return setup


def strata(S, setup, summary, arrays):
    """MRR of each policy on the queries whose user has (or has not) an event in transit, and on hub and tail items."""
    in_transit = in_transit_flags(setup)
    query_events = torch.from_numpy(arrays["query_event"])
    item_degree = torch.bincount(S.dst[:S.test0], minlength=S.num_nodes)
    hub = item_degree[S.dst[query_events]].numpy() >= np.quantile(item_degree[S.dst_min:S.dst_max + 1].numpy(), 0.9)
    out = dict(in_transit_frac=float(in_transit.mean()), hub_frac=float(hub.mean()), methods={})
    for name in summary["methods"]:
        rr = arrays[f"rr_r__{name}"]
        out["methods"][name] = dict(in_transit=float(rr[in_transit].mean()) if in_transit.any() else None,
                                    not_in_transit=float(rr[~in_transit].mean()), hub_items=float(rr[hub].mean()),
                                    tail_items=float(rr[~hub].mean()))
    return out, in_transit, hub


def main():
    """Run every policy on the stream and write the summary and the per-query arrays."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    name = args.out or f"{args.model}_{args.delay}_bq{args.bq}_d{args.seed}"
    folder = paths.RESULTS / "stream"
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    S = load(args.data)
    model = load_checkpoint(paths.CKPT / f"{args.model}.pt")
    setup = build_setup(S, args)
    print(f"{name}: {setup.info}", flush=True)
    negatives_random, negatives_historical = sample_negatives(S, setup, seed=1234 + args.seed)
    memory, store = warm_start(model, S, setup.table)
    policies = [Policy(m, model, setup, memory, store) for m in args.methods.split(",")]
    for policy in policies:
        policy.mem.use_index = not args.no_index
    summary, arrays = evaluate_stream(model, setup, policies, negatives_random, negatives_historical, ref="exact")
    if "exact" in summary["methods"]:               # paired bootstrap of the differences in MRR against exact repair
        for policy in summary["methods"]:
            for key, prefix in (("rand", "rr_r"), ("hist", "rr_h")):
                mean, lo, hi = paired_diff_ci(arrays[f"{prefix}__{policy}"], arrays[f"{prefix}__exact"], n_boot=1000, seed=1)
                summary["methods"][policy][f"dmrr_vs_exact_{key}"] = [mean, lo, hi]
    summary["strata"], arrays["in_transit"], arrays["hub"] = strata(S, setup, summary, arrays)
    summary["config"] = vars(args)
    summary["wall_sec"] = time.time() - started
    with open(folder / f"{name}.json", "w") as f:
        json.dump(summary, f, indent=1)
    np.savez_compressed(folder / f"{name}.npz", **arrays)
    for policy, s in summary["methods"].items():
        print(f"{policy:>14}: MRR {s['mrr']:.4f} (hist {s['mrr_hist']:.4f})  cost x{s.get('cost_x_normal', float('nan')):6.2f}"
              f"  dMRR vs exact {s.get('dmrr_vs_exact_rand', [0])[0]:+.4f}  top1 {s.get('top1_agree', float('nan')):.3f}"
              f"  {s['sec']:.1f}s", flush=True)
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
