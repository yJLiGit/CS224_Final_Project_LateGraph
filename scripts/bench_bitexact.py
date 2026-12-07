"""Bit-exact repair in float32: how often plain exact repair and batch-exact repair match replay bit for bit, and their
cost.

  python scripts/bench_bitexact.py --data wikipedia mooc reddit --trials 100 --window 100

Exact repair recomputes only the cone, in calls with few rows. BLAS rounds such calls differently from the full-step
calls of normal processing and of replay, so in float32 the repaired memory may differ from replay in the last bits
(by at most about 1e-6). batch_exact recomputes each visited step completely with replay's shapes and counts a
last-bit difference as a change. Writes results/bench_bitexact/bench_bitexact_<data>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                                   # noqa: E402
from lategraph.data import BatchGrid, load                                    # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory                 # noqa: E402
from lategraph.model import load_checkpoint                                   # noqa: E402


def run(name, trials, window, threads):
    """Random single deletions on one dataset, each repaired in three ways; writes the record."""
    torch.set_num_threads(threads)
    S = load(name)
    model = load_checkpoint(paths.CKPT / f"tgn_{name}_s0.pt")
    grid = BatchGrid(S.t, S.test0, 200, window)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    in_window = test[(step[test] >= 0) & (step[test] < grid.J)]
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    base.warmup(0, S.test0)
    for k in range(grid.J):
        base.advance(in_window[step[in_window] == k])
    rng = np.random.default_rng(0)
    work, replayed = (RetroactiveTGNMemory.from_trained(model.memory, table) for _ in range(2))
    rows = []
    for _ in range(trials):
        e = in_window[int(rng.integers(0, in_window.numel()))].view(1)
        replayed.copy_state_from(base)
        replayed.edit(delete=e)
        t0 = time.perf_counter()
        replayed.repair("replay")
        row = dict(t_replay=time.perf_counter() - t0)
        for method in ("exact", "batch_exact"):
            work.copy_state_from(base)
            work.edit(delete=e)
            t0 = time.perf_counter()
            stats = work.repair("exact", batch_exact=(method == "batch_exact"))
            row[f"t_{method}"] = time.perf_counter() - t0
            row[f"equal_{method}"] = bool(torch.equal(work.memory, replayed.memory) and torch.equal(work.last_update, replayed.last_update))
            row[f"maxdiff_{method}"] = float((work.memory - replayed.memory).abs().max())
            row[f"recomputed_{method}"] = int(stats.recomputed)
        rows.append(row)
    effective = [r for r in rows if r["recomputed_exact"] > 0]
    total = lambda key: sum(r[key] for r in rows)
    result = dict(data=name, trials=trials, window_steps=grid.J, effective=len(effective),
                  equal_exact=float(np.mean([r["equal_exact"] for r in rows])),
                  equal_batch=float(np.mean([r["equal_batch_exact"] for r in rows])),
                  equal_exact_effective=float(np.mean([r["equal_exact"] for r in effective])) if effective else None,
                  max_diff_exact=float(max(r["maxdiff_exact"] for r in rows)),
                  max_diff_batch=float(max(r["maxdiff_batch_exact"] for r in rows)),
                  time_batch_over_exact=float(total("t_batch_exact") / total("t_exact")),
                  time_batch_over_replay=float(total("t_batch_exact") / total("t_replay")),
                  time_exact_over_replay=float(total("t_exact") / total("t_replay")), rows=rows)
    print(f"{name}: plain exact bit-equal to replay in {100 * result['equal_exact']:.0f}% of deletions "
          f"({100 * (result['equal_exact_effective'] or 0):.0f}% of those that change a memory; max diff "
          f"{result['max_diff_exact']:.1e}); batch-exact in {100 * result['equal_batch']:.0f}% (max diff "
          f"{result['max_diff_batch']:.1e}); time batch/exact {result['time_batch_over_exact']:.2f}, batch/replay "
          f"{result['time_batch_over_replay']:.2f}, exact/replay {result['time_exact_over_replay']:.2f}", flush=True)
    folder = paths.RESULTS / "bench_bitexact"
    folder.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(folder / f"bench_bitexact_{name}.json", "w"), indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="How often plain and batch-exact repair equal replay bit for bit.")
    parser.add_argument("--data", nargs="+", default=["wikipedia", "mooc", "reddit"])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args()
    for data in arguments.data:
        run(data, arguments.trials, arguments.window, arguments.threads)
