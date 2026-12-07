"""How the cost of exact repair grows with the age of the edit (to be run on an otherwise idle machine).

  python scripts/bench_age.py --data wikipedia reddit mooc lastfm --threads 4 --trials 200

For each dataset (model seed 0) the script takes the longest available test window (at most --window steps of 200
events) and holds back 5% of its events, then applies single edits (alternating late insertions and deletions) at
uniformly random steps of the window. For each edit it records the age (number of steps between the edit and the end
of the window), the time of exact repair with the step index, of the same repair walking every step and of rollback
plus replay, the steps visited and the updates recomputed. It also times one pass of the memory over the whole
history, that is, recomputing the memory from scratch with fixed weights, the baseline for deleting old events.
Writes results/bench_age/bench_age_<data>.json.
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


def bench(name, threads, trials, window):
    """Time single edits of all ages on one dataset and write the record."""
    torch.set_num_threads(threads)
    S = load(name)
    model = load_checkpoint(paths.CKPT / f"tgn_{name}_s0.pt")
    grid = BatchGrid(S.t, S.test0, 200, window)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    rng = np.random.default_rng(0)
    in_window = test[(step[test] >= 0) & (step[test] < grid.J)]
    held = torch.zeros(S.num_events, dtype=torch.bool)               # held back, later inserted late by the edits
    held[in_window[torch.from_numpy(rng.random(in_window.numel()) < 0.05)]] = True
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    t0 = time.perf_counter()
    base.warmup(0, S.test0)
    history_sec = time.perf_counter() - t0
    t0 = time.perf_counter()
    for k in range(grid.J):
        base.advance(in_window[(step[in_window] == k) & ~held[in_window]])
    window_sec = time.perf_counter() - t0
    present, absent = in_window[~held[in_window]].numpy(), in_window[held[in_window]].numpy()
    work = RetroactiveTGNMemory.from_trained(model.memory, table)
    records = []
    for i in range(trials):
        insert_it = i % 2 == 1                                       # late insertions and deletions take turns
        event = torch.tensor([int(rng.choice(absent if insert_it else present))])
        insert, delete = (event, event[:0]) if insert_it else (event[:0], event)
        record = dict(kind="insert" if insert_it else "delete", age_steps=int(grid.J - step[event]))
        for method in ("indexed", "walk", "replay"):
            work.copy_state_from(base)
            work.use_index = method == "indexed"
            work.edit(insert=insert, delete=delete)
            t0 = time.perf_counter()
            stats = work.repair("replay" if method == "replay" else "exact")
            record[f"ms_{method}"] = 1000 * (time.perf_counter() - t0)
            if method == "indexed":
                record.update(visited_steps=int(stats.extra["visited_steps"]), recomputed=int(stats.recomputed),
                              window_steps=int(stats.steps))
            if method == "replay":
                record["replayed"] = int(stats.recomputed)
        records.append(record)
    out = dict(data=name, threads=threads, window_steps=grid.J, history_events=int(S.test0), history_pass_sec=history_sec,
               window_pass_sec=window_sec, trials=records)
    ages = np.array([r["age_steps"] for r in records])
    speedup = np.array([r["ms_replay"] / max(r["ms_indexed"], 1e-6) for r in records])
    for lo, hi in ((0, 10), (10, 50), (50, 200), (200, 10 ** 6)):
        chosen = (ages > lo) & (ages <= hi)
        if chosen.any():
            cone = np.median([records[j]["recomputed"] / max(records[j]["replayed"], 1) for j in np.flatnonzero(chosen)])
            print(f"{name} age {lo}-{hi} steps: {chosen.sum()} edits, median speed-up {np.median(speedup[chosen]):.1f}x, "
                  f"median cone {cone:.3f} of replay", flush=True)
    print(f"{name}: one pass over the history ({S.test0:,} events) takes {history_sec:.2f} s", flush=True)
    folder = paths.RESULTS / "bench_age"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"bench_age_{name}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The cost of exact repair by the age of the edit.")
    parser.add_argument("--data", nargs="+", default=["wikipedia", "reddit", "mooc", "lastfm"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--window", type=int, default=500)
    arguments = parser.parse_args()
    for data in arguments.data:
        bench(data, arguments.threads, arguments.trials, arguments.window)
