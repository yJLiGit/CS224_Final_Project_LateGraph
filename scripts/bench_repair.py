"""Timing benchmark of repair (run it on an otherwise idle machine: the experiment queues measure costs, this measures
time).

  python scripts/bench_repair.py --data wikipedia reddit mooc lastfm --threads 4

For each dataset (model seed 0) it builds a 100-step window with 5% of its events missing, and then measures:
  (a) single edits (alternating late insertions and deletions) and batches of 5 edits, each handled by exact repair
      with the step index, by the same repair walking every step, and by rollback plus full replay; the indexed result
      is checked bit for bit against the walk;
  (b) streaming with random delays over the first 60 steps: the time per step of exact repair (index or walk), full
      replay, eps-repair, and applying late events when they arrive.
Writes results/bench/bench_<data>.json.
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
from lategraph.delays import arrival_times, make_delays                       # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory                 # noqa: E402
from lategraph.model import load_checkpoint                                   # noqa: E402
from lategraph.stream import Policy, evaluate_stream, make_setup, sample_negatives, warm_start   # noqa: E402

METHODS = ("indexed", "walk", "replay")


def edit_trials(base, work, rng, present, absent, trials, n_edits):
    """Time ``trials`` edits of ``n_edits`` events each (insertions and deletions in turn) with every method. Returns
    the times per method, the visited and window steps, how many indexed results equal the walk, and the work done in
    each trial."""
    times = {m: [] for m in METHODS}
    visited, window, equal, per_trial = [], [], 0, []
    for i in range(trials):
        insert = torch.from_numpy(rng.choice(absent, n_edits if i % 2 else 0, replace=False)).long()
        delete = torch.from_numpy(rng.choice(present, 0 if i % 2 else n_edits, replace=False)).long()
        results = {}
        for method in METHODS:
            work.copy_state_from(base)
            work.use_index = method == "indexed"
            work.edit(insert=insert, delete=delete)
            t0 = time.perf_counter()
            stats = work.repair("replay" if method == "replay" else "exact")
            times[method].append(time.perf_counter() - t0)
            results[method] = (work.memory.clone(), work.last_update.clone())
            if method == "indexed":
                visited.append(stats.extra["visited_steps"])
                window.append(stats.steps)
                per_trial.append(dict(recomputed=int(stats.recomputed), changed=int(stats.changed_nodes),
                                      steps_back=int(stats.steps)))
        equal += torch.equal(results["indexed"][0], results["walk"][0]) and torch.equal(results["indexed"][1], results["walk"][1])
    for record, t_index, t_walk, t_replay in zip(per_trial, times["indexed"], times["walk"], times["replay"]):
        record.update(ms_indexed=1000 * t_index, ms_walk=1000 * t_walk, ms_replay=1000 * t_replay)
    return times, visited, window, equal, per_trial


def summarize(times, visited, window, equal, per_trial, trials):
    """Median times, speed-ups over replay (for all edits and for those that change a memory) and the bit-for-bit
    check."""
    median_ms = {m: 1000 * float(np.median(v)) for m, v in times.items()}
    ratio = lambda a, b: float(np.median(np.array(times[a]) / np.maximum(np.array(times[b]), 1e-9)))
    out = dict(trials=trials, median_ms=median_ms, speedup_vs_replay=ratio("replay", "indexed"),
               walk_speedup_vs_replay=ratio("replay", "walk"), speedup_vs_walk=ratio("walk", "indexed"), bitwise_equal=equal,
               visited_steps_median=float(np.median(visited)), window_steps_median=float(np.median(window)),
               trials_detail=per_trial)
    effective = [r for r in per_trial if r["changed"] > 0]           # edits that change some memory
    if effective:
        out["effective_n"] = len(effective)
        out["speedup_vs_replay_effective"] = float(np.median([r["ms_replay"] / max(r["ms_indexed"], 1e-6) for r in effective]))
        out["walk_speedup_vs_replay_effective"] = float(np.median([r["ms_replay"] / max(r["ms_walk"], 1e-6) for r in effective]))
    return out


def bench(name, threads, trials, stream=True):
    """Run the benchmark on one dataset and write results/bench/bench_<name>.json."""
    torch.set_num_threads(threads)
    S = load(name)
    model = load_checkpoint(paths.CKPT / f"tgn_{name}_s0.pt")
    grid = BatchGrid(S.t, S.test0, 200, 100)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    rng = np.random.default_rng(0)
    window = test[step[test] < grid.J]
    missing = torch.zeros(S.num_events, dtype=torch.bool)
    missing[window[torch.from_numpy(rng.random(window.numel()) < 0.05)]] = True
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    base.warmup(0, S.test0)
    t0 = time.perf_counter()
    for k in range(grid.J):
        base.advance(window[(step[window] == k) & ~missing[window]])
    normal_ms = 1000 * (time.perf_counter() - t0) / grid.J
    present, absent = window[~missing[window]].numpy(), window[missing[window]].numpy()
    work = RetroactiveTGNMemory.from_trained(model.memory, table)
    out = dict(data=name, threads=threads, window_steps=grid.J, normal_ms_per_step=normal_ms)
    for kind, n_edits in (("single", 1), ("batch5", 5)):
        times, visited, steps, equal, per_trial = edit_trials(base, work, rng, present, absent, trials, n_edits)
        out[kind] = summarize(times, visited, steps, equal, per_trial, trials)
        print(f"{name} {kind}: median ms {out[kind]['median_ms']} | index vs replay {out[kind]['speedup_vs_replay']:.1f}x "
              f"(walk {out[kind]['walk_speedup_vs_replay']:.1f}x) | equal {equal}/{trials} | visited {np.median(visited):.0f} of "
              f"{np.median(steps):.0f} steps", flush=True)
    folder = paths.RESULTS / "bench"
    folder.mkdir(parents=True, exist_ok=True)
    if stream:                                       # streaming over the first 60 steps, random delays (defaults)
        setup = make_setup(S, arrival_times(S, make_delays(S, "rand", seed=0)), bq=200, max_steps=60)
        negatives_random, negatives_historical = sample_negatives(S, setup, seed=1234)
        memory, store = warm_start(model, S, setup.table)
        policies = [Policy(m, model, setup, memory, store) for m in ("exact", "exact", "replay", "eps:0.05", "arrival")]
        policies[1].mem.use_index = False
        policies[1].name = "exact_walk"
        evaluate_stream(model, setup, policies, negatives_random, negatives_historical, ref="exact", log=None)
        out["stream_ms_per_step"] = {p.name: 1000 * p.sec / setup.grid.J for p in policies}
        print(f"{name} streaming ms/step: " + ", ".join(f"{k} {v:.1f}" for k, v in out["stream_ms_per_step"].items()),
              flush=True)
    with open(folder / f"bench_{name}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Timing benchmark of exact repair against replay.")
    parser.add_argument("--data", nargs="+", default=["wikipedia", "reddit", "mooc", "lastfm"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--no_stream", nargs="*", default=["tgbl-review"], help="datasets without the streaming part")
    arguments = parser.parse_args()
    for data in arguments.data:
        bench(data, arguments.threads, arguments.trials, stream=data not in arguments.no_stream)
