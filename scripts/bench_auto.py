"""Choosing between repair and replay without knowing the cone in advance: the ski-rental rule of repair_auto (run it on
an idle machine).

  python scripts/bench_auto.py --data wikipedia reddit mooc lastfm --threads 4 --trials 200

Uses the windows and edits of bench_age.py: model seed 0, the longest test window of at most --window steps with 5%
of its events held back, and single late insertions and deletions at uniformly random steps (--batch B edits B events
at once). Each edit is timed with exact repair using the step index, with rollback plus replay, with repair_auto at
budgets 0.25 and 1 (run exact repair until it has spent `budget` times the predicted replay time, then undo it and
replay), and with the 'predict' policy (first count the cone without computing any update, and replay if it covers
more than half of the window's updates). The offline optimum min(repair, replay) requires knowing the cone;
repair_auto costs at most (1 + budget) times replay and at most (1 + 1/budget) times the optimum (twice the optimum
for budget 1). Every method returns S* (in float32 up to the last bits, because replay sums in another order), and
the benchmark checks that the memories agree to within 1e-5. Besides wall-clock times it records the work in node
updates (those recomputed by repair, those replayed, and those done by repair_auto, an aborted attempt included).
Writes results/bench_auto/bench_auto_<data>[_b<batch>][_<model>].json.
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

BUDGETS = (0.25, 1.0)
METHODS = ("indexed", "replay") + tuple(f"auto{b:g}" for b in BUDGETS) + ("predict",)


def run_method(work, method):
    """Repair the pending edit of ``work`` with a single method and return the statistics of the repair."""
    if method.startswith("auto"):
        return work.repair_auto(budget=float(method[4:]))
    if method == "predict":
        return work.repair_auto(policy="predict")
    return work.repair("replay" if method == "replay" else "exact")


def trial(work, base, insert, delete):
    """A single edit: the time needed to count its cone, and the time, work and result of each method (checked
    against exact repair)."""
    record = {}
    work.copy_state_from(base)
    work.edit(insert=insert, delete=delete)                   # count the whole cone without computing any update
    t0 = time.perf_counter()
    cone = work.structural_cone()
    record["ms_count"] = 1000 * (time.perf_counter() - t0)
    record["counted"] = int(cone["recomputed"])
    reference = None
    for method in METHODS:
        work.copy_state_from(base)
        work.edit(insert=insert, delete=delete)
        t0 = time.perf_counter()
        stats = run_method(work, method)
        record[f"ms_{method}"] = 1000 * (time.perf_counter() - t0)
        if method == "indexed":
            record["recomputed"] = int(stats.recomputed)
            reference = work.memory.clone()
        elif method == "replay":
            record["replayed"] = int(stats.recomputed)
        else:
            record[f"choice_{method}"] = stats.extra["auto"]
            record[f"pred_replay_ms_{method}"] = 1000 * stats.extra["predicted_replay_sec"]
            record[f"updates_{method}"] = int(stats.recomputed) + int(stats.extra.get("aborted_recomputed", 0))   # work performed
            if method == "predict":
                record["counted_predict"] = int(stats.extra["counted"])
        # in float32, replay runs whole steps through batched kernels and may differ from repair in the last bits (by
        # at most 1e-6 in the exactness runs); in float64 the two are bit-identical
        record[f"maxdiff_{method}"] = float((work.memory - reference).abs().max())
        record[f"same_{method}"] = record[f"maxdiff_{method}"] <= 1e-5
    return record


def bench(name, threads, trials, window, batch, model_tag):
    """Run the benchmark on one dataset and write the record."""
    torch.set_num_threads(threads)
    S = load(name)
    model = load_checkpoint(paths.CKPT / f"{model_tag.format(data=name)}.pt")
    grid = BatchGrid(S.t, S.test0, 200, window)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    rng = np.random.default_rng(0)
    in_window = test[(step[test] >= 0) & (step[test] < grid.J)]
    held = torch.zeros(S.num_events, dtype=torch.bool)
    held[in_window[torch.from_numpy(rng.random(in_window.numel()) < 0.05)]] = True
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    base.warmup(0, S.test0)
    t0 = time.perf_counter()
    for k in range(grid.J):
        base.advance(in_window[(step[in_window] == k) & ~held[in_window]])
    window_sec = time.perf_counter() - t0
    sec_per_update = base.update_sec / max(base.normal_updates, 1)
    present, absent = in_window[~held[in_window]].numpy(), in_window[held[in_window]].numpy()
    work = RetroactiveTGNMemory.from_trained(model.memory, table)
    records = []
    for i in range(trials):
        insert_it = i % 2 == 1
        events = torch.from_numpy(rng.choice(absent if insert_it else present, batch, replace=False)).long()
        insert, delete = (events, events[:0]) if insert_it else (events[:0], events)
        record = dict(kind="insert" if insert_it else "delete", age_steps=int(grid.J - step[events].min()))
        record.update(trial(work, base, insert, delete))
        records.append(record)
    out = dict(data=name, model=model_tag.format(data=name), threads=threads, batch=batch, window_steps=grid.J,
               window_pass_sec=window_sec, sec_per_update=sec_per_update, budgets=list(BUDGETS), cone_limit=0.5,
               trials=records)
    replay = np.array([r["ms_replay"] for r in records])
    optimum = np.array([min(r["ms_indexed"], r["ms_replay"]) for r in records])
    assert all(r[f"same_{m}"] for r in records for m in METHODS[1:]), "a method differs from exact repair"
    for budget in BUDGETS + ("predict",):
        key = "predict" if budget == "predict" else f"auto{budget:g}"
        auto = np.array([r[f"ms_{key}"] for r in records])
        replayed = np.mean([r[f"choice_{key}"] == "replay" for r in records])
        bounds = ("", "") if budget == "predict" else (f" (bound {1 + budget:g})", f" (bound {1 + 1 / budget:g})")
        print(f"{name} {key}: /replay median {np.median(auto / replay):.2f} max {np.max(auto / replay):.2f}{bounds[0]}; "
              f"/optimum median {np.median(auto / optimum):.2f} max {np.max(auto / optimum):.2f}{bounds[1]}; total time auto "
              f"{auto.sum() / 1000:.1f} s, repair {sum(r['ms_indexed'] for r in records) / 1000:.1f} s, replay "
              f"{replay.sum() / 1000:.1f} s, optimum {optimum.sum() / 1000:.1f} s; replay chosen {100 * replayed:.0f}%", flush=True)
    folder = paths.RESULTS / "bench_auto"
    folder.mkdir(parents=True, exist_ok=True)
    tag = ("" if batch == 1 else f"_b{batch}") + ("" if model_tag == "tgn_{data}_s0" else "_" + model_tag.format(data=name))
    with open(folder / f"bench_auto_{name}{tag}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="repair_auto (ski rental, count-then-decide) against repair and replay.")
    parser.add_argument("--data", nargs="+", default=["wikipedia", "reddit", "mooc", "lastfm"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--window", type=int, default=500)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--model", default="tgn_{data}_s0", help="checkpoint name pattern")
    arguments = parser.parse_args()
    for data in arguments.data:
        bench(data, arguments.threads, arguments.trials, arguments.window, arguments.batch, arguments.model)
