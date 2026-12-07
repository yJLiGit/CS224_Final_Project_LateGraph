"""Time exact deletion again at scale (tgbl-coin) with the instrumentation switched off, with repeated timings and with
batches of requests.

  python scripts/scale_retime.py --data tgbl-coin --threads 4 --reps 3

scale_study.py timed replay together with a snapshot and a diff of the whole memory, used to count the nodes a repair
changes. That instrumentation costs 14-36 ms per request on a graph of this size, more than replaying a single step.
This script times the same requests again (the timed single deletions of repair_<data>.json and the user-level
requests of users_<data>.json) with it switched off (count_changed = False). Each method runs --reps times from the
same journaled state and the median is kept (--old_reps for the oldest groups, whose requests take seconds): replay,
exact repair, bit-exact repair, and count-then-decide with bit-exact repair. The memories from bit-exact repair and
from count-then-decide are compared bit for bit with those of replay. Next come batches: K deletions at uniformly
random window steps (K = 1, 4, 16, 64) repaired together (the union of their cones) against a single replay. Last
comes the size of the alternative to a journal, periodic checkpoints of the memory. Every measurement is stored with
the load average and the other experiment processes. Writes results/scale/retime_<data>.json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lategraph import paths                                                   # noqa: E402
from scale_study import Ctx, dump, machine_now, other_jobs                    # noqa: E402

METHODS = ("replay", "exact", "batch_exact", "auto")


def run_method(ctx, dele, method):
    """A single repair after deleting ``dele`` from the study's state; returns wall-clock seconds, CPU seconds and
    the statistics."""
    work = ctx.w
    work.copy_state_from(ctx.base)
    work.edit(delete=dele)
    cpu0, t0 = time.process_time(), time.perf_counter()
    if method == "replay":
        stats = work.repair("replay")
    elif method == "auto":
        stats = work.repair_auto(policy="predict", batch_exact=True)
    else:
        stats = work.repair("exact", batch_exact=(method == "batch_exact"))
    return time.perf_counter() - t0, time.process_time() - cpu0, stats


def time_request(ctx, dele, reps):
    """Run every method ``reps`` times in alternation (round r uses the method order rotated by r) and keep the
    median; the memories of the first round are compared with those of replay."""
    out = dict(load1=os.getloadavg()[0], other_jobs=other_jobs(), events=int(dele.numel()))
    wall, cpu, memories = {m: [] for m in METHODS}, {m: [] for m in METHODS}, {}
    for r in range(reps):
        shift = r % len(METHODS)
        for method in METHODS[shift:] + METHODS[:shift]:
            seconds, cpu_seconds, stats = run_method(ctx, dele, method)
            wall[method].append(seconds)
            cpu[method].append(cpu_seconds)
            if r == 0:
                memories[method] = (ctx.w.memory.clone(), ctx.w.last_update.clone())
                out[f"recomputed_{method}"] = int(stats.recomputed)
                if method == "replay":
                    out.update(window_steps=int(stats.steps), window_updates=int(stats.window_updates))
                if method == "auto":
                    out["auto_choice"] = stats.extra["auto"]
    replay_memory, replay_last = memories["replay"]
    for method in METHODS:
        out[f"sec_{method}"], out[f"cpu_{method}"] = float(np.median(wall[method])), float(np.median(cpu[method]))
        out[f"secs_{method}"] = wall[method]
        if method != "replay":
            memory, last = memories[method]
            out[f"equal_{method}"] = bool(torch.equal(memory, replay_memory) and torch.equal(last, replay_last))
    del memories
    out["load1_end"] = os.getloadavg()[0]
    return out


def summarize(rows):
    """For each method: mean, median, maximum and total time; relative to replay: time ratios and bit-for-bit
    agreement."""
    out = dict(n=len(rows))
    replay = np.array([r["sec_replay"] for r in rows])
    for method in METHODS:
        wall = np.array([r[f"sec_{method}"] for r in rows])
        out[method] = dict(mean=float(wall.mean()), median=float(np.median(wall)), max=float(wall.max()), total=float(wall.sum()))
        if method != "replay":
            out[method].update(over_replay_median=float(np.median(wall / replay)), over_replay_total=float(wall.sum() / replay.sum()),
                               equal_replay=float(np.mean([r[f"equal_{method}"] for r in rows])))
    spread = [max(r[f"secs_{m}"]) / max(min(r[f"secs_{m}"]), 1e-9) for r in rows for m in METHODS]
    out.update(rep_spread_median=float(np.median(spread)), load1_mean=float(np.mean([r["load1"] for r in rows])),
               auto_replay_chosen=float(np.mean([r["auto_choice"] == "replay" for r in rows])))
    return out


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Re-time the scale study's requests without instrumentation; batches.")
    p.add_argument("--data", default="tgbl-coin")
    p.add_argument("--model", default=None)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--user_reps", type=int, default=3)
    p.add_argument("--old_reps", type=int, default=3, help="repetitions for the age groups 10,000 and random, whose "
                   "requests take seconds")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 64])
    p.add_argument("--per_batch", type=int, default=3, help="random batches per K")
    return p.parse_args()


def main():
    """Time again the single deletions, the user requests and random batches, writing the record after each group."""
    a = parse_args()
    a.model = a.model or f"tgn_{a.data}_s0"
    a.hub = 0.5
    folder = paths.RESULTS / "scale"
    a.window = json.load(open(folder / f"repair_{a.data}.json"))["config"]["window"]   # grid used by the timed study
    out_path = folder / f"retime_{a.data}.json"
    log = lambda message: print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
    ctx = Ctx(a, log)
    ctx.w.count_changed = False
    S, base = ctx.S, ctx.base
    out = dict(experiment="retime", config=vars(a), data=a.data, machine_start=machine_now(), window_steps=ctx.J,
               memory_GB=float(base.memory.numel() * base.memory.element_size() / 2 ** 30),
               journal_GB=float(base.journal_bytes() / 2 ** 30), groups={}, users={}, batches={})
    # instead of a journal: checkpoint the memory (and the last-update times) every C steps, then replay from
    # the last checkpoint before the deleted event (on average C/2 extra steps)
    checkpoint_GB = (base.memory.numel() * base.memory.element_size() + base.last_update.numel() * 8) / 2 ** 30
    out["checkpoints"] = {str(C): dict(n=int(ctx.J // C), GB=float(ctx.J // C * checkpoint_GB)) for C in (100, 1000, 5000)}
    out["checkpoint_GB"] = float(checkpoint_GB)

    for g, group in json.load(open(folder / f"repair_{a.data}.json"))["groups"].items():
        rows = []
        for r in group["rows"]:
            if "sec_replay" not in r:
                continue
            x = time_request(ctx, torch.tensor([r["event"]]), a.old_reps if g in ("10000", "uniform") else a.reps)
            x.update(event=r["event"], age=r["age"], share=r["share"], sec_replay_instrumented=r["sec_replay"],
                     sec_exact_before=r["sec_exact"])
            rows.append(x)
        out["groups"][g] = dict(rows=rows, summary=summarize(rows))
        s = out["groups"][g]["summary"]
        log(f"age {g}: replay {s['replay']['mean']:.4f} s (was {np.mean([r['sec_replay_instrumented'] for r in rows]):.4f}), "
            f"exact {s['exact']['mean']:.4f} s, bit-exact {s['batch_exact']['mean']:.4f} s, auto {s['auto']['mean']:.4f} s; "
            f"bit-exact = replay {100 * s['batch_exact']['equal_replay']:.0f}%, auto = replay "
            f"{100 * s['auto']['equal_replay']:.0f}%")
        dump(out_path, out)

    win = ctx.win
    for kind, group in json.load(open(folder / f"users_{a.data}.json"))["kinds"].items():
        rows = []
        for r in group["rows"]:
            u = r["user"]
            dele = win[(S.src[win] == u) if kind == "src" else ((S.src[win] == u) | (S.dst[win] == u))]
            assert dele.numel() == r["events"], (kind, u, dele.numel(), r["events"])
            x = time_request(ctx, dele, a.user_reps)
            x.update(user=u, age=r["age"], share=r["share"], sec_replay_instrumented=r["sec_replay"])
            rows.append(x)
        out["users"][kind] = dict(rows=rows, summary=summarize(rows))
        s = out["users"][kind]["summary"]
        log(f"users {kind}: replay {s['replay']['mean']:.2f} s, exact {s['exact']['mean']:.2f} s, bit-exact "
            f"{s['batch_exact']['mean']:.2f} s, auto {s['auto']['mean']:.2f} s")
        dump(out_path, out)

    rng = np.random.default_rng(11)
    for K in a.batches:
        rows = []
        for _ in range(a.per_batch):
            dele = torch.from_numpy(np.sort(rng.choice(win.numpy(), K, replace=False)))
            x = time_request(ctx, dele, a.user_reps)
            x["ages"] = [int(ctx.J - int(ctx.step[e])) for e in dele]
            rows.append(x)
        out["batches"][str(K)] = dict(rows=rows, summary=summarize(rows))
        s = out["batches"][str(K)]["summary"]
        log(f"batch of {K}: replay {s['replay']['mean']:.2f} s, exact {s['exact']['mean']:.2f} s, bit-exact "
            f"{s['batch_exact']['mean']:.2f} s, auto {s['auto']['mean']:.2f} s")
        dump(out_path, out)
    out["machine_end"] = machine_now()
    dump(out_path, out)
    log("done")


if __name__ == "__main__":
    main()
