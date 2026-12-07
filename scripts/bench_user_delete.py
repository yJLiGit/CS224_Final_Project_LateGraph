"""What it costs to delete one user from the memory (run it on an otherwise idle machine).

  python scripts/bench_user_delete.py --data wikipedia --N 100 --threads 1

The request comes at step jdel = int(0.5 J) of the 200-event test grid, with all events of the steps < jdel observed
(the memory is journaled from the start of the test period). The script takes N random returning users (at least 3
events before the test period and at least 1 in the window [S.test0, pre_end), as in run_lira_users.py) and up to N
new users (no earlier event, at least 2 in the window; only when at least --min_new of them exist). For each user it
deletes all of the user's window events and times the repair of the memory, as the median of --repeats repeats
(interleaved), with --threads torch threads (default 1):
    exact    plain exact repair (step index, mode 'exact': only the dependency cone)
    bexact   bit-exact repair (mode 'exact', batch_exact=True: each visited step in full, bit-identical to replay)
    replay   roll back to the first deleted step and replay (mode 'replay')
Only the repair of the memory is timed (copying the deployed state and edit() are not). For each user it records
recomputed and window_updates of each mode, the number of deleted events, the distinct items, and the age in steps of
the first deleted event (jdel minus its step), and it checks that exact and bexact agree with replay (largest absolute
difference; bexact has to be bit-identical). Writes results/bench_user/bench_user_<data>_s<seed>[_<tag>].json, and
exits with status 1 if bexact is not bit-identical.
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

MODES = ("exact", "bexact", "replay")


def summarize(rows):
    """Medians and totals of each mode's time and work, the speed-ups over replay, and the bit-identity checks."""
    median = lambda k: float(np.median([r[k] for r in rows]))
    out = dict(users=len(rows), events_median=median("events"), events_max=int(max(r["events"] for r in rows)),
               age_steps_median=median("age_steps"))
    for m in MODES:
        out[f"ms_{m}_median"] = median(f"ms_{m}")
        out[f"ms_{m}_total"] = float(sum(r[f"ms_{m}"] for r in rows))
        out[f"recomputed_{m}_median"] = median(f"recomputed_{m}")
    out["window_updates_median"] = median("window_updates_replay")
    for m in ("exact", "bexact"):
        out[f"speedup_{m}_median"] = float(np.median([r["ms_replay"] / max(r[f"ms_{m}"], 1e-9) for r in rows]))
        out[f"speedup_{m}_total"] = out["ms_replay_total"] / max(out[f"ms_{m}_total"], 1e-9)
        out[f"share_{m}_median"] = float(np.median([r[f"recomputed_{m}"] / max(r["window_updates_replay"], 1) for r in rows]))
        out[f"bitequal_{m}"] = float(np.mean([r[f"bitequal_{m}"] for r in rows]))
        out[f"maxdiff_{m}"] = float(max(r[f"maxdiff_{m}"] for r in rows))
    return out


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="The cost of deleting one user's events from the memory.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", default=None, help="default tgn_<data>_s<seed>")
    p.add_argument("--seed", type=int, default=0, help="model seed and seed of the user sample")
    p.add_argument("--N", type=int, default=100, help="users per group")
    p.add_argument("--min_new", type=int, default=30, help="benchmark new users only if at least this many exist")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--bq", type=int, default=200)
    p.add_argument("--jdel", type=float, default=0.5)
    p.add_argument("--tag", default="", help="suffix of the output file name (e.g. smoke)")
    return p.parse_args()


def time_user(work, base, deleted, repeats):
    """Median time of each mode on a single deletion (repeats interleaved), together with the work and the results of
    the last repeat."""
    times, results, record = {m: [] for m in MODES}, {}, {}
    for repeat in range(repeats):
        for m in MODES:
            work.copy_state_from(base)
            work.edit(delete=deleted)
            t0 = time.perf_counter()
            stats = work.repair("replay") if m == "replay" else work.repair("exact", batch_exact=(m == "bexact"))
            times[m].append(time.perf_counter() - t0)
            if repeat == repeats - 1:
                results[m] = (work.memory.clone(), work.last_update.clone())
                record[f"recomputed_{m}"], record[f"window_updates_{m}"] = int(stats.recomputed), int(stats.window_updates)
                if "visited_steps" in stats.extra:
                    record[f"visited_{m}"] = int(stats.extra["visited_steps"])
    for m in MODES:
        record[f"ms_{m}"] = 1000 * float(np.median(times[m]))
        record[f"ms_{m}_all"] = [1000 * x for x in times[m]]
    for m in ("exact", "bexact"):
        record[f"maxdiff_{m}"] = float((results[m][0] - results["replay"][0]).abs().max())
        record[f"bitequal_{m}"] = bool(torch.equal(results[m][0], results["replay"][0])
                                       and torch.equal(results[m][1], results["replay"][1]))
    return record


def main():
    """Benchmark deleting each sampled user and write the record."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    model_name = args.model or f"tgn_{args.data}_s{args.seed}"
    S = load(args.data)
    model = load_checkpoint(paths.CKPT / f"{model_name}.pt")
    grid = BatchGrid(S.t, S.test0, args.bq)
    J, E = grid.J, S.num_events
    step = torch.full((E,), -1, dtype=torch.long)
    test = torch.arange(S.test0, E)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    jdel = int(args.jdel * J)
    test_steps = step[test]
    assert bool((test_steps[1:] >= test_steps[:-1]).all())          # events are in time order, so every step is a range
    first = (S.test0 + torch.searchsorted(test_steps, torch.arange(J + 1))).tolist()
    pre_end = first[jdel]
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    t0 = time.perf_counter()
    base.warmup(0, S.test0)
    history_sec = time.perf_counter() - t0
    t0 = time.perf_counter()
    for j in range(jdel):                                             # all events observed and journaled
        base.advance(torch.arange(first[j], first[j + 1]))
    window_sec = time.perf_counter() - t0
    src, dst = S.src.numpy(), S.dst.numpy()
    history_count = np.bincount(src[:S.test0], minlength=S.num_nodes)
    window_src = src[S.test0:pre_end]
    window_count = np.bincount(window_src, minlength=S.num_nodes)
    returning = np.flatnonzero((history_count >= 3) & (window_count >= 1))
    new = np.flatnonzero((history_count == 0) & (window_count >= 2))
    rng = np.random.default_rng(args.seed)
    groups = [("returning", rng.choice(returning, min(args.N, len(returning)), replace=False))]
    if len(new) >= args.min_new:
        groups.append(("new", rng.choice(new, min(args.N, len(new)), replace=False)))
    print(f"[{time.time() - started:.0f}s] {args.data}: request at step {jdel}/{J} ({pre_end - S.test0} window events, "
          f"{base.normal_updates} updates, one pass {window_sec:.2f}s); {len(returning)} returning and {len(new)} new users; "
          + ", ".join(f"{len(u)} {g}" for g, u in groups) + f" benchmarked, threads {args.threads}", flush=True)
    work = RetroactiveTGNMemory.from_trained(model.memory, table)
    work.count_changed = False                    # replay: skip the memory snapshot that counts changed nodes
    rows = []
    for group, users in groups:
        for i, user in enumerate(users.tolist()):
            deleted = torch.from_numpy(S.test0 + np.flatnonzero(window_src == user)).long()
            first_step = int(step[deleted].min())
            row = dict(user=int(user), group=group, events=int(deleted.numel()), items=int(np.unique(dst[deleted.numpy()]).size),
                       first_step=first_step, age_steps=jdel - first_step)
            row.update(time_user(work, base, deleted, args.repeats))
            rows.append(row)
            if i % 20 == 19 or i == len(users) - 1:
                print(f"[{time.time() - started:.0f}s] {group} {i + 1}/{len(users)}", flush=True)
    summary = {group: summarize([r for r in rows if r["group"] == group]) for group, _ in groups}
    for group, s in summary.items():
        print(f"{args.data} {group}: {s['users']} users, median {s['events_median']:.0f} events, age {s['age_steps_median']:.0f} "
              f"steps | median ms exact {s['ms_exact_median']:.1f}, bexact {s['ms_bexact_median']:.1f}, replay "
              f"{s['ms_replay_median']:.1f} | median speed-up over replay: exact {s['speedup_exact_median']:.2f}x, bexact "
              f"{s['speedup_bexact_median']:.2f}x | recomputed share exact {s['share_exact_median']:.3f}, bexact "
              f"{s['share_bexact_median']:.3f} | bit-equal to replay: exact {100 * s['bitequal_exact']:.0f}% (max diff "
              f"{s['maxdiff_exact']:.1e}), bexact {100 * s['bitequal_bexact']:.0f}% (max diff {s['maxdiff_bexact']:.1e})", flush=True)
    ok = all(r["bitequal_bexact"] for r in rows)
    out = dict(config=vars(args), model=model_name, J=J, jdel=jdel, pre_end=pre_end, window_events=pre_end - S.test0,
               window_updates=int(base.normal_updates), history_pass_sec=history_sec, window_pass_sec=window_sec,
               candidates=dict(returning=int(len(returning)), new=int(len(new))), bexact_bitequal_all=bool(ok),
               summary=summary, rows=rows, wall_sec=time.time() - started)
    folder = paths.RESULTS / "bench_user"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"bench_user_{args.data}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    with open(folder / f"{name}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"done in {time.time() - started:.0f}s -> {folder / name}.json" + ("" if ok else "  CHECK FAILED: bexact differs "
                                                                                       "from replay"), flush=True)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
