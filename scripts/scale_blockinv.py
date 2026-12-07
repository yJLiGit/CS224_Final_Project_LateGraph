"""Block-invariant updates at scale (tgbl-coin): is plain exact repair bit-identical to replay there, and at what cost?

  python scripts/scale_blockinv.py --data tgbl-coin --threads 4 --reps 3 --n 10

The script builds the journaled state of scripts/scale_study.py (the trained TGN with the whole test period processed
step by step), but with BlockInvariantTGNMemory from lategraph/blockinv.py (blocks of --block rows) instead of
RetroactiveTGNMemory. For the single deletions that scripts/scale_retime.py timed (the first --n of each age group in
results/scale/retime_<data>.json), it then times replay and plain exact repair (only the cone, with the step index)
from the same state, --reps times in alternating order (keeping the median), and compares their memories bit for bit.
It also records the time per step of normal processing in block mode, for comparison with the ordinary memory
(results/scale/stream_<data>.json). Writes results/scale/blockinv_<data>.json.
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
import scale_study                                                            # noqa: E402
from lategraph import paths                                                   # noqa: E402
from lategraph.blockinv import BlockInvariantTGNMemory                        # noqa: E402

GROUPS = ("1", "10", "100", "1000", "10000")


def run(ctx, dele, method):
    """One repair (replay or plain exact) after deleting ``dele`` from the study's state; returns the seconds and the
    statistics."""
    work = ctx.w
    work.copy_state_from(ctx.base)
    work.edit(delete=dele)
    t0 = time.perf_counter()
    stats = work.repair("replay" if method == "replay" else "exact")
    return time.perf_counter() - t0, stats


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Block-invariant updates at scale: exact repair against replay, bit for bit.")
    p.add_argument("--data", default="tgbl-coin")
    p.add_argument("--model", default=None)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--window", type=int, default=0)
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--n", type=int, default=10, help="timed deletions per age group")
    p.add_argument("--hub", type=float, default=0.5, help="as scripts/scale_study.py: a hub is updated in this share of the steps")
    return p.parse_args()


def time_deletion(ctx, source, reps):
    """Replay and exact repair of one deletion from scale_retime.py, ``reps`` times, alternating the order."""
    dele = torch.tensor([source["event"]], dtype=torch.long)
    seconds, first = {"replay": [], "exact": []}, {}
    for r in range(reps):
        for method in (("replay", "exact") if r % 2 == 0 else ("exact", "replay")):
            s, stats = run(ctx, dele, method)
            seconds[method].append(s)
            if r == 0:
                first[method] = (ctx.w.memory.clone(), ctx.w.last_update.clone(), int(stats.recomputed))
    equal = bool(torch.equal(first["exact"][0], first["replay"][0]) and torch.equal(first["exact"][1], first["replay"][1]))
    return dict(event=int(source["event"]), age=source["age"], load1=os.getloadavg()[0],
                sec_replay=float(np.median(seconds["replay"])), sec_exact=float(np.median(seconds["exact"])),
                recomputed_replay=first["replay"][2], recomputed_exact=first["exact"][2], equal=equal,
                ordinary_sec_exact=source["sec_exact"], ordinary_sec_replay=source["sec_replay"],
                ordinary_equal=source["equal_exact"])


def main():
    """Build the study's state in block mode, time the deletions of each age group, and write the record."""
    a = parse_args()
    a.model = a.model or f"tgn_{a.data}_s0"
    BlockInvariantTGNMemory.block = a.block
    scale_study.RetroactiveTGNMemory = BlockInvariantTGNMemory              # state of the study, built in block mode
    started = time.time()
    log = lambda message: print(f"[{time.time() - started:.0f}s] {message}", flush=True)
    ctx = scale_study.Ctx(a, log)
    assert isinstance(ctx.base, BlockInvariantTGNMemory) and isinstance(ctx.w, BlockInvariantTGNMemory)
    ctx.w.count_changed = False                         # timings without instrumentation (like scale_retime.py)
    retime = json.load(open(paths.RESULTS / "scale" / f"retime_{a.data}.json"))
    out_path = paths.RESULTS / "scale" / f"blockinv_{a.data}.json"
    out = dict(config=vars(a), info={k: v for k, v in ctx.info.items() if not isinstance(v, np.ndarray)}, groups={})
    for g in GROUPS:
        rows = [time_deletion(ctx, source, a.reps) for source in retime["groups"][g]["rows"][: a.n]]
        out["groups"][g] = dict(rows=rows, n=len(rows), equal=float(np.mean([r["equal"] for r in rows])),
                                median_ms_exact=1e3 * float(np.median([r["sec_exact"] for r in rows])),
                                median_ms_replay=1e3 * float(np.median([r["sec_replay"] for r in rows])))
        group = out["groups"][g]
        log(f"age {g}: block-invariant exact repair bit-identical to replay in {sum(r['equal'] for r in rows)}/{len(rows)}; "
            f"median {group['median_ms_exact']:.1f} ms against replay {group['median_ms_replay']:.1f} ms")
        json.dump(out, open(out_path, "w"), indent=1, default=float)
    out["wall_sec"] = time.time() - started
    json.dump(out, open(out_path, "w"), indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
