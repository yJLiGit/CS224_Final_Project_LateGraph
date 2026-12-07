"""Block-invariant updates on real streams: does ordinary exact repair give bit for bit the memory of a model that never
saw the deleted events, and what does the block mode cost?

  python scripts/run_blockinv.py --data wikipedia --seed 0 [--block 64] [--threads 2]

At the request step of the deletion experiments (the middle of the test period, steps of 200 events) the script makes
random deletions of four kinds: a single event, 2-10 events, all window events of one returning user, and those of 50
users together. For the ordinary memory (RetroactiveTGNMemory) and for the block-invariant one (lategraph/blockinv.py)
it runs plain exact repair (only the cone, with the step index), batch-exact repair (ordinary memory only) and replay,
and compares each bit for bit with a fresh run on the corrected stream (the memory of a model that never saw the
events). It also records the work (recomputed updates) and the wall-clock time of each, the time per step of normal
processing in both modes, and how far apart the memories and link scores of the two modes are (both compute the same
function; only the rounding differs).

Writes results/blockinv/blockinv_<data>_s<seed>[_b<block>].json (or to --outdir), including the PyTorch version and
the BLAS library: bit identity depends on the kernel library, so the same experiment can be repeated with another one
(results/blockinv_mkl: Intel MKL on x86-64).
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                                   # noqa: E402
from lategraph.blockinv import BlockInvariantTGNMemory                        # noqa: E402
from lategraph.data import BatchGrid, load                                    # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory                 # noqa: E402
from lategraph.model import load_checkpoint                                   # noqa: E402
from lategraph.neighbors import TimeOrderedNeighborStore                      # noqa: E402
from lategraph.stream import score_pairs                                      # noqa: E402

KINDS = (("event", 100), ("events", 50), ("user", 50), ("users50", 10))     # deletion kind and number of trials
MODES = {"normal": RetroactiveTGNMemory, "block": BlockInvariantTGNMemory}


def same(a, b):
    """True if two memories and their last-update times are identical bit for bit."""
    return bool(torch.equal(a.memory, b.memory) and torch.equal(a.last_update, b.last_update))


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Bit identity and cost of exact repair with block-invariant updates.")
    p.add_argument("--data", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--bq", type=int, default=200)
    p.add_argument("--jdel", type=float, default=0.5)
    p.add_argument("--scale", type=float, default=1.0, help="multiply the number of trials of each kind")
    p.add_argument("--outdir", default=None, help="write the JSON here instead of results/blockinv")
    return p.parse_args()


def deletion(kind, rng, window, users, src, test0, pre_end):
    """Events of a single random deletion of ``kind``, sorted."""
    if kind == "event":
        deleted = window[rng.integers(window.numel())].view(1)
    elif kind == "events":
        deleted = window[torch.from_numpy(rng.choice(window.numel(), int(rng.integers(2, 11)), replace=False))]
    else:
        chosen = rng.choice(users, 1 if kind == "user" else 50, replace=False)
        deleted = torch.from_numpy(np.flatnonzero(np.isin(src[test0:pre_end], chosen)) + test0)
    return torch.sort(deleted).values


def main():
    """Make random deletions of each kind, repair them with plain, bit-exact and block-invariant repair and with
    replay, compare each result with a model that never saw the events, and write the JSON record."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    S = load(args.data)
    model = load_checkpoint(paths.CKPT / f"tgn_{args.data}_s{args.seed}.pt")
    grid = BatchGrid(S.t, S.test0, args.bq)
    J = grid.J
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    jdel = int(args.jdel * J)
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    step_events = [test[step[test] == j] for j in range(jdel)]
    window = torch.cat(step_events)
    src = S.src.numpy()
    pre_end = int(window.max()) + 1
    history_count = np.bincount(src[:S.test0], minlength=S.num_nodes)
    window_count = np.bincount(src[S.test0:pre_end], minlength=S.num_nodes)
    users = np.flatnonzero((history_count >= 3) & (window_count >= 1))      # users who come back

    def make(cls):
        """A memory of class ``cls`` holding the trained weights (with --block rows per block when block-invariant)."""
        memory = cls.from_trained(model.memory, table)
        if cls is BlockInvariantTGNMemory:
            memory.block = args.block
        return memory

    warm, base, step_ms = {}, {}, {}
    for name, cls in MODES.items():
        warm[name] = make(cls)
        warm[name].warmup(0, S.test0)
        base[name] = make(cls).copy_state_from(warm[name])
        t0 = time.perf_counter()
        for events in step_events:
            base[name].advance(events)
        step_ms[name] = 1e3 * (time.perf_counter() - t0) / jdel
    # same function: memories and link scores of the two modes at the request step
    store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, model.cfg.n_neighbors)
    store.rebuild_from(torch.arange(S.num_events) < pre_end)
    queries = window[torch.randint(0, window.numel(), (2000,), generator=torch.Generator().manual_seed(args.seed))]
    now = int(grid.T[jdel])
    scores = {name: score_pairs(model, base[name], store, table, S.src[queries], S.dst[queries], now) for name in MODES}
    agree = dict(memory_max_abs=float((base["normal"].memory - base["block"].memory).abs().max()),
                 score_max_abs=float((scores["normal"] - scores["block"]).abs().max()),
                 last_update_equal=bool(torch.equal(base["normal"].last_update, base["block"].last_update)))
    print(f"[{time.time() - started:.0f}s] {args.data}: request step {jdel}/{J}, {len(users)} users; ms/step normal "
          f"{step_ms['normal']:.2f}, block {step_ms['block']:.2f}; {agree}", flush=True)

    rng = np.random.default_rng(100 + args.seed)
    trials = []
    for kind, n in KINDS:
        for _ in range(max(1, int(round(n * args.scale)))):
            deleted = deletion(kind, rng, window, users, src, S.test0, pre_end)
            row = dict(kind=kind, n_deleted=int(deleted.numel()), age_steps=int(jdel - int(step[deleted].min())))
            for name, cls in MODES.items():
                never = make(cls).copy_state_from(warm[name])           # never saw the events: the corrected stream
                for events in step_events:
                    never.advance(events[~torch.isin(events, deleted)])
                variants = (("exact", {}), ("replay", {})) + ((("bexact", {"batch_exact": True}),) if name == "normal" else ())
                for variant, options in variants:
                    memory = make(cls).copy_state_from(base[name])
                    memory.edit(delete=deleted)
                    t0 = time.perf_counter()
                    stats = memory.repair("replay" if variant == "replay" else "exact", **options)
                    ms = 1e3 * (time.perf_counter() - t0)
                    row[f"{name}|{variant}"] = dict(bit_identical=same(memory, never),
                                                    max_abs=float((memory.memory - never.memory).abs().max()),
                                                    recomputed=int(stats.recomputed), window_updates=int(stats.window_updates),
                                                    ms=ms)
            trials.append(row)
        sub = [r for r in trials if r["kind"] == kind]
        identical = lambda key: sum(r[key]["bit_identical"] for r in sub)
        median_ms = lambda key: np.median([r[key]["ms"] for r in sub])
        print(f"[{time.time() - started:.0f}s] {kind:8s} n={len(sub)}: bit-identical to never seen -- normal exact "
              f"{identical('normal|exact')}, normal bexact {identical('normal|bexact')}, block exact {identical('block|exact')}, "
              f"block replay {identical('block|replay')}; median ms normal exact {median_ms('normal|exact'):.1f}, block exact "
              f"{median_ms('block|exact'):.1f}, normal bexact {median_ms('normal|bexact'):.1f}, replay "
              f"{median_ms('normal|replay'):.1f}", flush=True)
    blas = "mkl" if "BLAS_INFO=mkl" in torch.__config__.show() else "default"        # MKL, else the default
    env = dict(torch=torch.__version__, blas=blas, machine=platform.machine(), threads=args.threads)
    out = dict(config=vars(args), env=env, request_step=jdel, steps=J, users=int(len(users)), step_ms=step_ms, agree=agree,
               trials=trials, wall_sec=time.time() - started)
    folder = Path(args.outdir) if args.outdir else paths.RESULTS / "blockinv"
    folder.mkdir(parents=True, exist_ok=True)
    tag = f"blockinv_{args.data}_s{args.seed}" + (f"_b{args.block}" if args.block != 64 else "")
    json.dump(out, open(folder / f"{tag}.json", "w"), indent=1)
    print(f"wrote {folder / (tag + '.json')} ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
