"""How large is the cone of a single edit, and why? (Nothing is timed: the cone is counted without computing any
update.)

  python scripts/cone_percolation.py --data wikipedia reddit mooc lastfm tgbl-review --edits 2000 --window 500

For each dataset (model seed 0, the longest test window of at most --window steps of 200 events) the script deletes
single random window events at uniformly random steps. For each deletion it counts the cone with structural_cone()
(the updates that exact repair recomputes; tests/test_index.py checks that the two agree) and records the age of the
edit, the size of the window after it, and how active its two endpoints are in the window (updates per step). The
cone is the set of updates reachable from the edit along time-respecting paths, so it behaves like an epidemic on the
interaction stream: an infected node infects every partner it meets later. A node updated in a large share of the
steps (a hub) infects many nodes per step, and once a hub is inside the cone, the cone covers most later updates. For
each edit the script also records when the cone first reaches a hub (a node updated in at least --hub of the window's
steps), and the rate at which nodes meet partners they have not yet met in the window (the only way an infection can
spread). Writes results/cone/cone_<data>.json.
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


def first_hub_step(mem, k0, hub):
    """First step at which the structural cone of the pending edit contains a hub node (-1 if none), found by
    sweeping forward over the journal."""
    changed = np.zeros(mem.num_nodes, dtype=bool)
    empty = np.empty(0, dtype=np.int64)
    for k in range(k0, mem.step):
        old = mem.journal[k]
        if k in mem.pending:                                   # updates of the step, after the edit
            events = mem.batch_events.get(k, torch.empty(0, dtype=torch.long))
            nodes, other, eid = (x.numpy() for x in mem.choose(events)) if events.numel() else (empty, empty, empty)
        else:
            nodes, other, eid = old.nodes.numpy(), old.other.numpy(), old.eid.numpy()
        old_nodes = old.nodes.numpy()
        if old_nodes.size:
            row = np.minimum(np.searchsorted(old_nodes, nodes), old_nodes.size - 1)
            same = (old_nodes[row] == nodes) & (old.eid.numpy()[row] == eid) & (old.other.numpy()[row] == other)
        else:
            same = np.zeros(nodes.size, dtype=bool)
        changed[nodes] |= ~same | changed[nodes] | changed[other]
        changed[old_nodes[~np.isin(old_nodes, nodes)]] = True    # nodes that the edit removes from this step
        if hub[changed].any():
            return k
    return -1


def upd_share(base, hub, J):
    """Share of the journal's updates (steps 0..J-1) that update hub nodes."""
    total = hubs = 0
    for k in range(J):
        nodes = base.journal[k].nodes.numpy()
        total += nodes.size
        hubs += int(hub[nodes].sum())
    return hubs / max(total, 1)


def run(name, edits, window, hub_share, threads):
    """Random single deletions on one dataset; writes the record."""
    torch.set_num_threads(threads)
    started = time.time()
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
    activity = np.zeros(S.num_nodes, dtype=np.int64)             # number of window steps in which each node is updated
    for k in range(grid.J):
        activity[base.journal[k].nodes.numpy()] += 1
    share = activity / grid.J
    hub = share >= hub_share
    updates = np.array([base.journal[k].nodes.numel() for k in range(grid.J)])
    # how quickly can an infection spread? only through partners a node meets for the first time in the window
    u_all, v_all = S.src[in_window].numpy().astype(np.int64), S.dst[in_window].numpy().astype(np.int64)
    new_pairs = np.unique(u_all * S.num_nodes + v_all).size
    active = np.unique(np.r_[u_all, v_all]).size
    stats = dict(active_nodes=int(active), window_events=int(in_window.numel()),
                 repeat_pair_share=float(1 - new_pairs / max(in_window.numel(), 1)),
                 new_partners_per_node_step=float(2 * new_pairs / max(active * grid.J, 1)))
    print(f"[{time.time() - started:.0f}s] {name}: {grid.J} steps, {updates.sum():,} updates, {hub.sum()} hubs (updated in >= "
          f"{100 * hub_share:g}% of the steps), the hubs make {100 * upd_share(base, hub, grid.J):.1f}% of the updates", flush=True)
    rng = np.random.default_rng(0)
    work = RetroactiveTGNMemory.from_trained(model.memory, table)
    rows = []
    for i, k in enumerate(rng.integers(0, grid.J, edits).tolist()):
        candidates = in_window[step[in_window] == k]
        if candidates.numel() == 0:
            continue
        e = candidates[int(rng.integers(0, candidates.numel()))].view(1)
        work.copy_state_from(base)
        work.edit(delete=e)
        cone = work.structural_cone()
        first_hub = first_hub_step(work, k, hub) if cone["recomputed"] else -1
        u, v = int(S.src[e]), int(S.dst[e])
        rows.append(dict(age=int(grid.J - k), cone=cone["recomputed"], window=cone["window"], visited=cone["visited"],
                         share_u=float(share[u]), share_v=float(share[v]), hub_u=bool(hub[u]), hub_v=bool(hub[v]),
                         hub_after=(int(first_hub - k) if first_hub >= 0 else -1)))
        if (i + 1) % 500 == 0:
            print(f"[{time.time() - started:.0f}s] {i + 1} edits", flush=True)
    cone_share = np.array([r["cone"] / max(r["window"], 1) for r in rows])
    age = np.array([r["age"] for r in rows])
    for lo, hi in ((0, 10), (10, 50), (50, 200), (200, 10 ** 6)):
        chosen = (cone_share > 0) & (age > lo) & (age <= hi)
        if chosen.any():
            print(f"{name} age {lo}-{hi}: {chosen.sum()} effective edits, median cone {np.median(cone_share[chosen]):.3f} of the "
                  f"later updates, {100 * np.mean(cone_share[chosen] > 0.5):.0f}% cover more than half", flush=True)
    out = dict(data=name, window_steps=grid.J, edits=len(rows), hub_share=hub_share, hubs=int(hub.sum()), **stats,
               hub_update_share=upd_share(base, hub, grid.J), num_nodes=S.num_nodes, rows=rows, wall_sec=time.time() - started)
    folder = paths.RESULTS / "cone"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"cone_{name}.json", "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The size of the cone of single edits, and when it reaches a hub.")
    parser.add_argument("--data", nargs="+", default=["wikipedia", "reddit", "mooc", "lastfm"])
    parser.add_argument("--edits", type=int, default=2000)
    parser.add_argument("--window", type=int, default=500)
    parser.add_argument("--hub", type=float, default=0.5, help="a hub is updated in at least this share of the window's steps")
    parser.add_argument("--threads", type=int, default=2)
    arguments = parser.parse_args()
    for data in arguments.data:
        run(data, arguments.edits, arguments.window, arguments.hub, arguments.threads)
