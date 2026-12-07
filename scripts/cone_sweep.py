"""How the cone depends on the size of a step and on the message aggregator (purely structural: no model is needed).

  python scripts/cone_sweep.py --data wikipedia reddit mooc lastfm --edits 1000
  python scripts/cone_sweep.py --data wikipedia --requests 300          # user-level and batched requests instead

The cone of a deletion depends only on the event stream, the step grid and the aggregator: an update belongs to it if
its own memory, or a partner memory that it reads, has changed. The script simulates it on the test windows of the
JODIE datasets (at most the first 100,000 test events) for steps of 50, 200 and 1,000 events and for two aggregators:
  last   PyG's LastAggregator (TGN's default): every node is updated once per step and reads the partner of its most
         recent event; deleting an event that is not the latest of either endpoint in its step changes nothing
  mean   MeanAggregator: every node's update reads all partners of its events in the step
For random single deletions it reports the share that changes some memory, the median cone of those that do (as a
share of the later updates), and the expected cone over all deletions (the expected cost of exact repair relative to
replay), by age counted in events. Writes results/cone/cone_sweep_<data>.json (cone_requests_<data>.json with
--requests).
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
from lategraph.certify import last_choice                                     # noqa: E402
from lategraph.data import BatchGrid, load                                    # noqa: E402

EMPTY = np.empty(0, dtype=np.int64)


def steps_of(S, B, max_events):
    """Event ids of the test window, grouped into steps of roughly B events (time windows, like BatchGrid)."""
    J = max(1, max_events // B)
    grid = BatchGrid(S.t, S.test0, B, J)
    test = torch.arange(S.test0, S.num_events)
    step = grid.step_of_time(S.t[test]).numpy()
    inside = (step >= 0) & (step < grid.J)
    events, step = test.numpy()[inside], step[inside]
    order = np.lexsort((events, step))
    events, step = events[order], step[order]
    bounds = np.searchsorted(step, np.arange(grid.J + 1))
    return [events[bounds[k]:bounds[k + 1]] for k in range(grid.J)]


def cone_of(steps, k0, e, src, dst, t, aggregator, num_nodes):
    """Number of updates changed by deleting event e of step k0, with the 'last' or the 'mean' aggregator."""
    changed = np.zeros(num_nodes, dtype=bool)
    events = steps[k0]
    if aggregator == "last":
        nodes_old, _, events_old = last_choice(src, dst, t, events)
        rest = events[events != e]
        nodes_new = last_choice(src, dst, t, rest)[0] if rest.size else EMPTY
        dirty = set(nodes_old[events_old == e].tolist())                # updates that read the deleted event ...
        dirty |= set(nodes_old.tolist()) - set(nodes_new.tolist())      # ... and nodes the step no longer updates
        cone = len(set(nodes_new.tolist()) & dirty)
        changed[list(dirty)] = True
    else:
        u, v = int(src[e]), int(dst[e])
        rest = events[events != e]
        cone = len({u, v} & set(np.r_[src[rest], dst[rest]].tolist()))
        changed[[u, v]] = True
    if not changed.any():
        return 0
    for events in steps[k0 + 1:]:
        if events.size == 0:
            continue
        if aggregator == "last":
            nodes, other, _ = last_choice(src, dst, t, events)
            affected = changed[nodes] | changed[other]
        else:
            a, b = src[events], dst[events]
            touched = changed[a] | changed[b]                            # an event touching a changed memory
            nodes = np.unique(np.r_[a, b])
            affected = np.isin(nodes, np.unique(np.r_[a[touched], b[touched]])) | changed[nodes]
        cone += int(affected.sum())
        changed[nodes[affected]] = True
    return cone


def cone_of_set(steps, deleted, src, dst, t, num_nodes):
    """Cone (with last-message aggregation) of deleting a set of events together: the updates of the corrected
    trajectory that get recomputed, counted as in structural_cone()."""
    deleted_set = set(int(e) for e in deleted)
    first = min(k for k in range(len(steps)) if any(int(e) in deleted_set for e in steps[k].tolist()))
    changed = np.zeros(num_nodes, dtype=bool)
    cone = 0
    for events in steps[first:]:
        if events.size == 0:
            continue
        has_deleted = any(int(e) in deleted_set for e in events.tolist())
        rest = events[~np.isin(events, list(deleted_set))] if has_deleted else events
        nodes, partners, chosen = last_choice(src, dst, t, rest) if rest.size else (EMPTY, EMPTY, EMPTY)
        if has_deleted:
            old = {int(n): (int(o), int(c)) for n, o, c in zip(*last_choice(src, dst, t, events))}
            same = np.array([old.get(int(n)) == (int(o), int(c)) for n, o, c in zip(nodes, partners, chosen)], dtype=bool)
            gone = np.array(sorted(set(old) - set(nodes.tolist())), dtype=np.int64)
        else:
            same, gone = np.ones(nodes.size, dtype=bool), EMPTY
        affected = ~same | changed[nodes] | changed[partners]
        cone += int(affected.sum())
        changed[nodes[affected]] = True
        if gone.size:
            changed[gone] = True
    return cone


def run_requests(name, n_requests, max_events, B=200):
    """Requests at the user level (all window events of a random user) and batched requests (k random events
    together)."""
    started = time.time()
    S = load(name)
    src, dst, t = S.src.numpy(), S.dst.numpy(), S.t.numpy()
    steps = steps_of(S, B, max_events)
    updates = np.array([np.unique(np.r_[src[events], dst[events]]).size for events in steps])
    every_event = np.concatenate(steps)
    step_ends = np.cumsum([s.size for s in steps])
    rng = np.random.default_rng(1)
    users = np.unique(src[every_event])
    out = {}
    for kind, sizes in (("user", (None,)), ("batch", (1, 10, 100))):
        for k in sizes:
            shares, n_events = [], []
            for _ in range(n_requests):
                if kind == "user":
                    user = int(rng.choice(users))
                    deleted = every_event[src[every_event] == user]
                else:
                    deleted = rng.choice(every_event, k, replace=False)
                first_position = np.flatnonzero(np.isin(every_event, deleted)).min()
                first = min(int(np.searchsorted(step_ends, first_position, side="right")), len(steps) - 1)
                later = int(updates[first:].sum())
                shares.append(cone_of_set(steps, deleted, src, dst, t, S.num_nodes) / max(later, 1))
                n_events.append(len(deleted))
            key = "user" if kind == "user" else f"batch{k}"
            out[key] = dict(requests=n_requests, events_median=float(np.median(n_events)), expected=float(np.mean(shares)),
                            median=float(np.median(shares)), effective=float(np.mean(np.array(shares) > 0)))
            print(f"[{time.time() - started:.0f}s] {name} {key}: median {np.median(n_events):.0f} events per request; expected "
                  f"cone {100 * np.mean(shares):.1f}% of the later updates (median {100 * np.median(shares):.1f}%)", flush=True)
    folder = paths.RESULTS / "cone"
    folder.mkdir(parents=True, exist_ok=True)
    json.dump(dict(data=name, steps=len(steps), window_updates=int(updates.sum()), requests=out),
              open(folder / f"cone_requests_{name}.json", "w"), indent=1)


def run(name, edits, max_events, sizes):
    """Random single deletions for each step size and each aggregator."""
    started = time.time()
    S = load(name)
    src, dst, t = S.src.numpy(), S.dst.numpy(), S.t.numpy()
    rng = np.random.default_rng(0)
    out = dict(data=name, max_events=max_events, configs={})
    for B in sizes:
        steps = steps_of(S, B, max_events)
        updates = np.array([np.unique(np.r_[src[events], dst[events]]).size for events in steps])   # per node and step
        later = np.r_[np.cumsum(updates[::-1])[::-1][1:], 0]                                         # updates after k
        nonempty = [k for k in range(len(steps)) if steps[k].size]
        for aggregator in ("last", "mean"):
            rows = []
            for _ in range(edits):
                k0 = int(rng.choice(nonempty))
                e = int(rng.choice(steps[k0]))
                rows.append((int(sum(s.size for s in steps[k0 + 1:])), cone_of(steps, k0, e, src, dst, t, aggregator, S.num_nodes),
                             int(later[k0] + updates[k0])))
            rows = np.array(rows, dtype=np.float64)
            share = rows[:, 1] / np.maximum(rows[:, 2], 1)
            result = dict(steps=len(steps), step_events=B, edits=len(rows), effective=float(np.mean(share > 0)))
            for label, lo, hi in (("recent", 0, 2000), ("mid", 2000, 10000), ("old", 40000, 10 ** 9), ("all", -1, 10 ** 9)):
                aged = (rows[:, 0] > lo) & (rows[:, 0] <= hi)                   # grouped by age in events
                effective = aged & (share > 0)
                result[label] = dict(n=int(aged.sum()), expected=float(share[aged].mean()) if aged.any() else None,
                                     median_effective=float(np.median(share[effective])) if effective.any() else None)
            out["configs"][f"{aggregator}|{B}"] = result
            print(f"[{time.time() - started:.0f}s] {name} {aggregator:4s} B={B:4d}: {100 * result['effective']:.0f}% of deletions "
                  f"change a memory; expected cone (all edits) {100 * result['all']['expected']:.1f}% of the later updates; edits "
                  f">40k events old: expected {100 * (result['old']['expected'] or 0):.1f}%, median of effective "
                  f"{100 * (result['old']['median_effective'] or 0):.1f}%", flush=True)
    folder = paths.RESULTS / "cone"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"cone_sweep_{name}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The cone of a deletion by step size and aggregator (structural).")
    parser.add_argument("--data", nargs="+", default=["wikipedia", "reddit", "mooc", "lastfm"])
    parser.add_argument("--edits", type=int, default=1000)
    parser.add_argument("--max_events", type=int, default=100000)
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 200, 1000])
    parser.add_argument("--requests", type=int, default=0, help="also: this many user-level and batched requests per dataset")
    arguments = parser.parse_args()
    for data in arguments.data:
        if arguments.requests:
            run_requests(data, arguments.requests, arguments.max_events)
        else:
            run(data, arguments.edits, arguments.max_events, arguments.sizes)
