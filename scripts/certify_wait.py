"""When does waiting amount to a certified deletion? The contraction-weighted cone of a deletion in a noisy contractive
memory.

  python scripts/certify_wait.py --data wikipedia reddit mooc lastfm --deletions 300

A noisy contractive memory adds N(0, sigma^2 I) to each memory update and contracts (rate rho in the inf-norm, with
memories read through a clamp to [-1, 1]). Lazy deletion removes the event from the log and the neighbour store and
repairs exactly, in O(1), every endpoint not updated since the deleted event (no update has read it), leaving the rest
to the noise. The memories are then mu-GDP indistinguishable from exact deletion, with

    mu = (2 sqrt(d) / sigma) sqrt(W),   W = sum_n b_n^2,

where b_n (in units of the diameter 2 of [-1, 1]) bounds the difference of node n's memory and is propagated
structurally: b = 1 where an update's event, partner or last-update time differs, and b_n <- rho max(b_n, b_o) at
every other update (lategraph/certify.py). Computing W needs no model and no recomputation; the script computes it
for random deletions as a function of the time between event and request (the gap) and of the time waited after the
request, for several values of rho. Last-message aggregation, steps of 200 events, the first 100,000 test events.
Writes results/certify_wait/certify_<data>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lategraph import paths                                                   # noqa: E402
from lategraph.certify import affected_by_deletion, gdp_mu_for, last_choice, lazy_deletion_bounds  # noqa: E402
from lategraph.data import load                                               # noqa: E402
from cone_sweep import steps_of                                               # noqa: E402

RHOS = (0.3, 0.5, 0.7, 0.9)
GAPS = (0, 10, 25)            # steps from the deleted event to the request
WAITS = (0, 10, 25, 50, 100)  # steps waited after the request (as many as the window holds)


def run(name, n_deletions, max_events, seed=0):
    """W of random deletions for each rho, gap and waiting time; writes the record."""
    started = time.time()
    S = load(name)
    src, dst, t = S.src.numpy(), S.dst.numpy(), S.t.numpy()
    steps = steps_of(S, 200, max_events)
    J = len(steps)
    choice = [last_choice(src, dst, t, events) if events.size else (np.empty(0, int),) * 3 for events in steps]
    updated_at = {}                                                     # node -> steps where it is updated
    for k, (nodes, _, _) in enumerate(choice):
        for x in nodes.tolist():
            updated_at.setdefault(x, []).append(k)
    rng = np.random.default_rng(seed)
    waits = tuple(w for w in WAITS if max(GAPS) + w <= J - 10)
    horizon = max(GAPS) + max(waits)
    candidates = [k for k in range(J - horizon - 1) if steps[k].size]
    rows = []
    for i in range(n_deletions):
        k0 = int(rng.choice(candidates))
        e = int(rng.choice(steps[k0]))
        affected = affected_by_deletion(src, dst, t, steps[k0], e)      # updates that differ at step k0
        row = dict(step=k0, event=e, affected0=int(affected.size), W={})
        for rho in RHOS:
            for gap in GAPS:
                W = lazy_deletion_bounds(choice, k0, affected, S.num_nodes, rho, gap, max(waits))
                for w in waits:
                    row["W"][f"{rho}|{gap}|{w}"] = W.get(w)
        row["endpoint_idle_at_gap"] = {str(g): int(all(not any(k0 < k <= k0 + g for k in updated_at.get(x, [])) for x in affected.tolist()))
                                       for g in GAPS}
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"[{time.time() - started:.0f}s] {name}: {i + 1} deletions", flush=True)
    folder = paths.RESULTS / "certify_wait"
    folder.mkdir(parents=True, exist_ok=True)
    json.dump(dict(data=name, steps=J, deletions=n_deletions, rhos=RHOS, gaps=GAPS, waits=waits,
                   mu_star_eps1=gdp_mu_for(1.0, 1e-5), rows=rows), open(folder / f"certify_{name}.json", "w"))
    print(f"[{time.time() - started:.0f}s] {name}: done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The weighted cone W of lazy deletion while waiting.")
    parser.add_argument("--data", nargs="+", default=["wikipedia", "reddit", "mooc", "lastfm"])
    parser.add_argument("--deletions", type=int, default=300)
    parser.add_argument("--max_events", type=int, default=100000)
    arguments = parser.parse_args()
    for data in arguments.data:
        run(data, arguments.deletions, arguments.max_events)
