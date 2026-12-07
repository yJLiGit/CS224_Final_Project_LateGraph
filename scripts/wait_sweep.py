"""When does the weighted cone of lazy deletion grow during the wait? A sweep over rho, plus the number of readers per
update in each stream.

  python scripts/wait_sweep.py --data wikipedia reddit mooc lastfm

Takes the random deletions of certify_wait.py (seed 0, 300 per dataset) with gap 10 and reports, for rho from 0.5 to
0.9, the share of the deletions not idle at the request (W > 0 there) whose weighted cone W is larger after the
longest wait than at the request. In expectation, one step of propagating the bounds changes W by at most sum_n b_n^2
(rho^2 (u_n + R_n) - u_n), where u_n is the probability that node n is updated and R_n the expected number of updates
per step that read it; a node with r_n = R_n / u_n readers per update therefore spreads its bound iff rho > 1 /
sqrt(1 + r_n). The script also reports how r_n is distributed over the stream's updates. Writes
results/certify_wait/sweep_<data>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lategraph import paths                                                   # noqa: E402
from lategraph.certify import affected_by_deletion, last_choice, lazy_deletion_bounds  # noqa: E402
from lategraph.data import load                                               # noqa: E402
from cone_sweep import steps_of                                               # noqa: E402

RHOS = (0.5, 0.6, 0.65, 0.7, 0.72, 0.75, 0.8, 0.85, 0.9)


def readers_per_update(choice, num_nodes):
    """Distribution over the updates of r_n = (updates that read node n as their partner) / (updates of node n)."""
    updates, reads = np.zeros(num_nodes), np.zeros(num_nodes)
    for nodes, partners, _ in choice:
        if nodes.size:
            np.add.at(updates, nodes, 1)
            np.add.at(reads, partners, 1)
    r = reads / np.maximum(updates, 1)
    active = updates > 0
    weight = updates[active] / updates[active].sum()           # each node weighted by its share of all updates
    return dict(median_node=float(np.median(r[active])), mean_over_updates=float(np.sum(weight * r[active])),
                share_updates_above_one=float(np.sum(weight * (r[active] > 1))),
                p90_over_updates=float(np.quantile(r[active], 0.9)))


def run(name, gap=10):
    """Run the sweep on the deletions of certify_<name>.json."""
    cert = json.load(open(paths.RESULTS / "certify_wait" / f"certify_{name}.json"))
    S = load(name)
    src, dst, t = S.src.numpy(), S.dst.numpy(), S.t.numpy()
    steps = steps_of(S, 200, 100000)
    choice = [last_choice(src, dst, t, events) if events.size else (np.empty(0, int),) * 3 for events in steps]
    longest = max(cert["waits"])
    out = dict(data=name, gap=gap, wait=longest, readers_per_update=readers_per_update(choice, S.num_nodes), grows={})
    affected = [affected_by_deletion(src, dst, t, steps[row["step"]], row["event"]) for row in cert["rows"]]
    for rho in RHOS:
        grows = []
        for row, nodes in zip(cert["rows"], affected):
            W = lazy_deletion_bounds(choice, row["step"], nodes, S.num_nodes, rho, gap, longest)
            if W[0] > 0:
                grows.append(W[longest] > W[0])
        out["grows"][str(rho)] = dict(share=float(np.mean(grows)) if grows else None, n=len(grows))
    json.dump(out, open(paths.RESULTS / "certify_wait" / f"sweep_{name}.json", "w"), indent=1)
    print(name, out["readers_per_update"], {k: round(v["share"], 3) for k, v in out["grows"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Does the weighted cone grow while waiting? A sweep over rho.")
    parser.add_argument("--data", nargs="+", default=["wikipedia", "reddit", "mooc", "lastfm"])
    for data in parser.parse_args().data:
        run(data)
