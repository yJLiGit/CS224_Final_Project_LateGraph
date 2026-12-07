"""What waiting requires on real streams, compared with what the lazy-deletion certificate certifies.

  python scripts/check_need.py --data wikipedia reddit mooc lastfm

Works on the random deletions in results/certify_wait/certify_<data>.json. For W <= W* it is necessary that every
node whose update in the step of the deleted event differs, and which is updated again before the request, gets at
least L = ceil(ln(1/W*) / (2 ln(1/rho))) updates after its first one (its bound shrinks by at most rho per update).
The script compares the share of deletions meeting this condition with the share the certificate certifies (which can
be no larger), and counts the deletions whose weighted cone grows during the wait (possible when rho > 1/sqrt(2)
while few nodes carry a bound). Settings: d = 100 and (1, 1e-5)-DP. Writes results/certify_wait/need_<data>.json.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lategraph import paths                                                   # noqa: E402
from lategraph.certify import affected_by_deletion, last_choice               # noqa: E402
from lategraph.data import load                                               # noqa: E402
from cone_sweep import steps_of                                               # noqa: E402


def updates_needed(rho, sigma, mu_star, d=100):
    """Returns (L, W*): the W* permitted by mu* (with mu = (2 sqrt(d) / sigma) sqrt(W)) and the number of updates L a
    bound of 1 needs to drop below it."""
    w_star = (mu_star * sigma) ** 2 / (4 * d)
    return math.ceil(math.log(1 / w_star) / (2 * math.log(1 / rho))), w_star


def update_steps(src, dst, t, steps):
    """Map each node to the steps in which it is updated, in increasing order."""
    steps_of_node = {}
    for k, events in enumerate(steps):
        if events.size:
            for node in last_choice(src, dst, t, events)[0].tolist():
                steps_of_node.setdefault(node, []).append(k)
    return steps_of_node


def run(name):
    """All settings of rho, sigma, gap and waiting time, on the deletions of certify_<name>.json."""
    cert = json.load(open(paths.RESULTS / "certify_wait" / f"certify_{name}.json"))
    S = load(name)
    src, dst, t = S.src.numpy(), S.dst.numpy(), S.t.numpy()
    steps = steps_of(S, 200, 100000)
    updated_at = update_steps(src, dst, t, steps)
    affected = [affected_by_deletion(src, dst, t, steps[row["step"]], row["event"]).tolist() for row in cert["rows"]]
    mu, longest = cert["mu_star_eps1"], max(cert["waits"])
    out = dict(data=name, deletions=len(cert["rows"]), wait=longest, mu_star=mu, settings={})
    for rho in (0.3, 0.5, 0.9):
        for sigma in (0.05, 0.2):
            L, w_star = updates_needed(rho, sigma, mu)
            for gap in (10, 25):
                for wait, label in ((0, "request"), (longest, "waited")):
                    necessary, certified, violations = [], [], 0
                    for row, nodes in zip(cert["rows"], affected):
                        k0, enough = row["step"], True
                        for x in nodes:
                            later = [k for k in updated_at.get(x, []) if k0 < k <= k0 + gap + wait]
                            if any(k <= k0 + gap for k in later) and len(later) - 1 < L:   # read, too few later updates
                                enough = False
                        certifies = (row["W"][f"{rho}|{gap}|{wait}"] or 0) <= w_star
                        necessary.append(enough)
                        certified.append(certifies)
                        violations += int(certifies and not enough)
                    out["settings"][f"{rho}|{sigma}|{gap}|{label}"] = dict(
                        L=L, w_star=w_star, necessary=float(np.mean(necessary)), certified=float(np.mean(certified)),
                        violations=violations)
        weight = lambda row, wait: row["W"][f"{rho}|10|{wait}"] or 0        # W for gap 10 after waiting `wait` steps
        grows = [weight(row, longest) > weight(row, 0) for row in cert["rows"] if weight(row, 0) > 0]
        out["settings"][f"{rho}|grows"] = dict(share=float(np.mean(grows)) if grows else None, n=len(grows))
    json.dump(out, open(paths.RESULTS / "certify_wait" / f"need_{name}.json", "w"), indent=1)
    for key, value in out["settings"].items():
        if key.endswith("10|waited") or key.endswith("grows"):
            print(name, key, value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="What waiting needs against what the certificate certifies.")
    parser.add_argument("--data", nargs="+", default=["wikipedia", "reddit", "mooc", "lastfm"])
    for data in parser.parse_args().data:
        run(data)
