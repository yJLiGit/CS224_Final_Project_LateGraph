"""Exact randomisation null for the canary audit, with a correction for multiple testing.

  python scripts/canary_null.py --draws 1000

For each canary experiment (results/canaries/canaries_*_scores.npz, which holds every model's scores on every canary,
after deletion and with the memory kept, and every model's membership row), each model in turn serves as the target
while the others are its shadows (LiRA with per-canary means and pooled variances, as in run_canaries.py). The null
permutes every model's membership row at the same time (one permutation per model, since a single permutation of the
canaries shared by all models would preserve the structure), then recomputes all leave-one-out statistics and the
mean AUC over targets for each repetition count. The p-value is (1 + #null >= observed) / (1 + draws), with Holm's
step-down correction over all tests after deletion. Writes results/canaries/null.json.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                                   # noqa: E402


def loo_lambda(S, inside):
    """Given scores S [M, C] and membership inside [M, C], returns Lambda [M, C] (target j against all other models)
    and the entries that have shadows of both kinds [M, C]; sums over the models are computed once and adjusted per
    target."""
    M, C = S.shape
    w_in = inside.astype(float)
    w_out = 1.0 - w_in
    sum_in, sum_out = (w_in * S).sum(0), (w_out * S).sum(0)
    square_in, square_out = (w_in * S * S).sum(0), (w_out * S * S).sum(0)
    count_in, count_out = w_in.sum(0), w_out.sum(0)
    lam, tested = np.zeros((M, C)), np.zeros((M, C), bool)
    for j in range(M):
        n_in, n_out = count_in - w_in[j], count_out - w_out[j]
        s_in, s_out = sum_in - w_in[j] * S[j], sum_out - w_out[j] * S[j]
        q_in, q_out = square_in - w_in[j] * S[j] ** 2, square_out - w_out[j] * S[j] ** 2
        mu_in, mu_out = s_in / np.maximum(n_in, 1), s_out / np.maximum(n_out, 1)
        var_in = np.sum(q_in - n_in * mu_in ** 2) / max(n_in.sum() - C, 1) + 1e-12
        var_out = np.sum(q_out - n_out * mu_out ** 2) / max(n_out.sum() - C, 1) + 1e-12
        s = S[j]
        lam[j] = -(s - mu_in) ** 2 / (2 * var_in) + (s - mu_out) ** 2 / (2 * var_out) - 0.5 * np.log(var_in / var_out)
        tested[j] = (n_in > 0) & (n_out > 0)
    return lam, tested


def auc(y, x):
    """ROC AUC of the scores x against the boolean labels y, computed from ranks (ties count one half)."""
    ranks = rankdata(x)
    n1 = y.sum()
    n0 = y.size - n1
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def mean_aucs(S, inside, groups):
    """Mean AUC over the targets that have both members and non-members in a group, for every group of canaries."""
    lam, tested = loo_lambda(S, inside)
    out = {}
    for group, chosen in groups.items():
        values = []
        for j in range(S.shape[0]):
            mask = tested[j] & chosen
            y = inside[j][mask]
            if 0 < y.sum() < y.size:
                values.append(auc(y, lam[j][mask]))
        out[group] = float(np.mean(values)) if values else None
    return out


def holm(tests, results):
    """Holm's step-down correction over the tests (name, group, p); stores p_holm in the results."""
    order = sorted(range(len(tests)), key=lambda i: tests[i][2])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(tests) - rank) * tests[i][2]))
        name, group, _ = tests[i]
        results[name]["after_deletion"][group]["p_holm"] = running


def main():
    """Compute the null for every experiment and condition, write the record and print the corrected p-values."""
    parser = argparse.ArgumentParser(description="The randomisation null of the canary audit.")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    results, tests = {}, []
    for path in sorted(glob.glob(str(paths.RESULTS / "canaries" / "canaries_*_scores.npz"))):
        name = Path(path).name.replace("_scores.npz", "")
        record = np.load(path)
        inside, reps = record["members"].astype(bool), record["reps"]
        groups = {"all": np.ones(reps.size, bool), **{f"r{r}": reps == r for r in np.unique(reps)}}
        results[name] = {}
        for condition in ("after_deletion", "without_deletion"):
            S = record[condition].astype(float)
            observed = mean_aucs(S, inside, groups)
            null = {group: [] for group in groups}
            for _ in range(args.draws):
                permuted = np.array([rng.permutation(row) for row in inside])
                for group, value in mean_aucs(S, permuted, groups).items():
                    null[group].append(value)
            results[name][condition] = {group: dict(mean_auc=observed[group], null_hi=float(np.percentile(null[group], 97.5)),
                                                    p=float((1 + np.sum(np.array(null[group]) >= observed[group])) / (1 + args.draws)))
                                        for group in groups}
            if condition == "after_deletion":
                tests += [(name, group, results[name][condition][group]["p"]) for group in groups if group != "all"]
            print(name, condition, {g: (round(v["mean_auc"], 3), round(v["p"], 3)) for g, v in results[name][condition].items()},
                  flush=True)
    holm(tests, results)
    json.dump(dict(draws=args.draws, tests=len(tests), results=results), open(paths.RESULTS / "canaries" / "null.json", "w"),
              indent=1)
    for name, group, p in sorted(tests, key=lambda t: t[2]):
        print(f"{name:40s} {group:5s} p {p:.4f} Holm {results[name]['after_deletion'][group]['p_holm']:.4f}")


if __name__ == "__main__":
    main()
