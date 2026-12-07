"""Attention compared with exact influence, one channel at a time, using the per-event records of
scripts/run_influence.py.

  python scripts/analyze_influence.py      -> results/influence/attention_vs_channels.json

Attention only weighs the neighbour list, so apart from the total effect of deleting an event we also compare it with
the effect through the neighbour list alone, with the memory left unchanged. For each query: the Spearman correlation
between attention weights and |influence| over the events in the list, and whether the most-attended event is also
the most influential. Results are pooled over the queries of all seeds, with 95% bootstrap intervals and the chance
level of picking an event from the list at random.
"""
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

RESULTS = Path(__file__).resolve().parents[1] / "results" / "influence"
CHANNELS = (("total", "d_both"), ("list", "d_list"))      # a channel, and the record's influence through that channel
rng = np.random.default_rng(0)


def bootstrap_ci(values, n=2000):
    """Mean of ``values`` with its 95% bootstrap interval (NaNs when there are no values)."""
    values = np.asarray(values, float)
    if values.size == 0:
        return [float("nan")] * 2
    means = [np.mean(rng.choice(values, values.size)) for _ in range(n)]
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def queries(records):
    """Records of all queries, keeping only the neighbour-list events that attention weighed."""
    by_query = defaultdict(list)
    for r in records:
        if r["in_list"] and r["att"] is not None:
            by_query[r["q"]].append(r)
    return by_query.values()


runs_of = defaultdict(list)                                # dataset -> records of each seed
for path in sorted(glob.glob(str(RESULTS / "influence_tgn_*_s[0-9]_records.json"))):
    runs_of[re.search(r"influence_tgn_(.+)_s\d+_records", path).group(1)].append(json.load(open(path)))
out = {}
for data, runs in runs_of.items():
    spearman = {channel: [] for channel, _ in CHANNELS}
    top1 = {channel: [] for channel, _ in CHANNELS}
    chance, per_seed = [], []
    for records in runs:
        before = len(top1["total"])
        for rs in queries(records):
            if len(rs) < 3:
                continue
            attention = np.array([r["att"] for r in rs])
            for channel, key in CHANNELS:
                influence = np.abs([r[key] for r in rs])
                if np.ptp(influence) > 0 and np.ptp(attention) > 0:
                    spearman[channel].append(spearmanr(attention, influence).statistic)
                top1[channel].append(float(np.argmax(attention) == np.argmax(influence)))
            chance.append(1 / len(rs))
        per_seed.append(float(np.mean(top1["total"][before:])) if len(top1["total"]) > before else float("nan"))
    out[data] = dict(seeds=len(runs), queries=len(chance),
                     **{f"spearman_{channel}_median": float(np.median(spearman[channel])) for channel in spearman},
                     **{f"top1_{channel}": float(np.mean(top1[channel])) for channel in top1},
                     **{f"top1_{channel}_ci": bootstrap_ci(top1[channel]) for channel in top1},
                     top1_chance=float(np.mean(chance)), top1_total_per_seed=per_seed)
    print(data, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[data].items()})
json.dump(out, open(RESULTS / "attention_vs_channels.json", "w"), indent=1)
