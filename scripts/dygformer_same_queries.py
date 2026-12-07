"""Streaming MRR of the memory models on exactly the queries DyGFormer was scored on (a fixed sample of up to 40 per
test step).

  python scripts/dygformer_same_queries.py

For each results/dygformer/dygformer_<data>_s<seed>.json, it reads the per-query reciprocal ranks (100 random
negatives, all events on time) that scripts/run_stream.py stored for TGN, the contractive SSM and the contractive SSM
with static embeddings of the same seed, and averages them over DyGFormer's queries. The result goes to
results/dygformer/same_queries_<data>_s<seed>.json, so the report tables do not need the large per-query arrays.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                                   # noqa: E402

VARIANTS = {"gru": "", "ssm0.9c0.8": "_ssm0.9c0.8", "ssm0.9c0.8_nemb": "_ssm0.9c0.8_nemb"}   # ckpt suffixes


def mrr_on(queries, data, seed, suffix):
    """Mean reciprocal rank of a model over the query events ``queries`` (None if its per-query file is missing or
    does not cover all of them)."""
    path = paths.RESULTS / "stream" / f"tgn_{data}_s{seed}{suffix}_rand_bq200_d{seed}.npz"
    if not path.exists():
        return None
    ranks = np.load(path)
    position = {int(e): i for i, e in enumerate(ranks["query_event"])}
    found = [position[int(e)] for e in queries if int(e) in position]
    return float(np.mean(ranks["rr_r__oracle"][found])) if len(found) == queries.size else None


for path in sorted(glob.glob(str(paths.RESULTS / "dygformer" / "dygformer_*_s*.json"))):
    run = json.load(open(path))
    data, seed = run["config"]["data"], run["config"]["seed"]
    queries = np.array(run["query_event"])
    out = dict(data=data, seed=seed, queries=int(queries.size), dygformer=run["mrr_rand"],
               mrr={name: mrr_on(queries, data, seed, suffix) for name, suffix in VARIANTS.items()})
    json.dump(out, open(paths.RESULTS / "dygformer" / f"same_queries_{data}_s{seed}.json", "w"), indent=1)
    print(f"{data} seed {seed}: DyGFormer {run['mrr_rand']:.3f}; "
          + ", ".join(f"{k} {v:.3f}" if v is not None else f"{k} --" for k, v in out["mrr"].items()))
