"""For each JODIE dataset, the number of validation events that involve a node absent from the training period.

  python scripts/data_stats.py          -> results/data_stats/new_nodes.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                     # noqa: E402
from lategraph.data import load                 # noqa: E402


def new_node_stats(S):
    """Validation events (and the share of them with an endpoint not seen in training), the unseen nodes, and the
    items."""
    src, dst = S.src.numpy(), S.dst.numpy()
    seen = np.zeros(S.num_nodes, bool)
    seen[src[:S.val0]] = True
    seen[dst[:S.val0]] = True
    val = slice(S.val0, S.test0)
    return dict(val_events=int(S.test0 - S.val0),
                val_events_new_node=float(np.mean(~(seen[src[val]] & seen[dst[val]]))),
                new_nodes=int(len(set(np.r_[src[val], dst[val]].tolist()) - set(np.flatnonzero(seen).tolist()))),
                items=int(S.dst_max - S.dst_min + 1))


out = {}
for name in ("wikipedia", "reddit", "mooc", "lastfm"):
    out[name] = new_node_stats(load(name))
    print(name, out[name])
folder = paths.RESULTS / "data_stats"
folder.mkdir(parents=True, exist_ok=True)
json.dump(out, open(folder / "new_nodes.json", "w"), indent=1)
