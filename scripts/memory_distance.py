"""How far apart are the memory carried over from training and the rebuilt memory, as a function of contraction depth?

  python scripts/memory_distance.py --models tgn_mooc_s0 tgn_mooc_s0_ssm0.9c0.8 tgn_mooc_s0_ssmfree ...

The carried memory is the one saved in the checkpoint after validation; the rebuilt one comes from processing the
training and validation events with the final weights in eval order. Both trajectories go through the same validation
events, so for a contractive memory they stay within D rho^c_n of each other, where c_n <- 1 + min(c_n, c_partner) at
each validation update, starting from c = 0 (all memories may differ when validation begins; the last-update times
agree). The script reports the median inf-norm distance per bin of c_n and per bin of the node's number of validation
updates, compared with the bound 2 rho^c_n. Writes results/memory_distance/<model>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lategraph import paths                                                   # noqa: E402
from lategraph.certify import last_choice                                     # noqa: E402
from lategraph.data import load                                               # noqa: E402
from lategraph.model import load_checkpoint                                   # noqa: E402
from sensitivity_probe import rebuild                                         # noqa: E402

BINS = ((0, 0), (1, 2), (3, 9), (10, 49), (50, 10 ** 9))


def depths(S):
    """For each node, the contraction depth c_n reached after the validation updates, and how many of them there
    were."""
    src, dst, t = S.src.numpy(), S.dst.numpy(), S.t.numpy()
    depth, updates = np.zeros(S.num_nodes), np.zeros(S.num_nodes, dtype=np.int64)
    for lo in range(S.val0, S.test0, 200):
        nodes, partners, _ = last_choice(src, dst, t, np.arange(lo, min(lo + 200, S.test0)))
        depth[nodes] = 1 + np.minimum(depth[nodes], depth[partners])
        updates[nodes] += 1
    return depth, updates


def main():
    """Compare the carried and the rebuilt memory of each model and write one record per model."""
    parser = argparse.ArgumentParser(description="The carried against the rebuilt memory, by contraction depth.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    folder = paths.RESULTS / "memory_distance"
    folder.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        S = load(name.split("_")[1])
        carried = torch.load(paths.CKPT / f"{name}.pt", map_location="cpu", weights_only=False)["state"]["memory.memory"].clone()
        model = load_checkpoint(paths.CKPT / f"{name}.pt")
        model.eval()
        rebuilt = rebuild(model, S)
        distance = (carried - rebuilt).abs().amax(1).numpy()
        depth, updates = depths(S)
        rho = None
        if hasattr(model.memory.gru, "rho") and not getattr(model.memory.gru, "free", False):
            rho = float(model.memory.gru.rho())
        seen = np.abs(carried.numpy()).sum(1) + np.abs(rebuilt.numpy()).sum(1) > 0
        out = dict(model=name, rho=rho, nodes=int(seen.sum()), by_updates={}, by_depth={})
        for lo, hi in BINS:
            chosen = seen & (updates >= lo) & (updates <= hi)
            out["by_updates"][f"{lo}-{hi}"] = dict(n=int(chosen.sum()),
                                                   median=float(np.median(distance[chosen])) if chosen.any() else None)
            chosen = seen & (depth >= lo) & (depth <= hi)
            out["by_depth"][f"{lo}-{hi}"] = dict(n=int(chosen.sum()),
                                                 median=float(np.median(distance[chosen])) if chosen.any() else None,
                                                 bound_at_lo=(2 * rho ** lo if rho is not None else None))
        if rho is not None:
            out["bound_holds"] = float(np.mean(distance[seen] <= 2 * rho ** depth[seen] + 1e-5))
        json.dump(out, open(folder / f"{name}.json", "w"), indent=1)
        print(name, "rho", rho, {k: (v["n"], None if v["median"] is None else round(v["median"], 4))
                                 for k, v in out["by_updates"].items()}, "bound holds", out.get("bound_holds"), flush=True)


if __name__ == "__main__":
    main()
