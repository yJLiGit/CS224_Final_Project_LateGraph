"""Test AP of trained models of the TGN family, in the way DyGLib reports it (one random negative destination per
positive, fixed seed).

  python scripts/eval_test_ap.py --models tgn_wikipedia_s0 tgn_wikipedia_s0_ssm0.9c0.8 ...

By default the memory is rebuilt with the final weights: the model goes through the whole stream in chronological
batches of 200 (training, then validation, then test events) without updating any weight, as during validation in
lategraph/train.py, and the AP is averaged over the test batches (results/test_ap/<model>.json). --carried: the
standard protocol, starting from the memory carried over from training (results/test_ap_carried/). --order train: the
memory is rebuilt with the final weights but in the update order of training (PyG's train mode for the training
events, where a node's message is applied at its next appearance, then the flush when switching to eval mode)
(results/test_ap_trainorder/). The negatives are drawn with the seed that scripts/train_dygformer.py uses for its
test AP, so all models face the same negatives.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch_geometric.nn.models.tgn import LastNeighborLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                                   # noqa: E402
from lategraph.data import load                                               # noqa: E402
from lategraph.model import load_checkpoint                                   # noqa: E402

TEST_NEG_SEED = 54321
VAL_NEG_SEED = 12345                                     # validation negatives, as in lategraph/train.py


def batches(start, end, size=200):
    """Consecutive batches [lo, hi) of ``size`` events, from ``start`` to ``end``."""
    return [(lo, min(lo + size, end)) for lo in range(start, end, size)]


def batch_ap(model, memory, loader, assoc, S, events, negatives):
    """AP of a single batch: its events, each against one negative destination, scored from the memories before the
    batch."""
    src, dst, t = S.src[events], S.dst[events], S.t[events]
    n_id, edge_index, e_id = loader(torch.cat([src, dst, negatives]).unique())
    assoc[n_id] = torch.arange(n_id.size(0))
    mem, last_update = memory(n_id)
    z = model.embed(mem, last_update, edge_index, S.t[e_id], S.msg[e_id], now=int(t.max()), n_id=n_id)
    positive, negative = model.score(z[assoc[src]], z[assoc[dst]]), model.score(z[assoc[src]], z[assoc[negatives]])
    labels = np.r_[np.ones(events.numel()), np.zeros(events.numel())]
    return average_precision_score(labels, torch.cat([positive, negative]).sigmoid().numpy())


@torch.no_grad()
def test_ap(model, S, also_val=False, order="eval"):
    """Go through the training, validation and test events in the batches of lategraph/train.py (batches of 200 from
    0 to val0, from val0 to test0, and from test0 on) and return the mean AP over the test batches (and over the
    validation batches). With order="train" the training events are processed in PyG's train mode, as in a training
    epoch, followed by the switch to eval."""
    memory = model.memory
    memory.reset_state()
    if order == "train":
        memory.train()
    loader = LastNeighborLoader(S.num_nodes, size=model.cfg.n_neighbors)
    assoc = torch.empty(S.num_nodes, dtype=torch.long)
    negatives = {"val": torch.Generator().manual_seed(VAL_NEG_SEED), "test": torch.Generator().manual_seed(TEST_NEG_SEED)}
    aps = {"val": [], "test": []}
    parts = [("train", b) for b in batches(0, S.val0)] + [("val", b) for b in batches(S.val0, S.test0)] + \
            [("test", b) for b in batches(S.test0, S.num_events)]
    for part, (lo, hi) in parts:
        events = torch.arange(lo, hi)
        if part != "train":
            if memory.training:
                memory.eval()                        # PyG empties its message store here, as each training epoch ends
            negative = torch.randint(S.dst_min, S.dst_max + 1, (events.numel(),), generator=negatives[part])
            aps[part].append(batch_ap(model, memory, loader, assoc, S, events, negative))
        memory.update_state(S.src[events], S.dst[events], S.t[events], S.msg[events])
        loader.insert(S.src[events], S.dst[events])
    test = float(np.mean(aps["test"]))
    return (test, float(np.mean(aps["val"]))) if also_val else test


@torch.no_grad()
def test_ap_carried(model, S, saved_state):
    """The standard protocol (PyG's TGN example, DyGLib, TGB): start from the memory carried over from training and
    validation, that is, the memory buffers stored in the checkpoint at the best epoch, then go through the test
    period in batches of 200. load_checkpoint() calls eval(), which makes PyG's TGNMemory flush its (empty) message
    store and overwrite those buffers, so they are first restored from the checkpoint. The neighbour lists contain
    all training and validation events (they do not depend on the weights). Returns (test AP, facts about the
    restored memory)."""
    memory = model.memory
    memory.memory.copy_(saved_state["memory.memory"])
    memory.last_update.copy_(saved_state["memory.last_update"])
    loader = LastNeighborLoader(S.num_nodes, size=model.cfg.n_neighbors)
    for lo, hi in batches(0, S.test0):
        loader.insert(S.src[lo:hi], S.dst[lo:hi])
    assoc = torch.empty(S.num_nodes, dtype=torch.long)
    negatives = torch.Generator().manual_seed(TEST_NEG_SEED)
    aps = []
    for lo, hi in batches(S.test0, S.num_events):
        events = torch.arange(lo, hi)
        negative = torch.randint(S.dst_min, S.dst_max + 1, (events.numel(),), generator=negatives)
        aps.append(batch_ap(model, memory, loader, assoc, S, events, negative))
        memory.update_state(S.src[events], S.dst[events], S.t[events], S.msg[events])
        loader.insert(S.src[events], S.dst[events])
    last_update = saved_state["memory.last_update"]
    return float(np.mean(aps)), dict(last_update_max=int(last_update.max()), t_last_val=int(S.t[S.test0 - 1]))


def main():
    """Compute each model's test AP under the selected protocol and write results/<outdir>/<model>.json."""
    p = argparse.ArgumentParser(description="Test AP of trained TGN-family models.")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--carried", action="store_true", help="the standard protocol: the memory carried over from training")
    p.add_argument("--outdir", default=None, help="results subfolder (default: test_ap, test_ap_carried or "
                   "test_ap_trainorder); test_ap_pygfixed* holds the runs with PyG's two TGN bug fixes (scripts/pyg_fixes/)")
    p.add_argument("--order", default="eval", choices=["eval", "train"], help="rebuilt memory: the update order of the "
                   "training events (eval: every batch at once, as in use; train: PyG's train mode, as in training)")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    default = "test_ap_carried" if args.carried else "test_ap" if args.order == "eval" else "test_ap_trainorder"
    out_dir = paths.RESULTS / (args.outdir or default)
    out_dir.mkdir(parents=True, exist_ok=True)
    streams = {}
    for name in args.models:
        data = name.split("_")[1]
        S = streams.setdefault(data, load(data))
        model = load_checkpoint(paths.CKPT / f"{name}.pt")
        model.eval()
        if args.carried:
            saved = torch.load(paths.CKPT / f"{name}.pt", map_location="cpu", weights_only=False)["state"]
            ap, info = test_ap_carried(model, S, saved)
            json.dump(dict(model=name, data=data, test_ap=ap, val_ap=model.meta.get("best_val_ap"), **info),
                      open(out_dir / f"{name}.json", "w"), indent=1)
            print(f"{name}: test AP {ap:.4f} with the carried-over memory ({info})", flush=True)
            continue
        ap, val_ap = test_ap(model, S, also_val=True, order=args.order)
        json.dump(dict(model=name, data=data, test_ap=ap, val_ap_recomputed=val_ap, val_ap=model.meta.get("best_val_ap"),
                       order=args.order), open(out_dir / f"{name}.json", "w"), indent=1)
        print(f"{name}: test AP {ap:.4f} (validation AP recomputed {val_ap:.4f}, at training "
              f"{model.meta.get('best_val_ap', float('nan')):.4f})", flush=True)


if __name__ == "__main__":
    main()
