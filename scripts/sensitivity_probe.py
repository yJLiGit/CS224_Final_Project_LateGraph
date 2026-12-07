"""How sensitive is a rebuilt memory to tiny changes of the weights? (This is the mechanism behind the gap between the
memory carried over from training and the rebuilt one.)

  python scripts/sensitivity_probe.py --models tgn_mooc_s1 tgn_mooc_s1_tefixed tgn_wikipedia_s0 --eps 1e-6 1e-4

For each model, the memory is rebuilt from the history (training and validation events, eval order, batches of 200)
with the final weights, and then again with one group of weights multiplied by (1 + eps * N(0, 1)): the time encoder,
the GRU (the memory updater), or both. Reported is the median of |m' - m|_2 / |m|_2 over the nodes with a nonzero
memory, over three draws per setting. Writes results/sensitivity/<model>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                                   # noqa: E402
from lategraph.data import load                                               # noqa: E402
from lategraph.model import load_checkpoint                                   # noqa: E402

GROUPS = {"time_enc": lambda name: name.startswith("memory.time_enc."), "gru": lambda name: name.startswith("memory.gru."),
          "all_memory": lambda name: name.startswith("memory.")}


@torch.no_grad()
def rebuild(model, S):
    """Memory rebuilt from the history with the current weights, using the batches of lategraph/train.py (eval
    order)."""
    memory = model.memory
    memory.eval()
    memory.reset_state()
    batches = [(b, min(b + 200, S.val0)) for b in range(0, S.val0, 200)] + \
              [(b, min(b + 200, S.test0)) for b in range(S.val0, S.test0, 200)]
    for lo, hi in batches:
        events = torch.arange(lo, hi)
        memory.update_state(S.src[events], S.dst[events], S.t[events], S.msg[events])
    return memory.memory.clone()


@torch.no_grad()
def perturbed(params, original, chosen, eps, draw):
    """Set the weights: the selected group multiplied by (1 + eps N(0, 1)) with the draw fixed by ``draw``, all
    others at their original values."""
    gen = torch.Generator().manual_seed(100 * draw + 7)
    for name, value in params.items():
        value.copy_(original[name] * (1 + eps * torch.randn(value.shape, generator=gen, dtype=value.dtype)) if chosen(name)
                    else original[name])


def main():
    """Run the probe on every model and write one record for each."""
    parser = argparse.ArgumentParser(description="How much the rebuilt memory moves under tiny weight changes.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--eps", type=float, nargs="+", default=[1e-6, 1e-4])
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    folder = paths.RESULTS / "sensitivity"
    folder.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        S = load(name.split("_")[1])
        model = load_checkpoint(paths.CKPT / f"{name}.pt")
        model.eval()
        params = dict(model.named_parameters())      # shared modules only once (the time encoder is also gnn.time_enc)
        original = {k: v.detach().clone() for k, v in params.items()}
        reference = rebuild(model, S)
        nonzero = reference.norm(dim=1) > 0
        out = dict(model=name, nodes=int(nonzero.sum()), groups={})
        for group, chosen in GROUPS.items():
            for eps in args.eps:
                medians = []
                for draw in range(args.draws):
                    perturbed(params, original, chosen, eps, draw)
                    relative = ((rebuild(model, S) - reference).norm(dim=1)[nonzero] / reference.norm(dim=1)[nonzero]).numpy()
                    medians.append(float(np.median(relative)))
                out["groups"][f"{group}|{eps:g}"] = dict(median_rel_change=float(np.median(medians)), draws=medians)
                print(f"{name}: {group} x (1 + {eps:g} N(0,1)): median relative change {100 * np.median(medians):.3f}%", flush=True)
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(original[k])
        json.dump(out, open(folder / f"{name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
