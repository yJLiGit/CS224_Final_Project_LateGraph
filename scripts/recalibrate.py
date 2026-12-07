"""Does a memory-based TGN lose accuracy with a rebuilt memory because its decoder was fitted to the memories of
training?

  python scripts/recalibrate.py --model tgn_mooc_s1 --epochs 3

Ordinary training resets the memory every epoch and builds it while the weights keep changing, and the embedding
layer and link predictor adapt to those memories. Rebuilt from the history with the final weights, the memories look
different. This script freezes the memory updater (with its message function) and trains only the embedding layer and
the link predictor for a few more epochs, so that they see the memories the final updater produces: PyG's memory
stays in eval mode, so each batch updates it immediately, as in deployment (lategraph/train.py). The checkpoint is
saved as <model>_recal (or <model>_recal<epochs> when the number of epochs is not 3); evaluate it with
scripts/eval_test_ap.py (rebuilt and --carried).
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                                   # noqa: E402
from lategraph.data import load                                               # noqa: E402
from lategraph.model import TGNConfig                                         # noqa: E402
from lategraph.train import train_tgn                                         # noqa: E402


def main():
    """Recalibrate the decoder of one model with the memory updater frozen, and save the resulting checkpoint."""
    p = argparse.ArgumentParser(description="Retrain a TGN's decoder on the memories of its final updater.")
    p.add_argument("--model", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    args = p.parse_args()
    checkpoint = torch.load(paths.CKPT / f"{args.model}.pt", map_location="cpu", weights_only=False)
    data, seed = args.model.split("_")[1], int(args.model.split("_")[2][1:])        # tgn_<data>_s<seed>... names
    tag = f"{args.model}_recal" + (str(args.epochs) if args.epochs != 3 else "")
    config = TGNConfig(**{k: v for k, v in checkpoint["cfg"].items() if k in TGNConfig.__dataclass_fields__})
    train_tgn(load(data), config, epochs=args.epochs, seed=seed, threads=args.threads, lr=args.lr,
              ckpt_path=paths.CKPT / f"{tag}.pt", log=lambda message: print(message, flush=True),
              meta=dict(tag=tag, recalibrated_from=args.model), init_state=checkpoint["state"], freeze_memory=True)


if __name__ == "__main__":
    main()
