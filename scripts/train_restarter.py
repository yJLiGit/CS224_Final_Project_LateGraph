"""Train the TIGER-style restarter for one trained TGN: a network that estimates a node's memory from its latest
neighbour events, distilled on the history (lategraph/restarter.py).

  python scripts/train_restarter.py --data wikipedia --model tgn_wikipedia_s0

The restarter is saved to $LATEGRAPH_HOME/checkpoints/<model>_restarter.pt, and its fit (the MSE of the last epoch
relative to the variance of the memory) to results/restarter/<model>.json.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                   # noqa: E402
from lategraph.data import load                               # noqa: E402
from lategraph.memory import EventTable                       # noqa: E402
from lategraph.model import load_checkpoint                   # noqa: E402
from lategraph.restarter import train_restarter               # noqa: E402


def main():
    """Train the restarter of one model and save it."""
    p = argparse.ArgumentParser(description="Train the restarter of one trained TGN.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    S = load(args.data)
    model = load_checkpoint(paths.CKPT / f"{args.model}.pt")
    table = EventTable(S.src, S.dst, S.t, S.msg, torch.full((S.num_events,), -1, dtype=torch.long))
    lines = []

    def log(message):
        """Print a progress line and remember it (the fit is taken from the line of the last epoch)."""
        print(message)
        lines.append(message)

    restarter = train_restarter(model, S, table, epochs=args.epochs, log=log)
    torch.save(restarter.state_dict(), paths.CKPT / f"{args.model}_restarter.pt")
    epochs = [(float(mse), float(variance))
              for mse, variance in re.findall(r"MSE ([\d.]+) \(memory variance ([\d.]+)\)", "\n".join(lines))]
    mse, variance = epochs[-1]
    (paths.RESULTS / "restarter").mkdir(parents=True, exist_ok=True)
    json.dump(dict(model=args.model, epochs=len(epochs), mse=mse, memory_variance=variance,
                   explained_variance=1 - mse / variance), open(paths.RESULTS / "restarter" / f"{args.model}.json", "w"),
              indent=1)
    print(f"saved restarter for {args.model} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
