"""Train the default TGN (a GRU memory, as in scripts/train_tgn.py) on a large TGB dataset within a wall-clock budget.

  python scripts/train_tgn_scale.py --data tgbl-coin --seed 0 --threads 4 --hours 2

The script runs as many epochs as fit into --hours: a new epoch starts only if the time used so far plus the length
of the previous epoch stays within the budget, and at least one epoch always runs (train_tgn(time_budget=...)). The
checkpoint with the best validation AP is saved under the usual tag tgn_<data>_s<seed> in
$LATEGRAPH_HOME/checkpoints. The validation AP is the one train_tgn computes (one random negative per positive, over
the whole validation period, with the memory carried over from training). The record (validation AP and time of each
epoch, the configuration and the machine's load average) is written to results/scale/train_<tag>.json rather than
results/training/, which aggregate.py collects for the final report.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                 # noqa: E402
from lategraph.data import load                             # noqa: E402
from lategraph.model import TGNConfig                       # noqa: E402
from lategraph.train import train_tgn                       # noqa: E402


def machine():
    """The machine: its number of cores and the 1-, 5- and 15-minute load averages (other jobs share it)."""
    return dict(cpu="laptop CPU", cores=os.cpu_count(), loadavg=list(os.getloadavg()),
                time=time.strftime("%Y-%m-%d %H:%M:%S"))


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Train the default TGN on a large dataset within a time budget.")
    p.add_argument("--data", default="tgbl-coin")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hours", type=float, default=2.0, help="wall-clock budget for training (the epochs that fit)")
    p.add_argument("--max_epochs", type=int, default=15, help="at most this many epochs (train_tgn.py's default)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--force", action="store_true", help="overwrite an existing checkpoint")
    return p.parse_args()


def main():
    """Train within the time budget and write the record."""
    args = parse_args()
    paths.ensure_dirs()
    tag = f"tgn_{args.data}_s{args.seed}"
    checkpoint = paths.CKPT / f"{tag}.pt"
    assert args.force or not checkpoint.exists(), f"{checkpoint} exists (use --force to overwrite)"
    folder = paths.RESULTS / "scale"
    folder.mkdir(parents=True, exist_ok=True)
    S = load(args.data)
    load_log = []
    started_on = machine()
    started = time.time()

    def log(message):
        """Print a training message together with the load average, and keep both."""
        load_log.append(dict(after_sec=time.time() - started, loadavg=list(os.getloadavg()), msg=message))
        print(f"{message} | load {os.getloadavg()[0]:.1f}", flush=True)

    _, info = train_tgn(S, TGNConfig(), epochs=args.max_epochs, seed=args.seed, threads=args.threads, ckpt_path=checkpoint,
                        log=log, meta=dict(tag=tag), time_budget=3600 * args.hours)
    info["wall_sec"] = time.time() - started
    record = dict(experiment="train", config=vars(args), checkpoint=str(checkpoint), data=S.summary(),
                  train_events=S.val0, val_events=S.test0 - S.val0, batch_size=200, machine_start=started_on,
                  machine_end=machine(), load_log=load_log, **info)
    with open(folder / f"train_{tag}.json", "w") as f:
        json.dump(record, f, indent=1)
    print(f"{tag}: {info['epochs_run']} epochs, best val AP {info['best_val_ap']:.4f} at epoch {info['best_epoch']} "
          f"({info['wall_sec'] / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
