"""Train a single model of the TGN family and keep the checkpoint with the best validation AP.

  python scripts/train_tgn.py --data wikipedia --seed 0                      # the standard TGN
  python scripts/train_tgn.py --data wikipedia --seed 0 --emb id             # TGN that uses only its memory
  python scripts/train_tgn.py --data wikipedia --seed 0 --emb nomem          # control without a memory
  python scripts/train_tgn.py --data wikipedia --seed 0 --lam 10 --rho 0.75  # penalised toward contraction
  python scripts/train_tgn.py --data wikipedia --seed 0 --updater ssm --crho 0.9  # contractive state-space memory
  python scripts/train_tgn.py --data wikipedia --seed 0 --emb mixer          # GraphMixer, no memory

The checkpoint is written to $LATEGRAPH_HOME/checkpoints/<tag>.pt and the training curve to
results/training/<tag>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                 # noqa: E402
from lategraph.data import load                             # noqa: E402
from lategraph.model import TGNConfig                       # noqa: E402
from lategraph.train import train_tgn                       # noqa: E402


def model_tag(data, seed, emb="attn", lam=0.0, rho=0.9, updater="gru", crho=None, c=0.5):
    """Name used for a model's checkpoint and result files: tgn_<data>_s<seed> followed by one suffix per non-default
    variant (for example _jodie or _ssm0.9c0.8)."""
    tag = f"tgn_{data}_s{seed}"
    if emb == "proj" and updater == "rnn":
        return tag + "_jodie"                          # memory of JODIE: RNN updater plus time projection
    if emb != "attn":
        tag += f"_{emb}"
    if updater == "rnn":
        tag += "_rnn"
    elif updater in ("crnn", "ssm"):                   # contractive by design (rho = crho), row bound c
        tag += f"_{updater}{crho:g}" + (f"c{c:g}" if c != 0.5 else "")
    if lam > 0:
        tag += f"_rho{rho}_lam{lam:g}"
    return tag


def checkpoint_tag(args):
    """Tag of this run: model_tag() (or the name of the unconstrained SSM) followed by a suffix per extra option."""
    if args.ssm_free:
        tag = f"tgn_{args.data}_s{args.seed}" + (f"_{args.emb}" if args.emb != "attn" else "") + "_ssmfree"
    else:
        tag = model_tag(args.data, args.seed, args.emb, args.lam, args.rho, args.updater, args.crho, args.c)
    ssm = args.updater == "ssm"
    parts = ["lin" if ssm and args.ssm_kind == "linear" else "",
             f"h{args.ssm_heads}" if ssm and args.ssm_heads else "",
             f"n{args.ssm_noise:g}" if ssm and args.ssm_noise > 0 else "",
             ("_nemb" + ("0" if args.node_emb_std == 0 else "")) if args.node_emb else "",
             f"_k{args.n_neighbors}" if args.n_neighbors != 10 else "",
             "_dyglib" if args.mixer_dyglib else "",
             f"_te{args.time_enc}" if args.time_enc != "learned" else "",
             f"_p{args.patience}" if args.patience else "",
             "_selrb" if args.select_rebuilt else "",
             "_ep" + str(args.epochs) if args.epochs != 15 and not args.suffix else "",
             args.suffix]
    return tag + "".join(parts)


def config(args):
    """Build the TGNConfig from the command line."""
    a_min = (1 - args.crho) / (1 - args.c)              # crnn: rho = 1 - a_min (1 - c)
    l_max = (args.crho - args.c) / (1 - args.c)         # ssm:  rho = l_max + (1 - l_max) c
    dyglib = dict(mixer_layers=2, mixer_token_expansion=0.5, mixer_dropout=0.1) if args.mixer_dyglib else {}
    return TGNConfig(emb=args.emb, updater=args.updater, crnn_amin=a_min, crnn_c=args.c, ssm_lmax=l_max,
                     ssm_kind=args.ssm_kind, ssm_heads=args.ssm_heads, ssm_free=args.ssm_free, node_emb=args.node_emb,
                     ssm_noise=args.ssm_noise, ssm_clamp=1.0 if args.ssm_noise > 0 else 0.0,
                     node_emb_std=args.node_emb_std, n_neighbors=args.n_neighbors, time_enc=args.time_enc, **dyglib)


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Train one TGN-family model and save its best checkpoint.")
    p.add_argument("--data", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--emb", default="attn", choices=["attn", "id", "nomem", "proj", "mixer"])
    p.add_argument("--updater", default="gru", choices=["gru", "rnn", "crnn", "ssm"])
    p.add_argument("--crho", type=float, default=0.9, help="crnn: rho = 1 - a_min (1 - c); ssm: rho = l_max + (1 - l_max) c")
    p.add_argument("--c", type=float, default=0.5, help="crnn, ssm: L1 bound of each row of the memory block of W")
    p.add_argument("--ssm_kind", default="tanh", choices=["linear", "tanh"], help="ssm: candidate linear or through tanh")
    p.add_argument("--ssm_heads", type=int, default=0, help="ssm: 0 = a decay per dimension (inf-norm); H = a decay per head "
                   "(L2)")
    p.add_argument("--ssm_free", action="store_true", help="ssm: the same cell without the contraction constraint (tag _ssmfree)")
    p.add_argument("--ssm_noise", type=float, default=0.0, help="ssm: Gaussian noise std at every memory update, with the "
                   "memories the cell reads clamped to [-1, 1] (tag suffix n<noise>)")
    p.add_argument("--node_emb", action="store_true", help="add a learned static embedding per node (tag suffix _nemb)")
    p.add_argument("--node_emb_std", type=float, default=0.1, help="their initial std (0: zeros; tag suffix _nemb0)")
    p.add_argument("--n_neighbors", type=int, default=10, help="neighbours per node (training loader and mixer; tag suffix "
                   "_k<n>)")
    p.add_argument("--mixer_dyglib", action="store_true", help="mixer: DyGLib's configuration (2 blocks, token expansion 0.5, "
                   "dropout 0.1; tag suffix _dyglib)")
    p.add_argument("--time_enc", default="learned", choices=["learned", "geo", "fixed"], help="time encoder: PyG's (learned), "
                   "DyGLib's initialisation (geo, trained) or those frequencies frozen (fixed); tag suffix _te<geo|fixed>")
    p.add_argument("--patience", type=int, default=None, help="stop after this many epochs without a better validation AP")
    p.add_argument("--select_rebuilt", action="store_true", help="select the epoch by validation AP with a rebuilt memory "
                   "(tag suffix _selrb)")
    p.add_argument("--lam", type=float, default=0.0)
    p.add_argument("--rho", type=float, default=0.9)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--suffix", default="", help="appended to the checkpoint name (e.g. _ep30 for a longer-trained model)")
    return p.parse_args()


def main():
    """Train a single model and write its checkpoint and training record (results/training/<tag>.json)."""
    args = parse_args()
    paths.ensure_dirs()
    tag = checkpoint_tag(args)
    out_dir = paths.RESULTS / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    S = load(args.data)
    train_batches = val_batches = None
    if "day_bounds" in S.extra:                      # SEC Form 4: a batch per calendar day of occurrence
        train_batches = [(lo, hi) for lo, hi in S.extra["day_bounds"] if hi <= S.val0]
        val_batches = [(lo, hi) for lo, hi in S.extra["day_bounds"] if lo >= S.val0 and hi <= S.test0]

    def log(message):
        """Print a line of progress."""
        print(message, flush=True)

    started = time.time()
    _, info = train_tgn(S, config(args), epochs=args.epochs, seed=args.seed, lam=args.lam, rho=args.rho,
                        train_batches=train_batches, val_batches=val_batches, threads=args.threads,
                        ckpt_path=paths.CKPT / f"{tag}.pt", log=log, meta=dict(tag=tag), patience=args.patience,
                        select_rebuilt=args.select_rebuilt)
    info["wall_sec"] = time.time() - started
    with open(out_dir / f"{tag}.json", "w") as f:
        json.dump(info, f, indent=1)
    log(f"{tag}: best val AP {info['best_val_ap']:.4f} at epoch {info['best_epoch']} ({info['wall_sec'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
