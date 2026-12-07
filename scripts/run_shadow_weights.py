"""A shadow-model attack on the WEIGHTS for deleted events of the training period (LiRA with shadow models, Carlini et
al. 2022): once the memory has been repaired exactly, can the weights still reveal anything about a deleted training
pair?

The pairs P = A u B are the ones of run_train_deletion.py (same seed and K), so the target model is that same
checkpoint, trained with A and without B. Shadow models j = 0..S-1 are trained on the same training data with a random
half of P (IN_j) and without the other half. Each model is then deployed exactly like the target after the deletion
request: its memory is built from the history WITHOUT any event of P (which is what exact repair of the memory
produces), its neighbour store leaves them out too, and every pair is scored at the first test step.

  LiRA (online)   Gaussian IN and OUT fits of the shadow scores for each pair (per-pair means, pooled variances), with
                  the statistic log N(s_T; mu_in, sd_in) - log N(s_T; mu_out, sd_out); AUC of A (trained on, then
                  deleted) against B
  LiRA (offline)  only the OUT fits: -(s_T - mu_out) / sd_out
  score alone     s_T itself
These are computed for the target with its memory repaired ('memory'), the target without any deletion ('none':
memory and store keep A), and the model retrained without A ('retrain', exact unlearning: the reference, at chance by
construction). The positive control ('none_matched') compares the target without deletion with shadows that are also
deployed without deletion (memory and store keep their IN pairs), which measures the full signal that weights, memory
and neighbour store carry about a pair from the training period.

  python scripts/run_shadow_weights.py --data wikipedia --seed 0 --shadows 16 --train 3     # train shadow 3 (one job each)
  python scripts/run_shadow_weights.py --data wikipedia --seed 0 --shadows 16 --attack      # when all shadows exist
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lategraph import paths                                              # noqa: E402
from lategraph.data import BatchGrid, load                               # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory            # noqa: E402
from lategraph.model import TGNConfig, load_checkpoint                   # noqa: E402
from lategraph.neighbors import TimeOrderedNeighborStore                 # noqa: E402
from lategraph.stream import score_pairs                                 # noqa: E402
from lategraph.train import train_tgn                                    # noqa: E402
from run_train_deletion import training_pairs                            # noqa: E402


def mask_of(S, pairs, pair_events):
    """Boolean mask of all events of the given pairs."""
    mask = torch.zeros(S.num_events, dtype=torch.bool)
    events = [e for p in pairs for e in pair_events[p]]
    if events:
        mask[torch.tensor(events, dtype=torch.long)] = True
    return mask


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Shadow-model attack on the weights after deleting training-period pairs.")
    p.add_argument("--data", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--K", type=int, default=500)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--shadows", type=int, default=16)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--train", type=int, default=None, help="train shadow model number TRAIN and exit")
    p.add_argument("--attack", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--node_emb", action="store_true", help="TGNs with a learned static embedding per node "
                   "(run_train_deletion.py --node_emb)")
    return p.parse_args()


class Deployment:
    """A model deployed at the first test step, with its memory and neighbour store built while leaving out some
    events."""

    def __init__(self, S, pairs):
        self.S = S
        self.grid = BatchGrid(S.t, S.test0, 200)
        step = torch.full((S.num_events,), -1, dtype=torch.long)
        step[:S.test0] = torch.arange(S.test0) // 200 - (S.test0 + 199) // 200
        test = torch.arange(S.test0, S.num_events)
        step[test] = self.grid.step_of_time(S.t[test])
        self.table = EventTable(S.src, S.dst, S.t, S.msg, step)
        self.batches = [torch.arange(b, min(b + 200, S.test0)) for b in range(0, S.test0, 200)]
        self.now = int(self.grid.T[0])
        self.u, self.v = torch.tensor([p[0] for p in pairs]), torch.tensor([p[1] for p in pairs])

    def scores(self, model, drop):
        """Link score of each pair from the model deployed without the events ``drop``."""
        S = self.S
        memory = RetroactiveTGNMemory.from_trained(model.memory, self.table)
        for batch in self.batches:
            memory.apply(batch[~drop[batch]])
        store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, model.cfg.n_neighbors)
        store.rebuild_from((torch.arange(S.num_events) < S.test0) & ~drop)
        return score_pairs(model, memory, store, self.table, self.u, self.v, self.now).numpy()


def fit(shadow_scores, inside, n_pairs):
    """IN and OUT means of the shadow scores for each pair, and the pooled standard deviations."""
    n_in, n_out = inside.sum(0), (~inside).sum(0)
    mu_in = np.where(inside, shadow_scores, 0).sum(0) / np.maximum(n_in, 1)
    mu_out = np.where(~inside, shadow_scores, 0).sum(0) / np.maximum(n_out, 1)
    sd_in = np.sqrt(np.sum(np.where(inside, (shadow_scores - mu_in) ** 2, 0)) / max(int(n_in.sum()) - n_pairs, 1)) + 1e-6
    sd_out = np.sqrt(np.sum(np.where(~inside, (shadow_scores - mu_out) ** 2, 0)) / max(int(n_out.sum()) - n_pairs, 1)) + 1e-6
    return mu_in, mu_out, sd_in, sd_out


def main():
    """Train a single shadow model (--train J), or use all of them to attack the target (--attack)."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    S = load(args.data)
    _, A, B, pair_events = training_pairs(S, args.K, 0.0, np.random.default_rng(args.seed))
    P = A + B
    in_a, in_b = mask_of(S, A, pair_events), mask_of(S, B, pair_events)
    tag = f"tgn_{args.data}_s{args.seed}_trdel" + ("_nemb" if args.node_emb else "")
    member = np.r_[np.ones(len(A)), np.zeros(len(B))]                     # target: trained on A, never saw B

    def shadow_in(j):
        """IN_j, a random half of P that depends only on j."""
        return np.random.default_rng(10_000 + 97 * args.seed + j).random(len(P)) < 0.5

    if args.train is not None:
        j = args.train
        keep = shadow_in(j)
        left_out = mask_of(S, [p for p, k in zip(P, keep) if not k], pair_events)
        checkpoint = paths.CKPT / f"{tag}_shadow{j}.pt"
        if checkpoint.exists():
            print(f"{checkpoint.name} exists")
            return
        train_tgn(S.subset(~left_out, f"shadow {j}"), TGNConfig(node_emb=args.node_emb), epochs=args.epochs, seed=1000 + j,
                  threads=args.threads, ckpt_path=checkpoint, log=lambda message: print(message, flush=True),
                  meta=dict(tag=f"{tag}_shadow{j}", n_in=int(keep.sum())))
        print(f"[{time.time() - started:.0f}s] shadow {j}: trained with {int(keep.sum())} of {len(P)} pairs", flush=True)
        return
    assert args.attack, "use --train J or --attack"

    deployment = Deployment(S, P)
    every_pair = in_a | in_b
    after_deletion, without_deletion, inside = [], [], []
    for j in range(args.shadows):
        checkpoint = paths.CKPT / f"{tag}_shadow{j}.pt"
        assert checkpoint.exists(), f"missing {checkpoint.name}: run with --train {j} first"
        shadow, keep = load_checkpoint(checkpoint), shadow_in(j)
        after_deletion.append(deployment.scores(shadow, every_pair))
        inside.append(keep)
        # positive control: the same shadow deployed WITHOUT any deletion (its memory and store keep its IN pairs)
        without_deletion.append(deployment.scores(shadow, mask_of(S, [p for p, k in zip(P, keep) if not k], pair_events)))
    after_deletion, without_deletion, inside = np.array(after_deletion), np.array(without_deletion), np.array(inside)
    print(f"[{time.time() - started:.0f}s] {args.shadows} shadows scored; each pair IN in {inside.sum(0).min()}-"
          f"{inside.sum(0).max()} of them", flush=True)
    full, retrain = load_checkpoint(paths.CKPT / f"{tag}_full.pt"), load_checkpoint(paths.CKPT / f"{tag}_retrain.pt")
    targets = {"memory": deployment.scores(full, every_pair), "retrain": deployment.scores(retrain, every_pair),
               "none": deployment.scores(full, in_b)}
    tested = (inside.sum(0) > 0) & ((~inside).sum(0) > 0)
    bootstrap = np.random.default_rng(0)

    def auc_ci(statistic):
        """AUC of A against B, with its 95% bootstrap interval (500 resamples)."""
        value = roc_auc_score(member[tested], statistic[tested])
        resampled, index = [], np.flatnonzero(tested)
        for _ in range(500):
            b = bootstrap.choice(index, index.size)
            if member[b].min() != member[b].max():
                resampled.append(roc_auc_score(member[b], statistic[b]))
        return dict(auc=float(value), lo=float(np.percentile(resampled, 2.5)), hi=float(np.percentile(resampled, 97.5)))

    def tpr_at(statistic, fpr):
        """True-positive rate at the false-positive rate ``fpr``."""
        s, y = statistic[tested], member[tested]
        return float((s[y == 1] > np.quantile(s[y == 0], 1 - fpr)).mean())

    results = {}
    fits = {"deployed after deletion": fit(after_deletion, inside, len(P)),
            "deployed without deletion": fit(without_deletion, inside, len(P))}
    sd_in, sd_out = fits["deployed after deletion"][2:]
    for name, s, deployed in (("memory", targets["memory"], "deployed after deletion"),
                              ("retrain", targets["retrain"], "deployed after deletion"),
                              ("none", targets["none"], "deployed after deletion"),
                              ("none_matched", targets["none"], "deployed without deletion")):
        mu_in, mu_out, s_in, s_out = fits[deployed]
        online = -(s - mu_in) ** 2 / (2 * s_in ** 2) + (s - mu_out) ** 2 / (2 * s_out ** 2) - np.log(s_in / s_out)
        offline = (s - mu_out) / s_out                                   # members score above the OUT mean
        results[name] = dict(lira=auc_ci(online), lira_offline=auc_ci(offline), score=auc_ci(s), shadows_deployed=deployed,
                             tpr1=tpr_at(online, 0.01), tpr5=tpr_at(online, 0.05))
        r = results[name]
        print(f"{name:>12s}: LiRA {r['lira']['auc']:.3f} [{r['lira']['lo']:.3f}, {r['lira']['hi']:.3f}]  offline "
              f"{r['lira_offline']['auc']:.3f}  score alone {r['score']['auc']:.3f}  TPR@1% {r['tpr1']:.3f}  (shadows {deployed})",
              flush=True)
    # a check on the shadows themselves (leave one shadow out): how well LiRA tells IN from OUT for a model with known
    # labels, deployed after the deletion (weights only) and without it (weights, memory and store)
    for key, shadow_scores in (("shadow_leave_one_out", after_deletion), ("shadow_leave_one_out_without_deletion", without_deletion)):
        _, _, s_in, s_out = fit(shadow_scores, inside, len(P))
        aucs = []
        for j in range(min(args.shadows, 8)):
            others = np.ones(args.shadows, dtype=bool)
            others[j] = False
            n_in, n_out = inside[others].sum(0), (~inside[others]).sum(0)
            mu_in = np.where(inside[others], shadow_scores[others], 0).sum(0) / np.maximum(n_in, 1)
            mu_out = np.where(~inside[others], shadow_scores[others], 0).sum(0) / np.maximum(n_out, 1)
            x = shadow_scores[j]
            lam = -(x - mu_in) ** 2 / (2 * s_in ** 2) + (x - mu_out) ** 2 / (2 * s_out ** 2)
            good = (n_in > 0) & (n_out > 0)
            aucs.append(float(roc_auc_score(inside[j][good], lam[good])))
        results[key] = dict(mean=float(np.mean(aucs)), all=aucs)
        print(f"{key}: LiRA AUC (IN vs OUT) {np.mean(aucs):.3f}", flush=True)
    out = Path(args.out) if args.out else \
        paths.RESULTS / "shadow_weights" / f"shadow_weights_{args.data}_s{args.seed}{'_nemb' if args.node_emb else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(config=vars(args), pairs_A=len(A), pairs_B=len(B), shadows=args.shadows, sd_in=float(sd_in),
                   sd_out=float(sd_out), methods=results, wall_sec=time.time() - started), open(out, "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
