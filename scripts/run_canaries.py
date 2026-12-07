"""An audit of the weights with a positive control: canary interactions repeated during training (Jagielski et al. 2020;
Steinke et al. 2023).

  python scripts/run_canaries.py --data wikipedia --train J          # train model J (J = -1 is the target), one job each
  python scripts/run_canaries.py --data wikipedia --attack           # after the target and all shadows exist

C synthetic interactions (canaries) are added to the training period. Each is a pair (u, v) of an existing user and
an item that user never meets, repeated r times (r from --reps, with the same number of canaries for each r) at
random training times, with the features of random events of u. The target is trained on a random half of the
canaries (the members), and each shadow j on its own random half. Every model is then deployed as if all canaries had
been deleted exactly (memory and neighbour store built from the history without any canary event), and each canary
pair is scored at the first test step. LiRA (Gaussians per pair, pooled variances) then asks, from the scores alone,
whether the weights remember a canary. The positive control deploys the same models without the deletion (memory and
store keep each model's own canaries). Writes results/canaries/canaries_<data>_s<seed>[<suffix>][_nemb].json, with
the AUC and the TPR at 1% and 0.1% FPR for each repetition count.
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
from lategraph import paths                                              # noqa: E402
from lategraph.data import EventStream, load                             # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory            # noqa: E402
from lategraph.model import TGNConfig, load_checkpoint                   # noqa: E402
from lategraph.neighbors import TimeOrderedNeighborStore                 # noqa: E402
from lategraph.stream import score_pairs                                 # noqa: E402
from lategraph.train import train_tgn                                    # noqa: E402


def with_canaries(S, n_per_rep, reps, seed):
    """The stream with all canary events added (sorted into the training period), the canary id of each event (-1 for
    a real event), and the canaries as (user, item, repetitions)."""
    rng = np.random.default_rng(seed)
    src, dst, t = S.src.numpy(), S.dst.numpy(), S.t.numpy()
    val_start = int(t[S.val0])
    met = set(zip(src.tolist(), dst.tolist()))
    users = np.unique(src[:S.val0])
    users = users[np.bincount(src[:S.val0], minlength=S.num_nodes)[users] >= 3]
    first_time = {}
    for e in range(S.val0):
        first_time.setdefault(int(src[e]), int(t[e]))
    canaries, ev_u, ev_v, ev_t, ev_like, ev_id = [], [], [], [], [], []
    for r in reps:
        made = 0
        while made < n_per_rep:
            u, v = int(rng.choice(users)), int(rng.integers(S.dst_min, S.dst_max + 1))
            if (u, v) in met or any((u, v) == (a, b) for a, b, _ in canaries):
                continue
            canary = len(canaries)
            canaries.append((u, v, r))
            made += 1
            own = np.flatnonzero(src[:S.val0] == u)
            for _ in range(r):                                # random training times, features taken from u's events
                ev_u.append(u)
                ev_v.append(v)
                ev_t.append(int(rng.integers(first_time[u], val_start)))
                ev_like.append(int(rng.choice(own)))
                ev_id.append(canary)
    all_src, all_dst, all_t = np.r_[src, np.array(ev_u)], np.r_[dst, np.array(ev_v)], np.r_[t, np.array(ev_t)]
    all_id = np.r_[np.full(S.num_events, -1), np.array(ev_id)]
    all_msg = torch.cat([S.msg, S.msg[torch.tensor(ev_like)]])
    n_added = len(ev_u)
    order = np.lexsort((np.r_[np.arange(S.num_events), np.arange(n_added) + S.num_events], all_t))  # time; real on ties
    stream = EventStream(S.name + "+canaries", torch.from_numpy(all_src[order]).long(), torch.from_numpy(all_dst[order]).long(),
                         torch.from_numpy(all_t[order]).long(), all_msg[torch.from_numpy(order)], S.num_nodes, S.dst_min,
                         S.dst_max, S.val0 + n_added, S.test0 + n_added, None, dict(S.extra))
    return stream, torch.from_numpy(all_id[order]).long(), canaries


def member_mask(n, j, seed):
    """The n canaries that model j trains with (j = -1 is the target)."""
    return np.random.default_rng(50_000 + 97 * seed + j + 1).random(n) < 0.5


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="A weight audit with canaries repeated in training.")
    p.add_argument("--data", default="wikipedia")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--per_rep", type=int, default=100)
    p.add_argument("--reps", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--shadows", type=int, default=32)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--train", type=int, default=None, help="train model J (-1: the target) and exit")
    p.add_argument("--attack", action="store_true")
    p.add_argument("--node_emb", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--suffix", default="", help="appended to the model and result names (e.g. _dose for another canary set)")
    return p.parse_args()


def lira_statistic(inside, shadow, target, C):
    """Gaussian LiRA per canary with pooled variances; returns Lambda and the canaries that have both IN and OUT
    shadows."""
    n_in, n_out = inside.sum(0), (~inside).sum(0)
    mu_in = np.where(inside, shadow, 0).sum(0) / np.maximum(n_in, 1)
    mu_out = np.where(~inside, shadow, 0).sum(0) / np.maximum(n_out, 1)
    var_in = np.sum(np.where(inside, (shadow - mu_in) ** 2, 0)) / max(int(n_in.sum()) - C, 1) + 1e-12
    var_out = np.sum(np.where(~inside, (shadow - mu_out) ** 2, 0)) / max(int(n_out.sum()) - C, 1) + 1e-12
    lam = -(target - mu_in) ** 2 / (2 * var_in) + (target - mu_out) ** 2 / (2 * var_out) - 0.5 * np.log(var_in / var_out)
    return lam, (n_in > 0) & (n_out > 0)


class Deployment:
    """Models deployed at the first test step: memory and neighbour store after the history with some events left
    out."""

    def __init__(self, S2, canaries):
        self.S2 = S2
        step = torch.full((S2.num_events,), -1, dtype=torch.long)
        step[:S2.test0] = torch.arange(S2.test0) // 200 - (S2.test0 + 199) // 200
        self.table = EventTable(S2.src, S2.dst, S2.t, S2.msg, step)
        self.batches = [torch.arange(b, min(b + 200, S2.test0)) for b in range(0, S2.test0, 200)]
        self.now = int(S2.t[S2.test0])
        self.u, self.v = torch.tensor([c[0] for c in canaries]), torch.tensor([c[1] for c in canaries])
        self.history = torch.arange(S2.num_events) < S2.test0

    def scores(self, model, drop):
        """Link score of every canary pair from the model deployed without the events ``drop``."""
        S2 = self.S2
        memory = RetroactiveTGNMemory.from_trained(model.memory, self.table)
        for batch in self.batches:
            memory.apply(batch[~drop[batch]])
        store = TimeOrderedNeighborStore(S2.src, S2.dst, S2.t, S2.num_nodes, model.cfg.n_neighbors)
        store.rebuild_from(self.history & ~drop)
        return score_pairs(model, memory, store, self.table, self.u, self.v, self.now).numpy()


def attack(args, S2, canary_id, canaries, checkpoint, started):
    """Score the target and all shadows, run the audit (the target against the shadows, and then each model in turn
    as the target), and write the record."""
    C = len(canaries)
    deployment = Deployment(S2, canaries)
    reps = np.array([c[2] for c in canaries])
    every_canary = canary_id >= 0
    others_dropped = lambda members: every_canary & ~torch.from_numpy(members)[canary_id.clamp(min=0)]
    inside, shadow_deleted, shadow_kept = [], [], []
    for j in range(args.shadows):
        assert checkpoint(j).exists(), f"missing {checkpoint(j).name}"
        shadow, members = load_checkpoint(checkpoint(j)), member_mask(C, j, args.seed)
        inside.append(members)
        shadow_deleted.append(deployment.scores(shadow, every_canary))
        shadow_kept.append(deployment.scores(shadow, others_dropped(members)))
    inside, shadow_deleted, shadow_kept = np.array(inside), np.array(shadow_deleted), np.array(shadow_kept)
    target, member = load_checkpoint(checkpoint(-1)), member_mask(C, -1, args.seed)
    target_deleted, target_kept = deployment.scores(target, every_canary), deployment.scores(target, others_dropped(member))
    print(f"[{time.time() - started:.0f}s] {args.shadows} shadows and the target scored", flush=True)
    rng = np.random.default_rng(0)

    def summary(statistic, tested, chosen):
        """AUC (with a 95% bootstrap interval) and TPR at 1% and 0.1% FPR of the target's members against all others."""
        y, x = member[tested & chosen], statistic[tested & chosen]
        if y.min() == y.max():
            return None
        resampled = []
        for _ in range(500):
            i = rng.integers(0, y.size, y.size)
            if y[i].min() != y[i].max():
                resampled.append(roc_auc_score(y[i], x[i]))
        out = dict(n=int(y.size), auc=float(roc_auc_score(y, x)), lo=float(np.percentile(resampled, 2.5)),
                   hi=float(np.percentile(resampled, 97.5)))
        for fpr, name in ((0.01, "tpr1"), (0.001, "tpr01")):
            out[name] = float((x[y == 1] > np.quantile(x[y == 0], 1 - fpr)).mean())
        return out

    results = {}
    everyone = np.ones(C, bool)
    for name, shadow, target_scores in (("after_deletion", shadow_deleted, target_deleted),
                                        ("without_deletion", shadow_kept, target_kept)):
        lam, tested = lira_statistic(inside, shadow, target_scores, C)
        results[name] = {"all": summary(lam, tested, everyone), "score_alone": summary(target_scores, tested, everyone)}
        for r in args.reps:
            results[name][f"r{r}"] = summary(lam, tested, reps == r)
        print(f"{name:>18s}: LiRA AUC " + ", ".join(f"r={r}: {results[name][f'r{r}']['auc']:.3f} "
                                                   f"[{results[name][f'r{r}']['lo']:.2f}, {results[name][f'r{r}']['hi']:.2f}]"
                                                   for r in args.reps if results[name][f"r{r}"]), flush=True)
    # each model in turn is the target and the others its shadows: an interval over targets, not only over canaries
    all_inside = np.vstack([inside, member[None]])
    all_deleted, all_kept = np.vstack([shadow_deleted, target_deleted[None]]), np.vstack([shadow_kept, target_kept[None]])
    groups = [("all", everyone)] + [(f"r{r}", reps == r) for r in args.reps]
    every_target = {}
    for name, scores in (("after_deletion", all_deleted), ("without_deletion", all_kept)):
        aucs, lams = {k: [] for k, _ in groups}, {k: [] for k, _ in groups}
        for j in range(all_inside.shape[0]):
            rest = np.arange(all_inside.shape[0]) != j
            lam, tested = lira_statistic(all_inside[rest], scores[rest], scores[j], C)
            for k, chosen in groups:
                y, x = all_inside[j][tested & chosen], lam[tested & chosen]
                if y.min() != y.max():
                    aucs[k].append(float(roc_auc_score(y, x)))
                    lams[k].append((y.astype(bool), x))
        every_target[name] = {k: dict(n_targets=len(v), mean=float(np.mean(v)), median=float(np.median(v)),
                                      lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)),
                                      above_0_6=float(np.mean(np.array(v) > 0.6)), aucs=v) for k, v in aucs.items() if v}
        # mean over the targets: a bootstrap interval (resampling the targets), a permutation null (shuffling the member
        # labels within each target), and TPR at low FPR with all targets' scores pooled (one threshold from the scores
        # of all non-members)
        for k, _ in groups:
            if k not in every_target[name]:
                continue
            record = every_target[name][k]
            v = np.array(record["aucs"])
            resampled = [rng.choice(v, v.size).mean() for _ in range(2000)]
            record.update(mean_lo=float(np.percentile(resampled, 2.5)), mean_hi=float(np.percentile(resampled, 97.5)))
            positive = np.concatenate([x[y] for y, x in lams[k]])
            negative = np.concatenate([x[~y] for y, x in lams[k]])
            for fpr, field in ((0.01, "pooled_tpr1"), (0.001, "pooled_tpr01")):
                record[field] = float((positive > np.quantile(negative, 1 - fpr)).mean())
            record.update(pooled_members=int(positive.size), pooled_nonmembers=int(negative.size),
                          pooled_auc=float(roc_auc_score(np.r_[np.ones(positive.size), np.zeros(negative.size)],
                                                         np.r_[positive, negative])))
            permuted = [np.mean([roc_auc_score(rng.permutation(y), x) for y, x in lams[k]]) for _ in range(200)]
            record.update(perm_null_mean_hi=float(np.percentile(permuted, 97.5)),
                          perm_p=float((1 + np.sum(np.array(permuted) >= v.mean())) / (1 + len(permuted))))
        a = every_target[name]["all"]
        print(f"{name:>18s}, every model as the target: mean AUC {a['mean']:.3f} [{a['lo']:.2f}, {a['hi']:.2f}] over "
              f"{a['n_targets']} targets", flush=True)
    folder = paths.RESULTS / "canaries"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"canaries_{args.data}_s{args.seed}{args.suffix}{'_nemb' if args.node_emb else ''}.json"
    np.savez_compressed(str(out).replace(".json", "_scores.npz"), members=all_inside, after_deletion=all_deleted,
                        without_deletion=all_kept, reps=reps)
    json.dump(dict(config=vars(args), canaries=C, members=int(member.sum()), methods=results, loo=every_target,
                   wall_sec=time.time() - started), open(out, "w"), indent=1)
    print(f"wrote {out}")


def main():
    """Train a single model (--train J) or run the audit (--attack)."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    S2, canary_id, canaries = with_canaries(load(args.data), args.per_rep, args.reps, args.seed)
    tag = f"tgn_{args.data}_s{args.seed}_canary{args.suffix}" + ("_nemb" if args.node_emb else "")
    checkpoint = lambda j: paths.CKPT / (f"{tag}_target.pt" if j < 0 else f"{tag}_shadow{j}.pt")
    if args.train is not None:
        j = args.train
        if checkpoint(j).exists():
            print(f"{checkpoint(j).name} exists")
            return
        members = member_mask(len(canaries), j, args.seed)
        drop = (canary_id >= 0) & ~torch.from_numpy(members)[canary_id.clamp(min=0)]
        train_tgn(S2.subset(~drop, f"canaries {j}"), TGNConfig(node_emb=args.node_emb), epochs=args.epochs,
                  seed=(args.seed if j < 0 else 2000 + j), threads=args.threads, ckpt_path=checkpoint(j),
                  log=lambda message: print(message, flush=True), meta=dict(tag=checkpoint(j).stem, members=int(members.sum())))
        print(f"[{time.time() - started:.0f}s] model {j}: trained with {int(members.sum())} of {len(canaries)} canaries",
              flush=True)
        return
    assert args.attack, "use --train J or --attack"
    attack(args, S2, canary_id, canaries, checkpoint, started)


if __name__ == "__main__":
    main()
