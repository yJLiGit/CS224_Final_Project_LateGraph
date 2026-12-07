"""The DyRep-style memory: test MRR, exactness and cone size of repair, and the deletion leak (measured with a LiRA
attack).

  python scripts/run_dyrep.py --data wikipedia --model dyrep_wikipedia_s0 --seed 0

Parts, all written to results/dyrep/<model>.json:
  mrr        test MRR in time order (100 random negatives), as for the TGN models
  exactness  random single insertions and deletions in a 100-step window missing 5% of its events: exact repair
             against rollback plus full replay (largest difference, recomputed updates, wall-clock time)
  deletion   the A/B design of run_deletion.py in the middle of the test period: no deletion, log-only deletion and
             exact repair; the AUC of the link score and of a memory probe, and the attack of run_lira.py with
             counterfactual shadows
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lategraph import paths                                         # noqa: E402
from lategraph.data import BatchGrid, load                          # noqa: E402
from lategraph.dyrep import RetroactiveDyRepMemory, load_dyrep      # noqa: E402
from lategraph.memory import EventTable                             # noqa: E402
from run_lira import likelihood_ratio                               # noqa: E402


def auc(a, b):
    """ROC AUC of the scores a (members) against the scores b (non-members)."""
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


@torch.no_grad()
def scores(model, memory: RetroactiveDyRepMemory, store, table, u, v):
    """DyRep link scores of the pairs (u, v), computed from ``memory`` and the neighbour store."""
    n_id = torch.cat([u, v]).unique()
    all_id, edge_index, e_id = store(n_id)
    position = torch.empty(memory.N, dtype=torch.long)
    position[all_id] = torch.arange(all_id.numel())
    z = model.embed(memory.memory[all_id], memory.last_update[all_id], edge_index, table.t[e_id], table.msg[e_id])
    return model.score(z[position[u]], z[position[v]])


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="DyRep: test MRR, exactness of repair and the deletion leak.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trials", type=int, default=300)
    p.add_argument("--K", type=int, default=1000)
    p.add_argument("--shadows", type=int, default=16)
    p.add_argument("--threads", type=int, default=2)
    return p.parse_args()


def test_mrr(model, base0, table, S, step_events, seed):
    """Test MRR in time order against 100 random negatives per query."""
    negatives = torch.Generator().manual_seed(1234 + seed)
    memory = base0.clone()
    rr, n_items = [], S.dst_max - S.dst_min + 1
    for events in step_events:
        if events.numel():
            q_src, q_dst = S.src[events], S.dst[events]
            negative = (q_dst.view(-1, 1) - S.dst_min + torch.randint(1, n_items, (q_dst.numel(), 100),
                                                                     generator=negatives)) % n_items + S.dst_min
            both = scores(model, memory, memory.store, table, torch.cat([q_src, q_src.repeat_interleave(100)]),
                          torch.cat([q_dst, negative.reshape(-1)]))
            positive, others = both[:q_dst.numel()], both[q_dst.numel():].view(q_dst.numel(), -1)
            rr.append((1.0 / (1 + (others > positive.view(-1, 1)).sum(1) + 0.5 * (others == positive.view(-1, 1)).sum(1))).numpy())
        memory.advance(events)
    return float(np.concatenate(rr).mean())


def exactness(base0, S, test, step, step_events, trials, rng):
    """Single insertions and deletions in a 100-step window missing 5% of its events: exact repair against replay."""
    W = min(100, len(step_events))
    window = test[step[test] < W]
    missing = torch.zeros(S.num_events, dtype=torch.bool)
    missing[window[torch.from_numpy(rng.random(window.numel()) < 0.05)]] = True
    base = base0.clone()
    for events in step_events[:W]:
        base.advance(events[~missing[events]])
    work = base.clone()
    present, absent = window[~missing[window]].numpy(), window[missing[window]].numpy()
    empty = torch.empty(0, dtype=torch.long)
    rows = []
    for i in range(trials):
        insert = torch.tensor([int(rng.choice(absent))]) if i % 2 else empty
        delete = empty if i % 2 else torch.tensor([int(rng.choice(present))])
        work.copy_state_from(base)
        work.edit(insert=insert, delete=delete)
        t0 = time.perf_counter()
        exact = work.repair("exact")
        exact_sec, repaired = time.perf_counter() - t0, work.memory.clone()
        work.copy_state_from(base)
        work.edit(insert=insert, delete=delete)
        t0 = time.perf_counter()
        replay = work.repair("replay")
        replay_sec = time.perf_counter() - t0
        rows.append(dict(diff=float((repaired - work.memory).abs().max()), cone=exact.recomputed, window=replay.recomputed,
                         frac=exact.recomputed / max(replay.recomputed, 1), exact_sec=exact_sec, replay_sec=replay_sec,
                         back=exact.steps))
    return dict(trials=len(rows), max_abs_diff=max(r["diff"] for r in rows),
                cone_frac_median=float(np.median([r["frac"] for r in rows])),
                cone_frac_mean=float(np.mean([r["frac"] for r in rows])),
                cone_zero_frac=float(np.mean([r["cone"] == 0 for r in rows])),
                speedup_median=float(np.median([r["replay_sec"] / max(r["exact_sec"], 1e-9) for r in rows])))


class Leak:
    """The A/B pairs of run_deletion.py in the middle of the test period, and the worlds used by the attacks."""

    def __init__(self, model, base0, table, S, step, step_events, K, seed):
        self.model, self.base0, self.table, self.S, self.step_events = model, base0, table, S, step_events
        self.jdel = len(step_events) // 2
        src, dst = S.src.numpy(), S.dst.numpy()
        pre_end = int((step >= 0).logical_and(step < self.jdel).nonzero().max()) + 1
        history_pairs = set(zip(src[:S.test0].tolist(), dst[:S.test0].tolist()))
        pair_events = {}
        for e in range(S.test0, pre_end):
            pair_events.setdefault((int(src[e]), int(dst[e])), []).append(e)
        user_events = np.bincount(src[:pre_end], minlength=S.num_nodes)
        candidates = [p for p, events in pair_events.items()
                      if p not in history_pairs and user_events[p[0]] - len(events) >= 3]
        order = np.random.default_rng(seed).permutation(len(candidates))[: 2 * min(K, len(candidates) // 2)]
        self.A, self.B = [candidates[i] for i in order[0::2]], [candidates[i] for i in order[1::2]]
        self.pairs = self.A + self.B
        self.pair_events = [torch.tensor(pair_events[p], dtype=torch.long) for p in self.pairs]
        self.u, self.v = torch.tensor([p[0] for p in self.pairs]), torch.tensor([p[1] for p in self.pairs])
        self.y = np.r_[np.ones(len(self.A)), np.zeros(len(self.B))]

    def state(self, observed):
        """Memory at the request when only the pairs in ``observed`` were observed, plus the events of those pairs to
        delete."""
        hidden = torch.zeros(self.S.num_events, dtype=torch.bool)
        for i in np.flatnonzero(~observed):
            hidden[self.pair_events[i]] = True
        memory = self.base0.clone()
        for events in self.step_events[:self.jdel]:
            memory.advance(events[~hidden[events]])
        deleted = torch.sort(torch.cat([self.pair_events[i] for i in np.flatnonzero(observed)])).values if observed.any() \
            else torch.empty(0, dtype=torch.long)
        return memory, deleted

    @staticmethod
    def delete_with(method, memory, deleted):
        """Copy of the memory and of its neighbour store after a deletion by none, store (log-only) or exact repair."""
        copy = memory.clone()
        store = copy.store.clone()
        if method in ("store", "exact"):
            store.remove(deleted)
        if method == "exact":
            copy.edit(delete=deleted)
            copy.repair("exact")
            store = copy.store
        return copy, store

    def features(self, memory, store):
        """Link scores and memory cosines of all pairs, plus the features of the probe."""
        score = scores(self.model, memory, store, self.table, self.u, self.v).numpy()
        su, sv = memory.memory[self.u], memory.memory[self.v]
        cosine = torch.nn.functional.cosine_similarity(su, sv, dim=1, eps=1e-12)
        F = torch.cat([su * sv, (su - sv).abs(), cosine.view(-1, 1), su.norm(dim=1, keepdim=True),
                       sv.norm(dim=1, keepdim=True)], 1)
        return score, cosine.numpy(), np.c_[F.numpy(), score]


def deletion_leak(leak, shadows, seed):
    """Run the attacks: link score and probe on the target, plus the likelihood-ratio test using shadow worlds."""
    y = leak.y
    memory, deleted = leak.state(np.r_[np.ones(len(leak.A), bool), np.zeros(len(leak.B), bool)])
    target, results = {}, {}
    for method in ("none", "store", "exact"):
        score, cosine, X = leak.features(*leak.delete_with(method, memory, deleted))
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        p = cross_val_predict(probe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        results[method] = dict(logit=auc(score[y == 1], score[y == 0]), probe=float(roc_auc_score(y, p)))
        target[method] = np.stack([score, cosine])
    rng = np.random.default_rng(1000 + seed)
    inside = np.zeros((shadows, len(leak.pairs)), bool)
    shadow_stats = {m: np.zeros((shadows, 2, len(leak.pairs))) for m in ("store", "exact")}
    for r in range(shadows):
        inside[r] = rng.random(len(leak.pairs)) < 0.5
        memory_r, deleted_r = leak.state(inside[r])
        for method in ("store", "exact"):
            score, cosine, _ = leak.features(*leak.delete_with(method, memory_r, deleted_r))
            shadow_stats[method][r] = np.stack([score, cosine])
    good = (inside.sum(0) > 0) & ((~inside).sum(0) > 0)
    for method in ("store", "exact"):
        for f, name in enumerate(("logit", "cosine")):
            lam = likelihood_ratio(shadow_stats[method][:, f, :], inside, target[method][f])[0]
            results[method][f"lira_{name}"] = auc(lam[good & (y == 1)], lam[good & (y == 0)])
    return results


def main():
    """Run all three parts and write results/dyrep/<model>.json."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    S = load(args.data)
    model = load_dyrep(paths.CKPT / f"{args.model}.pt")
    grid = BatchGrid(S.t, S.test0, 200)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    rng = np.random.default_rng(args.seed)
    base0 = RetroactiveDyRepMemory(model, table, S.test0)
    out = dict(config=vars(args), val_ap=model.meta.get("best_val_ap"))
    step_events = [test[step[test] == j] for j in range(grid.J)]
    out["mrr"] = test_mrr(model, base0, table, S, step_events, args.seed)
    print(f"[{time.time() - started:.0f}s] {args.model}: val AP {out['val_ap']:.4f}, test MRR {out['mrr']:.4f}", flush=True)
    out["exactness"] = e = exactness(base0, S, test, step, step_events, args.trials, rng)
    print(f"[{time.time() - started:.0f}s] exactness: {e['trials']} trials, max |exact - replay| {e['max_abs_diff']:.2e}, "
          f"median cone {100 * e['cone_frac_median']:.2f}% of the window (mean {100 * e['cone_frac_mean']:.1f}%), no effect in "
          f"{100 * e['cone_zero_frac']:.0f}%", flush=True)
    leak = Leak(model, base0, table, S, step, step_events, args.K, args.seed)
    results = deletion_leak(leak, args.shadows, args.seed)
    out["deletion"] = dict(pairs_A=len(leak.A), pairs_B=len(leak.B), shadows=args.shadows, methods=results)
    for method, r in results.items():
        print(f"  {method:>6}: logit {r['logit']:.3f} probe {r['probe']:.3f}"
              + (f" LiRA logit {r['lira_logit']:.3f} cosine {r['lira_cosine']:.3f}" if "lira_logit" in r else ""), flush=True)
    out["wall_sec"] = time.time() - started
    folder = paths.RESULTS / "dyrep"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{args.model}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
