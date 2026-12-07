"""Once a deletion request has been served, can the memory of the deployed TGN still reveal the deleted interactions?

Design (A/B pairs). Among the user-item pairs that interact for the first time in the test period, one half (A) is
observed and then deleted at the request step, and the other half (B) is never observed (their events are removed from
the stream of every method). After an exact deletion both A and B are "never observed", so no attack can separate them
(AUC = 0.5). The weights were trained before the test period and saw neither A nor B, so whatever an attacker finds must
come from the memory.

Methods at the request step: none, store (deletion from the log and the neighbour store only), reset (store plus zeroing
the memories of the endpoints), restart and restart_cone (a learned restart of the endpoints, or of every node that
exact repair would change), exact (repair of the cone), replay, eps:<x>, khop:<K>. Attacks: logit (the model's own link
score), rank (the rank of v among all items for u), and probe (logistic regression on memory features [s_u*s_v,
|s_u-s_v|, cos, norms, logit], with 5-fold cross-validation), measured 0, 5, 20 and 50 steps after the request while the
stream continues.

  python scripts/run_deletion.py --data wikipedia --model tgn_wikipedia_s0 --seed 0

Writes results/deletion/deletion_<model>_p<seed>.json and the logit scores at the request (_scores.npz).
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
from lategraph import paths                                                       # noqa: E402
from lategraph.data import BatchGrid, load                                        # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory, khop_mask_for      # noqa: E402
from lategraph.model import load_checkpoint                                       # noqa: E402
from lategraph.neighbors import TimeOrderedNeighborStore                          # noqa: E402
from lategraph.stream import score_pairs                                          # noqa: E402

METHODS = "none,store,reset,restart,restart_cone,exact,replay,eps:0.01,eps:0.05,eps:0.2,khop:1,khop:2"


def auc(a, b):
    """ROC AUC of the scores a (members) against the scores b (non-members)."""
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Membership attacks on the memory after a deletion request.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--bq", type=int, default=200)
    p.add_argument("--K", type=int, default=1000)
    p.add_argument("--jdel", type=float, default=0.5)
    p.add_argument("--after", default="0,5,20,50")
    p.add_argument("--methods", default=METHODS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default=None)
    p.add_argument("--no_rank", action="store_true", help="skip the rank attack (it scores every item; too slow on huge "
                   "graphs)")
    return p.parse_args()


def ab_pairs(S, step, jdel, K, rng):
    """Candidate pairs (new in the test period before the request, with a user who has at least 3 other events) and a
    random split into A (observed, then deleted) and B (never observed), with at most K pairs each. Returns
    (candidates, A, B, the events of every test-period pair before the request, the end of those events)."""
    src, dst = S.src.numpy(), S.dst.numpy()
    pre_end = int((step >= 0).logical_and(step < jdel).nonzero().max()) + 1
    history_pairs = set(zip(src[:S.test0].tolist(), dst[:S.test0].tolist()))
    pair_events = {}
    for e in range(S.test0, pre_end):
        pair_events.setdefault((int(src[e]), int(dst[e])), []).append(e)
    user_events = np.bincount(src[:pre_end], minlength=S.num_nodes)
    candidates = [p for p, events in pair_events.items() if p not in history_pairs and user_events[p[0]] - len(events) >= 3]
    order = rng.permutation(len(candidates))[: 2 * min(K, len(candidates) // 2)]
    return candidates, [candidates[i] for i in order[0::2]], [candidates[i] for i in order[1::2]], pair_events, pre_end


class Deletion:
    """The stream with group B hidden, the deployed memory at the request (with group A observed) and all deletion
    methods."""

    def __init__(self, args, started):
        self.args = args
        S = self.S = load(args.data)
        self.model = load_checkpoint(paths.CKPT / f"{args.model}.pt")
        self.grid = BatchGrid(S.t, S.test0, args.bq)
        self.J = self.grid.J
        self.step = torch.full((S.num_events,), -1, dtype=torch.long)
        test = torch.arange(S.test0, S.num_events)
        self.step[test] = self.grid.step_of_time(S.t[test])
        self.jdel = int(args.jdel * self.J)
        self.table = EventTable(S.src, S.dst, S.t, S.msg, self.step)
        self.candidates, self.A, self.B, pair_events, self.pre_end = ab_pairs(S, self.step, self.jdel, args.K,
                                                                               np.random.default_rng(args.seed))
        self.deleted = torch.tensor(sorted(e for p in self.A for e in pair_events[p]), dtype=torch.long)
        hidden = torch.zeros(S.num_events, dtype=torch.bool)
        hidden[torch.tensor(sorted(e for p in self.B for e in pair_events[p]), dtype=torch.long)] = True
        self.batches = [test[(self.step[test] == j) & ~hidden[test]] for j in range(self.J)]
        print(f"[{time.time() - started:.0f}s] {args.data}: {len(self.candidates)} candidate pairs; A {len(self.A)} pairs / "
              f"{self.deleted.numel()} events deleted, B {len(self.B)} never observed; request at step {self.jdel}/{self.J}",
              flush=True)
        # deployed memory up to the request (A observed, B never), journaled, plus the neighbour stores
        self.base = RetroactiveTGNMemory.from_trained(self.model.memory, self.table)
        self.base.warmup(0, S.test0)
        for k in range(self.jdel):
            self.base.advance(self.batches[k])
        self.normal_cost = self.base.normal_updates
        self.store_all = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, self.model.cfg.n_neighbors)
        keep = torch.zeros(S.num_events, dtype=torch.bool)
        keep[:self.pre_end] = True
        keep &= ~hidden
        self.store_all.rebuild_from(keep)
        self.store_deleted = self.store_all.clone()
        self.store_deleted.remove(self.deleted)
        self.k0 = int(self.step[self.deleted].min())
        self.window = torch.cat([self.batches[k] for k in range(self.k0, self.jdel)])
        self._restarter = None

    def restarter(self):
        """The model's learned restart network (scripts/train_restarter.py), loaded only once."""
        if self._restarter is None:
            from lategraph.restarter import Restarter
            self._restarter = Restarter(self.model.memory.memory_dim, self.S.msg_dim)
            self._restarter.load_state_dict(torch.load(paths.CKPT / f"{self.args.model}_restarter.pt"))
            self._restarter.eval()
        return self._restarter

    def apply(self, method):
        """Memory and neighbour store after deleting group A with ``method``, plus the cost and the time it took."""
        S, D, table = self.S, self.deleted, self.table
        memory = RetroactiveTGNMemory.from_trained(self.model.memory, table).copy_state_from(self.base)
        kind, _, arg = method.partition(":")
        started, cost, stats = time.perf_counter(), 0, None
        if kind == "none":
            store = self.store_all.clone()
        elif kind == "store":
            store = self.store_deleted.clone()
        elif kind == "reset":
            endpoints = torch.cat([S.src[D], S.dst[D]]).unique()
            memory.memory[endpoints] = 0
            memory.last_update[endpoints] = 0
            store = self.store_deleted.clone()
        elif kind in ("restart", "restart_cone"):        # TIGER-style restart learned from the corrected neighbour list
            restarter = self.restarter()
            if kind == "restart":
                nodes = torch.cat([S.src[D], S.dst[D]]).unique()
            else:                                         # all nodes that exact repair would change
                exact = RetroactiveTGNMemory.from_trained(self.model.memory, table).copy_state_from(self.base)
                exact.edit(delete=D)
                exact.repair("exact")
                nodes = ((exact.memory - self.base.memory).abs().amax(1) > 0).nonzero().view(-1)
            store = self.store_deleted.clone()
            with torch.no_grad():
                memory.memory[nodes] = restarter(nodes, memory.memory, store, table, int(self.grid.T[self.jdel]))
            newest = store.e_id[nodes, 0]                 # newest remaining event of each node (-1: none)
            memory.last_update[nodes] = torch.where(newest >= 0, table.t[newest.clamp(min=0)], torch.zeros_like(newest))
            cost = int(nodes.numel())
        else:
            memory.edit(delete=D)
            mask = None
            if kind == "khop":
                seeds = torch.cat([S.src[D], S.dst[D]]).unique()
                mask = khop_mask_for(table, seeds, self.window, int(arg), S.num_nodes)
            mode = {"exact": "exact", "replay": "replay", "eps": "eps", "khop": "khop"}[kind]
            stats = memory.repair(mode, eps=float(arg) if arg else 0.0, khop_mask=mask)
            cost = stats.recomputed
            store = self.store_deleted.clone()
        return dict(mem=memory, store=store, cost=cost, sec=time.perf_counter() - started,
                    skipped=stats.skipped if stats else 0, max_skip=stats.max_skipped_change if stats else 0.0)

    def features(self, memory, store, u, v, now):
        """Link scores of the pairs (u, v) and the features of the probe: [s_u*s_v, |s_u-s_v|, cos, norms, logit]."""
        score = score_pairs(self.model, memory, store, self.table, u, v, now).numpy()
        su, sv = memory.memory[u], memory.memory[v]
        cosine = torch.nn.functional.cosine_similarity(su, sv, dim=1, eps=1e-12)
        F = torch.cat([su * sv, (su - sv).abs(), cosine.view(-1, 1), su.norm(dim=1, keepdim=True),
                       sv.norm(dim=1, keepdim=True)], 1)
        return score, np.c_[F.numpy(), score]

    def rank_score(self, memory, store, u, v, now):
        """The negative of the number of items that score higher than v for u (fewer items above v: more likely a
        member)."""
        S = self.S
        items = torch.arange(S.dst_min, S.dst_max + 1)
        out = np.empty(len(u))
        for b in range(0, len(u), 100):
            uu, vv = u[b:b + 100], v[b:b + 100]
            scores = score_pairs(self.model, memory, store, self.table, uu.repeat_interleave(items.numel()),
                                 items.repeat(uu.numel()), now).view(len(uu), -1)
            true = scores.gather(1, (vv - S.dst_min).view(-1, 1))
            out[b:b + 100] = -(scores > true).sum(1).numpy()
        return out

    def attack(self, memory, store, next_seen, after):
        """The attacks at each --after step as the stream continues, the MRR of the queries in between, and the logit
        scores at the request (for the bootstrap)."""
        S, grid = self.S, self.grid
        uA, vA = torch.tensor([p[0] for p in self.A]), torch.tensor([p[1] for p in self.A])
        uB, vB = torch.tensor([p[0] for p in self.B]), torch.tensor([p[1] for p in self.B])
        attacks, rr, scores = {}, [], None
        negatives = torch.Generator().manual_seed(4321)       # identical MRR negatives for all methods
        for j in range(self.jdel, self.J):
            a = j - self.jdel
            if a in after:                                    # skip pairs that have been seen again by now
                okA = torch.tensor([next_seen.get(p, 10 ** 9) > j for p in self.A])
                okB = torch.tensor([next_seen.get(p, 10 ** 9) > j for p in self.B])
                now = int(grid.T[j])
                scoreA, FA = self.features(memory, store, uA[okA], vA[okA], now)
                scoreB, FB = self.features(memory, store, uB[okB], vB[okB], now)
                record = dict(nA=int(okA.sum()), nB=int(okB.sum()), logit=auc(scoreA, scoreB))
                if a == 0:
                    if not self.args.no_rank:
                        record["rank"] = auc(self.rank_score(memory, store, uA[okA], vA[okA], now),
                                             self.rank_score(memory, store, uB[okB], vB[okB], now))
                    scores = (scoreA, scoreB)
                X, y = np.r_[FA, FB], np.r_[np.ones(len(FA)), np.zeros(len(FB))]
                probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
                p = cross_val_predict(probe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                      method="predict_proba")[:, 1]
                record["probe"] = float(roc_auc_score(y, p))
                attacks[a] = record
            batch = self.batches[j]
            if batch.numel():
                q_src, q_dst = S.src[batch], S.dst[batch]
                n_items = S.dst_max - S.dst_min + 1
                negative = (q_dst.view(-1, 1) - S.dst_min + torch.randint(1, n_items, (q_dst.numel(), 100),
                                                                         generator=negatives)) % n_items + S.dst_min
                both = score_pairs(self.model, memory, store, self.table, torch.cat([q_src, q_src.repeat_interleave(100)]),
                                   torch.cat([q_dst, negative.reshape(-1)]), int(grid.T[j]))
                positive, others = both[:q_dst.numel()], both[q_dst.numel():].view(q_dst.numel(), -1)
                rr.append((1.0 / (1 + (others > positive.view(-1, 1)).sum(1)
                                  + 0.5 * (others == positive.view(-1, 1)).sum(1))).numpy())
                memory.advance(batch, journal=False)
                store.insert(batch)
            if a >= max(after):
                break
        return attacks, float(np.concatenate(rr).mean()), scores


def main():
    """Delete group A with each method, attack the deployed memory, and write the record."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    run = Deletion(args, started)
    S = run.S
    methods = args.methods.split(",")
    if not (paths.CKPT / f"{args.model}_restarter.pt").exists():
        methods = [m for m in methods if not m.startswith("restart")]
        print("  (no restarter checkpoint for this model: the restart methods are skipped)", flush=True)
    states = {m: run.apply(m) for m in methods}
    exact = states["exact"]["mem"]
    cone = ((run.base.memory - exact.memory).abs().amax(1) > 0).nonzero().view(-1)
    endpoints = torch.cat([S.src[run.deleted], S.dst[run.deleted]]).unique()
    print(f"[{time.time() - started:.0f}s] exact deletion changed {cone.numel()} of {S.num_nodes} memories "
          f"({endpoints.numel()} endpoints); cone cost {states['exact']['cost']} vs normal {run.normal_cost}", flush=True)
    src, dst = S.src.numpy(), S.dst.numpy()
    next_seen = {}                                     # first step where each pair is seen again
    for e in range(run.pre_end, S.num_events):
        next_seen.setdefault((int(src[e]), int(dst[e])), int(run.step[e]))
    after = [int(a) for a in args.after.split(",")]
    exact_memory = exact.memory.clone()                # exact memory at the request (exact itself keeps streaming)
    for state in states.values():                      # distance of each method's memory from the exact one
        memory = state["mem"].memory
        state["resid_cone"] = float((memory[cone] - exact_memory[cone]).norm() / (exact_memory[cone].norm() + 1e-12)) \
            if cone.numel() else 0.0
        state["resid_endpoints"] = float((memory[endpoints] - exact_memory[endpoints]).norm()
                                         / (exact_memory[endpoints].norm() + 1e-12))
    results, scores0 = {}, {}
    for m, state in states.items():
        result = dict(cost=state["cost"], cost_x_normal=state["cost"] / max(run.normal_cost, 1), sec=state["sec"],
                      skipped=state["skipped"], max_skipped_change=state["max_skip"], resid_cone=state["resid_cone"],
                      resid_endpoints=state["resid_endpoints"])
        attacks, result["mrr_after"], scores = run.attack(state["mem"], state["store"], next_seen, after)
        if scores is not None:
            scores0[m] = scores
        result["attacks"] = attacks
        results[m] = result
        print(f"{m:>9s}: cost x{result['cost_x_normal']:.2f} | resid cone {result['resid_cone']:.3f} | " +
              " ".join(f"+{a}: logit {v['logit']:.3f} probe {v['probe']:.3f}" + (f" rank {v['rank']:.3f}" if "rank" in v else "")
                       for a, v in attacks.items()) + f" | MRR after {result['mrr_after']:.4f}", flush=True)
    # paired bootstrap of AUC(method) - AUC(exact) for the logit attack at the request step
    bootstrap = np.random.default_rng(7)
    A0, B0 = scores0["exact"]
    for m, (A1, B1) in scores0.items():
        gaps = []
        for _ in range(1000):
            ia, ib = bootstrap.integers(0, len(A1), len(A1)), bootstrap.integers(0, len(B1), len(B1))
            gaps.append(auc(A1[ia], B1[ib]) - auc(A0[ia], B0[ib]))
        results[m]["logit_gap_vs_exact"] = [auc(A1, B1) - auc(A0, B0), float(np.quantile(gaps, .025)),
                                            float(np.quantile(gaps, .975))]
    summary = dict(config=vars(args), candidates=len(run.candidates), pairs_A=len(run.A), pairs_B=len(run.B),
                   deleted_events=int(run.deleted.numel()), k0=run.k0, jdel=run.jdel, J=run.J,
                   normal_updates_until_request=run.normal_cost, cone_nodes=int(cone.numel()), endpoints=int(endpoints.numel()),
                   methods=results, wall_sec=time.time() - started)
    name = args.out or f"deletion_{args.model}_p{args.seed}"
    folder = paths.RESULTS / "deletion"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}.json", "w") as f:
        json.dump(summary, f, indent=1)
    np.savez(folder / f"{name}_scores.npz", **{f"{m}__A": v[0] for m, v in scores0.items()},
             **{f"{m}__B": v[1] for m, v in scores0.items()})
    for m in results:
        gap = results[m]["logit_gap_vs_exact"]
        print(f"  AUC({m}) - AUC(exact) = {gap[0]:+.3f} [{gap[1]:+.3f}, {gap[2]:+.3f}]")
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
