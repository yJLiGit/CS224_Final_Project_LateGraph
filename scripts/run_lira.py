"""Membership attack after a deletion request, in the strongest form we use: a likelihood-ratio test with counterfactual
shadow streams (LiRA by Carlini et al. 2022, online, with a fixed variance), run for every deletion method.

Threat model, chosen to be the defender's worst case: the attacker has the deployed weights and sees every event of the
stream. For each candidate pair it lacks a single fact, namely whether the pair was observed (and later deleted with
method m) or never observed. Shadow streams give the reference: in each, a random half I_r of the candidate pairs is
observed until the request step and then deleted with m, and the other candidates are never observed. Every pair p thus
gets scores from worlds where it is IN (p in I_r) and from worlds where it is OUT, and each side is fitted with a
Gaussian (a mean per pair, one shared variance per side). The target is the deployed memory: there the pairs A were
observed and then deleted with m, while the pairs B never appeared (the A/B split of run_deletion.py with the same
seed). The statistic is

        Lambda(p) = log N(s_p; mu_in(p), var_in) - log N(s_p; mu_out(p), var_out),

with s_p either the model's own link score of p (query access) or the cosine of its two memories (white-box access). The
script reports the AUC of Lambda for A against B, and the true-positive rates when 5% and when 1% of the negatives are
flagged.

Exact repair makes the IN and OUT states equal (the deleted events never happened), so no statistic can tell A from B
and the attack sits at chance by construction. This holds exactly in float64; in float32 exact repair can differ in the
last bits from never seeing the events, and the method 'bexact' (batch-exact repair, which reproduces replay's bits)
removes that difference. 'cert:<delta>' (only for memories that contract by construction) is delta-bounded repair, which
leaves every memory within delta of exact repair in the norm of the cell's contraction. 'mech:<delta>:<budget>' adds
noise on top: delta-bounded repair with a bound per coordinate, replaced by exact repair whenever the proven L2 distance
is over the budget, and then N(0, sigma^2) noise on every memory with sigma = budget sqrt(2 ln(1.25/1e-5)). The target
and each shadow stream draw their own noise, and the attack sees only the noisy memories that are released. 'lazy'
deletes from the log only and recomputes exactly each endpoint that no update has read since its first deleted event.

With --know f < 1 the attacker is weaker: it knows only a random fraction f of the other test-period events (the history
before the test period stays known). Its shadow streams omit the unknown events, while the target remains the deployed
memory of the real stream. Such runs, and runs with --after, --K or --block, are written to results/lira_know/ unless
--outdir is given.

  python scripts/run_lira.py --data wikipedia --model tgn_wikipedia_s0 --seed 0 --shadows 32
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                                       # noqa: E402
from lategraph.certify import lazy_idle_endpoints                                 # noqa: E402
from lategraph.data import BatchGrid, load                                        # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory, khop_mask_for      # noqa: E402
from lategraph.model import load_checkpoint                                       # noqa: E402
from lategraph.neighbors import TimeOrderedNeighborStore                          # noqa: E402
from lategraph.stream import score_pairs                                          # noqa: E402

METHODS = "store,reset,restart,eps:0.05,khop:1,exact"


def select_pairs(S, step, jdel, K, rng):
    """The A/B pairs of run_deletion.py: pairs that are new in the test period before the request, with a user who
    has at least 3 other events; a random half (at most K pairs) is observed (A) and the other half never observed
    (B). Returns (A, B, the events of every test-period pair before the request, the end of those events)."""
    src, dst = S.src.numpy(), S.dst.numpy()
    pre_end = int((step >= 0).logical_and(step < jdel).nonzero().max()) + 1
    history_pairs = set(zip(src[:S.test0].tolist(), dst[:S.test0].tolist()))
    pair_events = {}
    for e in range(S.test0, pre_end):
        pair_events.setdefault((int(src[e]), int(dst[e])), []).append(e)
    user_events = np.bincount(src[:pre_end], minlength=S.num_nodes)
    candidates = [p for p, events in pair_events.items() if p not in history_pairs and user_events[p[0]] - len(events) >= 3]
    order = rng.permutation(len(candidates))[: 2 * min(K, len(candidates) // 2)]
    return [candidates[i] for i in order[0::2]], [candidates[i] for i in order[1::2]], pair_events, pre_end


def tpr_at(stat_a, stat_b, fpr):
    """Share of stat_a above the (1 - fpr) quantile of stat_b, which is the true-positive rate at false-positive rate
    fpr."""
    return float((stat_a > np.quantile(stat_b, 1 - fpr)).mean())


def likelihood_ratio(shadow, inside, target):
    """Lambda for each pair, from the shadow statistics (shadows x pairs), the record of which shadow observed which
    pair, and the target's statistic; means per pair and one pooled variance per side, with a floor (after exact
    repair all shadows are identical). Returns (Lambda, mu_in, mu_out, var_out)."""
    n_pairs = shadow.shape[1]
    n_in, n_out = inside.sum(0), (~inside).sum(0)
    mu_in = np.where(inside, shadow, 0).sum(0) / np.maximum(n_in, 1)
    mu_out = np.where(~inside, shadow, 0).sum(0) / np.maximum(n_out, 1)
    floor = 1e-12 + 1e-6 * float(np.var(shadow))
    var_in = max(float(np.where(inside, (shadow - mu_in) ** 2, 0).sum() / max(inside.sum() - n_pairs, 1)), floor)
    var_out = max(float(np.where(~inside, (shadow - mu_out) ** 2, 0).sum() / max((~inside).sum() - n_pairs, 1)), floor)
    lam = -(target - mu_in) ** 2 / (2 * var_in) + (target - mu_out) ** 2 / (2 * var_out) - 0.5 * np.log(var_in / var_out)
    return lam, mu_in, mu_out, var_out


def auc(positive, negative):
    """ROC AUC of the scores ``positive`` (label 1) against the scores ``negative`` (label 0)."""
    return float(roc_auc_score(np.r_[np.ones(len(positive)), np.zeros(len(negative))], np.r_[positive, negative]))


class Audit:
    """The stream up to one deletion request, the candidate pairs, and all deletion methods applied to a state."""

    def __init__(self, args, memory_class):
        self.args, self.memory_class = args, memory_class
        S = self.S = load(args.data)
        self.model = load_checkpoint(paths.CKPT / f"{args.model}.pt")
        grid = BatchGrid(S.t, S.test0, args.bq)
        self.J = grid.J
        self.step = torch.full((S.num_events,), -1, dtype=torch.long)
        test = torch.arange(S.test0, S.num_events)
        self.step[test] = grid.step_of_time(S.t[test])
        self.jdel = int(args.jdel * self.J)
        self.table = EventTable(S.src, S.dst, S.t, S.msg, self.step)
        self.A, self.B, pair_events, self.pre_end = select_pairs(S, self.step, self.jdel, args.K,
                                                                 np.random.default_rng(args.seed))
        self.pairs = self.A + self.B
        self.y = np.r_[np.ones(len(self.A)), np.zeros(len(self.B))]
        self.pair_events = [torch.tensor(pair_events[p], dtype=torch.long) for p in self.pairs]
        self.u, self.v = torch.tensor([p[0] for p in self.pairs]), torch.tensor([p[1] for p in self.pairs])
        first_step = {}                     # pairs seen again at the request step are untestable (see run_deletion.py)
        for e in range(self.pre_end, min(S.num_events, self.pre_end + 5 * args.bq)):
            first_step.setdefault((int(S.src[e]), int(S.dst[e])), int(self.step[e]))
        self.tested = np.array([first_step.get(p, 10 ** 9) > self.jdel for p in self.pairs])
        self.now = int(grid.T[min(self.jdel + args.after, self.J)])
        self.step_events = [test[self.step[test] == j] for j in range(self.jdel)]
        # --after k: the stream continues for k steps past the request, minus the later events of the candidate pairs
        pair_set = set(self.pairs)
        later = [test[self.step[test] == j] for j in range(self.jdel, min(self.jdel + args.after, self.J))]
        self.later = [events[torch.tensor([(int(S.src[e]), int(S.dst[e])) not in pair_set for e in events.tolist()],
                                          dtype=torch.bool)] if events.numel() else events for events in later]
        # --know f < 1: a fixed random share of the other test-period events stays unknown to the attacker
        self.unknown = torch.zeros(S.num_events, dtype=torch.bool)
        if args.know < 1:
            others = torch.arange(S.test0, self.pre_end)
            others = others[~torch.isin(others, torch.cat(self.pair_events))]
            draw = np.random.default_rng(2000 + args.seed).random(others.numel())
            self.unknown[others[torch.from_numpy(draw >= args.know)]] = True
        self._restarter = None
        self.repair_cost = {}                # deletion in the target: work and time of each method (logged once)
        self.noise = torch.Generator().manual_seed(7_000 + args.seed)   # 'mech': each release draws new noise
        self.mech_fallback = {}              # 'mech': releases that fell back to exact repair
        self.lazy_idle = set()               # 'lazy': endpoints of the target recomputed exactly

    def warm_up(self):
        """Memory after the history, and the neighbour store of the history."""
        S = self.S
        self.warm = self.memory_class.from_trained(self.model.memory, self.table)
        self.warm.warmup(0, S.test0)
        self.history_store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, self.model.cfg.n_neighbors)
        self.history_store.rebuild_from(torch.arange(S.num_events) < S.test0)

    def fresh(self, state=None):
        """A memory holding the model's weights (a copy of ``state`` when one is given)."""
        memory = self.memory_class.from_trained(self.model.memory, self.table)
        return memory if state is None else memory.copy_state_from(state)

    def restarter(self):
        """The model's learned restart network (scripts/train_restarter.py), loaded only once."""
        if self._restarter is None:
            from lategraph.restarter import Restarter
            self._restarter = Restarter(self.model.memory.memory_dim, self.S.msg_dim)
            self._restarter.load_state_dict(torch.load(paths.CKPT / f"{self.args.model}_restarter.pt"))
            self._restarter.eval()
        return self._restarter

    def state(self, observed, attacker=False):
        """Memory and neighbour store at the request step when, among the candidate pairs, only ``observed`` were
        observed (with attacker=True, as the attacker simulates it, without the events it does not know); also the
        events to delete (sorted) and the window of steps since the first of them."""
        hidden = self.unknown.clone() if attacker else torch.zeros(self.S.num_events, dtype=torch.bool)
        for i in np.flatnonzero(~observed):
            hidden[self.pair_events[i]] = True
        memory = self.fresh(self.warm)
        for j in range(self.jdel):
            memory.advance(self.step_events[j][~hidden[self.step_events[j]]])
        store = self.history_store.clone()
        seen = torch.arange(self.S.test0, self.pre_end)
        store.insert(seen[~hidden[seen]])
        deleted = torch.cat([self.pair_events[i] for i in np.flatnonzero(observed)]) if observed.any() \
            else torch.empty(0, dtype=torch.long)
        k0 = int(self.step[deleted].min()) if deleted.numel() else self.jdel
        window = torch.cat([self.step_events[j][~hidden[self.step_events[j]]] for j in range(k0, self.jdel)] + [deleted[:0]])
        return memory, store, torch.sort(deleted).values, window

    def delete_with(self, method, memory0, store0, deleted, window, log_cost=False):
        """Copies of the memory and the neighbour store after deleting the events ``deleted`` with a single deletion
        method (store = log-only, reset, restart, lazy, khop:<k>, eps:<eps>, exact, bexact, cert:<delta>,
        mech:<delta>:<budget>)."""
        S, table = self.S, self.table
        memory = self.fresh(memory0)
        started, stats = time.perf_counter(), None
        store = store0.clone()
        store.remove(deleted)
        kind, _, arg = method.partition(":")
        if kind == "reset":
            endpoints = torch.cat([S.src[deleted], S.dst[deleted]]).unique()
            memory.memory[endpoints] = 0
            memory.last_update[endpoints] = 0
        elif kind == "restart":
            nodes = torch.cat([S.src[deleted], S.dst[deleted]]).unique()
            with torch.no_grad():
                memory.memory[nodes] = self.restarter()(nodes, memory.memory, store, table, self.now)
            newest = store.e_id[nodes, 0]
            memory.last_update[nodes] = torch.where(newest >= 0, table.t[newest.clamp(min=0)], torch.zeros_like(newest))
        elif kind == "lazy":                      # log-only deletion plus exact recomputation of the idle endpoints
            idle = lazy_idle_endpoints(S.src, S.dst, self.step, deleted, window, S.num_nodes)
            if idle.numel():
                exact = self.fresh(memory0)
                exact.edit(delete=deleted)
                stats = exact.repair("exact")
                memory.memory[idle], memory.last_update[idle] = exact.memory[idle], exact.last_update[idle]
            if log_cost:
                self.lazy_idle.update(idle.tolist())
        elif kind != "store":
            memory.edit(delete=deleted)
            rho = lambda: self.model.memory.gru.rho()
            if kind == "cert":                    # delta-bounded repair, contractive memories: each memory within delta
                stats = memory.repair("cert", eps=0.2, delta=float(arg), rho=rho(), cert_norm="cell")
            elif kind == "bexact":                # exact repair, bit-identical to never seeing the events, float32 too
                stats = memory.repair("exact", batch_exact=True)
            elif kind == "mech":                  # noise mechanism with a fixed L2 budget (see the docstring)
                delta, _, budget = arg.partition(":")
                stats = memory.repair("cert", eps=0.2, delta=float(delta), rho=rho(), cert_norm="cell", bound="vector")
                fallback = stats.extra.get("bound_l2_all", 0.0) > float(budget)   # nothing pending, so no fallback
                if fallback:                      # above budget: exact repair from the same state instead
                    memory = self.fresh(memory0)
                    memory.edit(delete=deleted)
                    stats = memory.repair("exact")
                self.mech_fallback.setdefault(method, []).append(int(fallback))
                sigma = float(budget) * math.sqrt(2 * math.log(1.25 / 1e-5))
                memory.memory.add_(sigma * torch.randn(memory.memory.shape, generator=self.noise, dtype=memory.memory.dtype))
            else:
                mask = None
                if kind == "khop":
                    seeds = torch.cat([S.src[deleted], S.dst[deleted]]).unique()
                    mask = khop_mask_for(table, seeds, window, int(arg), S.num_nodes)
                stats = memory.repair(kind, eps=float(arg) if kind == "eps" else 0.0, khop_mask=mask)
        if log_cost and stats is not None:
            self.repair_cost[method] = dict(recomputed=int(stats.recomputed), window_updates=int(stats.window_updates),
                                            sec=time.perf_counter() - started)
        return memory, store

    def statistics(self, memory, store):
        """Both statistics of each candidate pair at the time of the audit (after the --after steps): its link score
        and the cosine of its two memories, as an array [2, pairs]."""
        for events in self.later:
            memory.advance(events)
            store.insert(events)
        score = score_pairs(self.model, memory, store, self.table, self.u, self.v, self.now).numpy()
        cosine = torch.nn.functional.cosine_similarity(memory.memory[self.u], memory.memory[self.v], dim=1, eps=1e-12).numpy()
        return np.stack([score, cosine])


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Likelihood-ratio membership audit of interaction-level deletion.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--bq", type=int, default=200)
    p.add_argument("--K", type=int, default=1000)
    p.add_argument("--jdel", type=float, default=0.5)
    p.add_argument("--shadows", type=int, default=32)
    p.add_argument("--methods", default=METHODS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default=None)
    p.add_argument("--know", type=float, default=1.0, help="fraction of the other test-period events the attacker knows")
    p.add_argument("--after", type=int, default=0, help="attack this many steps after the request (the stream goes on)")
    p.add_argument("--save_pairs", action="store_true", help="also write the per-pair statistics and update counts (.npz)")
    p.add_argument("--outdir", default=None, help="results subfolder (default: lira, or lira_know for --know/--after/--K)")
    p.add_argument("--noise_seed", type=int, default=None, help="seed of torch's generator (the noise of noisy memories); "
                   "tag _n<seed>")
    p.add_argument("--block", type=int, default=0, help="B > 0: every memory computes its updates in fixed B-row blocks "
                   "(lategraph/blockinv.py), so that 'exact' is bit-identical to replay; tag _block<B>")
    return p.parse_args()


def evaluate(audit, methods, target, inside, shadow_stats):
    """Results of the attacks for each method, and the Lambda of every pair for each method and statistic."""
    y, tested = audit.y, audit.tested
    results, per_pair = {}, {}
    for m in methods:
        out = {}
        for f, name in enumerate(("logit", "cosine")):
            shadow, s = shadow_stats[m][:, f, :], target[m][f]
            lam, mu_in, mu_out, var_out = likelihood_ratio(shadow, inside, s)
            good = tested & (inside.sum(0) > 0) & ((~inside).sum(0) > 0)
            lam_a, lam_b = lam[good & (y == 1)], lam[good & (y == 0)]
            per_pair[f"{m}|{name}"] = lam
            offline = np.abs(s - mu_out) / np.sqrt(var_out)                    # offline: distance to the OUT mean
            out[name] = dict(auc=auc(lam_a, lam_b), tpr5=tpr_at(lam_a, lam_b, 0.05), tpr1=tpr_at(lam_a, lam_b, 0.01),
                             auc_offline=auc(offline[good & (y == 1)], offline[good & (y == 0)]),
                             in_out_gap=float(np.mean(np.abs(mu_in - mu_out)[good]) / np.sqrt(var_out)),
                             nA=int(len(lam_a)), nB=int(len(lam_b)))
        score = target[m][0]                       # plain attack without shadows: the raw link score of A against B
        out["raw_logit_auc"] = auc(score[tested & (y == 1)], score[tested & (y == 0)])
        results[m] = out
        print(f"{m:>9s}: LiRA logit AUC {out['logit']['auc']:.3f} (TPR@1%FPR {out['logit']['tpr1']:.3f}) | "
              f"LiRA cosine AUC {out['cosine']['auc']:.3f} (TPR@1% {out['cosine']['tpr1']:.3f}) | "
              f"raw logit AUC {out['raw_logit_auc']:.3f}", flush=True)
    return results, per_pair


def save_pairs(audit, args, inside, per_pair):
    """With --save_pairs: the statistics of every pair, and how often each endpoint was updated after the request
    (.npz)."""
    S, n_a = audit.S, len(audit.A)
    updates = np.zeros(S.num_nodes, dtype=np.int64)
    for events in audit.later:
        if events.numel():
            updates[np.unique(np.r_[S.src[events].numpy(), S.dst[events].numpy()])] += 1
    good = audit.tested & (inside.sum(0) > 0) & ((~inside).sum(0) > 0)
    folder = paths.RESULTS / "lira_pairs"
    folder.mkdir(parents=True, exist_ok=True)
    tag = (f"_know{args.know:g}" if args.know < 1 else "") + (f"_after{args.after}" if args.after else "") + \
          (f"_K{args.K}" if args.K != 1000 else "")
    tag += (f"_n{args.noise_seed}" if args.noise_seed is not None else "") + (f"_{args.outdir}" if args.outdir else "")
    idle = np.array([int(i < n_a) * (int(int(audit.u[i]) in audit.lazy_idle) + int(int(audit.v[i]) in audit.lazy_idle))
                     for i in range(len(audit.pairs))])
    np.savez_compressed(folder / f"pairs_{args.model}_p{args.seed}{tag}.npz", y=audit.y, good=good, idle=idle == 2,
                        idle_endpoints=idle, upd_u=updates[audit.u.numpy()], upd_v=updates[audit.v.numpy()],
                        names=np.array(list(per_pair)), lam=np.stack([per_pair[k] for k in per_pair]))


def main():
    """Run the likelihood-ratio audit at the interaction level for each deletion method and write
    results/<folder>/<run>.json."""
    args = parse_args()
    memory_class = RetroactiveTGNMemory
    if args.block:
        from lategraph.blockinv import BlockInvariantTGNMemory
        BlockInvariantTGNMemory.block = args.block
        memory_class = BlockInvariantTGNMemory
    torch.set_num_threads(args.threads)
    started = time.time()
    if args.noise_seed is not None:
        torch.manual_seed(args.noise_seed)
    audit = Audit(args, memory_class)
    print(f"[{time.time() - started:.0f}s] {args.data}: {len(audit.A)} + {len(audit.B)} candidate pairs, request at step "
          f"{audit.jdel}/{audit.J}, {args.shadows} shadow streams", flush=True)
    audit.warm_up()
    methods = args.methods.split(",")
    if "restart" in methods and not (paths.CKPT / f"{args.model}_restarter.pt").exists():
        methods.remove("restart")
        print("  (no restarter checkpoint for this model: 'restart' skipped)", flush=True)
    # target: A observed and deleted with each method, B never observed
    memory0, store0, deleted0, window0 = audit.state(np.r_[np.ones(len(audit.A), bool), np.zeros(len(audit.B), bool)])
    target = {m: audit.statistics(*audit.delete_with(m, memory0, store0, deleted0, window0, log_cost=True)) for m in methods}
    target["none"] = audit.statistics(audit.fresh(memory0), store0.clone())
    print(f"[{time.time() - started:.0f}s] target states done", flush=True)
    rng = np.random.default_rng(1000 + args.seed)
    inside = np.zeros((args.shadows, len(audit.pairs)), bool)
    shadow_stats = {m: np.zeros((args.shadows, 2, len(audit.pairs))) for m in methods}
    for r in range(args.shadows):
        inside[r] = rng.random(len(audit.pairs)) < 0.5
        memory_r, store_r, deleted_r, window_r = audit.state(inside[r], attacker=True)
        for m in methods:
            shadow_stats[m][r] = audit.statistics(*audit.delete_with(m, memory_r, store_r, deleted_r, window_r))
        if r % 8 == 7:
            print(f"[{time.time() - started:.0f}s] shadow {r + 1}/{args.shadows}", flush=True)
    results, per_pair = evaluate(audit, methods, target, inside, shadow_stats)
    if args.save_pairs:
        save_pairs(audit, args, inside, per_pair)
    summary = dict(config=vars(args), pairs_A=len(audit.A), pairs_B=len(audit.B), tested=int(audit.tested.sum()),
                   jdel=audit.jdel, J=audit.J, repair_cost=audit.repair_cost,
                   mech_fallback={k: float(np.mean(v)) for k, v in audit.mech_fallback.items()},
                   unknown_events=int(audit.unknown.sum()), methods=results, wall_sec=time.time() - started)
    tag = (f"_know{args.know:g}" if args.know < 1 else "") + (f"_after{args.after}" if args.after else "") + \
          (f"_K{args.K}" if args.K != 1000 else "") + (f"_block{args.block}" if args.block else "")
    name = args.out or f"lira_{args.model}_p{args.seed}{tag}" + (f"_n{args.noise_seed}" if args.noise_seed is not None else "")
    folder = paths.RESULTS / (args.outdir or ("lira_know" if tag else "lira"))
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
