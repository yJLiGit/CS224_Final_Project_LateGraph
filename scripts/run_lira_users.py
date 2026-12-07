"""Deleting users: the likelihood-ratio attack with counterfactual shadow streams (the one of run_lira.py), now against
the deletion of *every* test-period event of a user, served by one request or by a series of requests.

Requests and candidates (in the JODIE streams, users are the sources and items the destinations):
  --requests 1        one request, at step jdel = int(0.5 J) of the 200-event test grid (as in run_lira.py). With
                      --users returning, a candidate has at least 3 events before S.test0 and at least 1 inside the
                      window [S.test0, pre_end), where pre_end closes the steps < jdel; with --users new, it has no
                      event before S.test0 and at least 2 inside the window. Everything a candidate did inside the
                      window is its set D_u of deleted events.
  --requests R > 1    R requests, at the steps j_r = round(r J / (R + 1)) for r = 1..R. The seed fixes a uniformly
                      random request for every user. The candidate rules stay the same, except that each user's window
                      closes at that user's own request (so every candidate has something to delete), and D_u is the
                      user's test events before j_r. When a request comes, a world uses method m to delete the
                      observed users assigned to it; the stream keeps running between requests, and the attack waits
                      until after the last one.
No world (neither the target nor a shadow) contains a selected user's events after that user's request: deleted
users do not come back, so the filter of run_lira.py for pairs seen again at the request step is not needed here.

The attack, per user and after the last request. Each group holds K users (--K; the default is min(300, |candidates| //
2)). Half of the candidates, chosen at random, form A: they are observed and then deleted with m. The rest form B and
are never observed (their events up to the request stay hidden). A shadow world observes, and later deletes, its own
random half of the 2K users. For a user u, the pairs (u, i) run over the distinct items i of D_u, and two statistics are
averaged over them: the link score of the model (query access; score_pairs, with the neighbour store after deletion) and
the cosine between the memories of u and i (white-box access). Each per-user mean is rounded to float32, the precision
run_lira.py uses for its per-pair statistics; otherwise a float64 mean summed over another number of shadows could
differ in its last bit, and identical worlds would not give identical IN and OUT means. The Gaussian LiRA of run_lira.py
is then applied to each user.

Methods (taken from run_lira.py): store, reset, restart (reset and restart act on every endpoint of D and allow one
request only, because they do not go through the journal), khop:<K>, eps:<x>, exact, bexact (batch-exact repair; same
bits as replay), cert:<delta> (repair with a delta bound; contractive cells only) and replay. Only for the target, the
script logs the cost of each method's memory operation at each request (recomputed, window_updates, sec; removing the
events from the neighbour store costs the same for every method and is timed on its own), the largest absolute distance
to the bexact memory (for exact, this is the float32 drift) and cert's cert_sup. It also replays each request from the
bexact memory that preceded it (recording the cost; the result has to equal bexact bit for bit), and when R > 1 it adds
one batched replay of all requests at the end, started from the memory of 'store', which never repaired anything (this
must equal bexact as well).

--block B > 0 makes every memory (warm-up, target, shadows) a BlockInvariantTGNMemory (lategraph/blockinv.py) with block
= B. It runs each set of updates in kernel calls padded to a multiple of B rows, which makes ordinary exact repair (cone
only) agree with replay bit for bit in float32. The default methods become store,exact,bexact and the output name gets
the tag _block<B>. In this mode exact must behave like bexact: an AUC of exactly 0.5, an in_out_gap of 0, and no drift
between exact and bexact.

  python scripts/run_lira_users.py --data wikipedia --model tgn_wikipedia_s0 --seed 0 --shadows 64
  python scripts/run_lira_users.py --data wikipedia --model tgn_wikipedia_s0_crnn0.9 --seed 0 --requests 8 --K 200
  python scripts/run_lira_users.py --data mooc --model tgn_mooc_s0 --seed 0 --block 64

Writes results/lira_users/lira_users_<data>_s<seed>[_new][_block<B>].json (R = 1) or
results/lira_users_rep/lira_users_<data>_s<seed>[_new]_R<R>[_block<B>].json (R > 1).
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
from lategraph import paths                                                       # noqa: E402
from lategraph.blockinv import BlockInvariantTGNMemory                            # noqa: E402
from lategraph.data import BatchGrid, load                                        # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory, khop_mask_for      # noqa: E402
from lategraph.model import load_checkpoint                                       # noqa: E402
from lategraph.neighbors import TimeOrderedNeighborStore                          # noqa: E402
from lategraph.stream import score_pairs                                          # noqa: E402

METHODS_ONE = "store,reset,restart,khop:1,eps:0.05,exact,bexact"
METHODS_REP = "store,exact,bexact"                         # cert:0.02 is added for a contractive memory cell
METHODS_BLOCK = "store,exact,bexact"                       # when --block B > 0
SHADOWS = {"wikipedia": 64, "mooc": 64, "reddit": 32, "lastfm": 32}
JOURNALED = ("store", "exact", "bexact", "replay", "cert", "eps", "khop")    # journal kept consistent across requests


def tpr_at(stat_a, stat_b, fpr):
    """True-positive rate at false-positive rate fpr: the share of stat_a above the (1 - fpr) quantile of stat_b (NaN
    when either is empty, which only happens with very few shadows)."""
    if len(stat_a) == 0 or len(stat_b) == 0:
        return float("nan")
    return float((stat_a > np.quantile(stat_b, 1 - fpr)).mean())


def auc(a, b):
    """ROC AUC of the scores a (positives) against the scores b (negatives); NaN when either is empty."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


def lira(shadow_stats, inside, target, y, tested):
    """The Gaussian LiRA of run_lira.py, per user. shadow_stats [shadows, 2, U] holds the shadows' statistics, inside
    [shadows, U] and target [2, U]."""
    out, n = {}, len(y)
    for f, name in enumerate(("logit", "cosine")):
        shadow, s = shadow_stats[:, f, :], target[f]
        n_in, n_out = inside.sum(0), (~inside).sum(0)
        mu_in = np.where(inside, shadow, 0).sum(0) / np.maximum(n_in, 1)
        mu_out = np.where(~inside, shadow, 0).sum(0) / np.maximum(n_out, 1)
        floor = 1e-12 + 1e-6 * float(np.var(shadow))                     # all shadows are identical after exact repair
        var_in = max(float(np.where(inside, (shadow - mu_in) ** 2, 0).sum() / max(inside.sum() - n, 1)), floor)
        var_out = max(float(np.where(~inside, (shadow - mu_out) ** 2, 0).sum() / max((~inside).sum() - n, 1)), floor)
        lam = -(s - mu_in) ** 2 / (2 * var_in) + (s - mu_out) ** 2 / (2 * var_out) - 0.5 * np.log(var_in / var_out)
        good = tested & (n_in > 0) & (n_out > 0)
        lam_a, lam_b = lam[good & (y == 1)], lam[good & (y == 0)]
        offline = np.abs(s - mu_out) / np.sqrt(var_out)                  # offline: distance to the OUT mean
        out[name] = dict(auc=auc(lam_a, lam_b), tpr5=tpr_at(lam_a, lam_b, 0.05), tpr1=tpr_at(lam_a, lam_b, 0.01),
                         auc_offline=auc(offline[good & (y == 1)], offline[good & (y == 0)]),
                         in_out_gap=float(np.mean(np.abs(mu_in - mu_out)[good]) / np.sqrt(var_out)),
                         nA=int(len(lam_a)), nB=int(len(lam_b)))
    score = target[0]                                                    # plain attack without shadows: mean link score
    out["raw_logit_auc"] = auc(score[tested & (y == 1)], score[tested & (y == 0)])
    return out


def maxdiff(a, b):
    """Largest absolute difference between two memories."""
    return float((a.memory - b.memory).abs().max())


def same(a, b):
    """True if two memories and their last-update times are identical bit for bit."""
    return bool(torch.equal(a.memory, b.memory) and torch.equal(a.last_update, b.last_update))


def cost_of(stats, sec, extra):
    """Cost of a deletion: the recomputed and window updates, the seconds, and the extra statistics of the repair."""
    cost = dict(recomputed=int(stats.recomputed) if stats is not None else 0,
                window_updates=int(stats.window_updates) if stats is not None else 0, sec=sec)
    if stats is not None:
        cost.update(k0=int(stats.k0), skipped=int(stats.skipped))
        for k in ("visited_steps", "max_bound", "bound_l2_all"):
            if k in stats.extra:
                cost[k] = float(stats.extra[k])
    cost.update(extra)
    return cost


class UserAudit:
    """The stream, the deletion requests and the candidate users of a single user-level audit."""

    def __init__(self, args, started):
        self.args, self.started = args, started
        S = self.S = load(args.data)
        self.model = load_checkpoint(paths.CKPT / f"{args.model}.pt")
        self.grid = BatchGrid(S.t, S.test0, args.bq)
        J, R, N, E = self.grid.J, args.requests, S.num_nodes, S.num_events
        self.J, self.R = J, R
        self.n_shadows = args.shadows if args.shadows is not None else SHADOWS.get(args.data, 32)
        self.step = torch.full((E,), -1, dtype=torch.long)
        test = torch.arange(S.test0, E)
        self.step[test] = self.grid.step_of_time(S.t[test])
        self.table = EventTable(S.src, S.dst, S.t, S.msg, self.step)
        self.requests = [int(args.jdel * J)] if R == 1 else [round(r * J / (R + 1)) for r in range(1, R + 1)]
        assert 0 < self.requests[0] and all(a < b for a, b in zip(self.requests, self.requests[1:])) \
            and self.requests[-1] <= J, self.requests
        test_steps = self.step[test]
        assert bool((test_steps[1:] >= test_steps[:-1]).all())          # events in time order: each step is a range
        first = (S.test0 + torch.searchsorted(test_steps, torch.arange(J + 1))).tolist()   # first event of steps >= j
        self.step_events = [torch.arange(first[j], first[j + 1]) for j in range(J)]
        self.ends = [first[j] for j in self.requests]                    # pre_end of each request (as in run_lira.py)
        self._select_users()

    def _select_users(self):
        """Candidate users, the groups A and B, their deleted (or hidden) events, their later events and their pairs."""
        S, args, R = self.S, self.args, self.R
        N, E = S.num_nodes, S.num_events
        src, dst = S.src.numpy(), S.dst.numpy()
        history_count = np.bincount(src[:S.test0], minlength=N)
        self.assign = np.zeros(N, dtype=np.int64) if R == 1 else np.random.default_rng(3000 + args.seed).integers(0, R, N)
        end_of = np.asarray(self.ends)[self.assign]                      # per user, its window's end (its request)
        test_events, test_src = np.arange(S.test0, E), src[S.test0:]
        window_count = np.bincount(test_src[test_events < end_of[test_src]], minlength=N)
        self.returning = (history_count >= 3) & (window_count >= 1)
        self.new = (history_count == 0) & (window_count >= 2)
        self.candidates = np.flatnonzero(self.returning if args.users == "returning" else self.new)
        self.K = min(args.K if args.K is not None else 300, len(self.candidates) // 2)
        order = np.random.default_rng(args.seed).permutation(len(self.candidates))[: 2 * self.K]
        self.A, self.B = self.candidates[order[0::2]], self.candidates[order[1::2]]
        self.users = np.r_[self.A, self.B]
        self.n_users = len(self.users)
        self.y = np.r_[np.ones(len(self.A)), np.zeros(len(self.B))]
        self.tested = np.ones(self.n_users, dtype=bool)          # users' later events removed: every user is tested
        index = np.full(N, -1)
        index[self.users] = np.arange(self.n_users)
        selected = test_events[index[test_src] >= 0]                     # all test events of the selected users
        before = selected < end_of[src[selected]]
        self.deleted = torch.from_numpy(selected[before]).long()         # their deleted (or hidden) events D_u ...
        self.owner = index[src[selected[before]]]                        # ... the user of each ...
        self.request_of = self.assign[self.users][self.owner]            # ... and its request
        self.removed = torch.zeros(E, dtype=torch.bool)                  # events after their request: in no world
        self.removed[torch.from_numpy(selected[~before]).long()] = True
        self.pair_keys = np.unique(self.owner.astype(np.int64) * N + dst[self.deleted.numpy()])   # (u, i), i in D_u
        self.pair_owner, pair_item = self.pair_keys // N, self.pair_keys % N
        self.pairs_per_user = np.bincount(self.pair_owner, minlength=self.n_users)
        self.events_per_user = np.bincount(self.owner, minlength=self.n_users)
        assert bool((self.pairs_per_user > 0).all())
        self.pair_u = torch.from_numpy(self.users[self.pair_owner]).long()
        self.pair_v = torch.from_numpy(pair_item).long()

    def prepare(self):
        """Memory class, warm memory, neighbour store of the history, and the methods to run."""
        S, args, R = self.S, self.args, self.R
        self.memory_class = BlockInvariantTGNMemory if args.block > 0 else RetroactiveTGNMemory
        self.warm = self.fresh()
        self.warm.warmup(0, S.test0)
        self.history_store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, self.model.cfg.n_neighbors)
        self.history_store.rebuild_from(torch.arange(S.num_events) < S.test0)
        self.history_store._node_csr()               # refill index of remove(), built once and shared by all clones
        self.contractive = hasattr(self.model.memory.gru, "rho")
        default = METHODS_BLOCK if args.block > 0 else METHODS_ONE if R == 1 else \
            METHODS_REP + (",cert:0.02" if self.contractive else "")
        methods = (args.methods or default).split(",")
        if "restart" in methods and not (paths.CKPT / f"{args.model}_restarter.pt").exists():
            methods.remove("restart")
            print("  (no restarter checkpoint for this model: 'restart' skipped)", flush=True)
        if not self.contractive and any(m.startswith("cert") for m in methods):
            methods = [m for m in methods if not m.startswith("cert")]
            print("  (the memory cell is not contractive: 'cert' skipped)", flush=True)
        assert R == 1 or all(m.partition(":")[0] in JOURNALED for m in methods), \
            "reset/restart bypass the journal, so a later repair would be undefined: one request only"
        self.methods = methods
        self.rho = self.model.memory.gru.rho() if self.contractive else None
        self._restarter = None

    def fresh(self):
        """A fresh memory of the trained model with no state (block-invariant when --block is given)."""
        memory = self.memory_class.from_trained(self.model.memory, self.table)
        if self.args.block > 0:
            memory.block = self.args.block
        return memory

    def restarter(self):
        """The model's learned restart network (scripts/train_restarter.py), loaded only once."""
        if self._restarter is None:
            from lategraph.restarter import Restarter
            self._restarter = Restarter(self.model.memory.memory_dim, self.S.msg_dim)
            self._restarter.load_state_dict(torch.load(paths.CKPT / f"{self.args.model}_restarter.pt"))
            self._restarter.eval()
        return self._restarter

    def delete(self, method, memory, store, deleted, now):
        """Delete the events ``deleted`` from ``memory`` in place with a single method (the methods of run_lira.py;
        the store has already lost them); returns the cost."""
        S, table = self.S, self.table
        kind, _, arg = method.partition(":")
        started, stats, extra = time.perf_counter(), None, {}
        if kind == "reset":
            endpoints = torch.cat([S.src[deleted], S.dst[deleted]]).unique()
            memory.memory[endpoints] = 0
            memory.last_update[endpoints] = 0
            extra["nodes"] = int(endpoints.numel())
        elif kind == "restart":
            nodes = torch.cat([S.src[deleted], S.dst[deleted]]).unique()
            with torch.no_grad():
                memory.memory[nodes] = self.restarter()(nodes, memory.memory, store, table, now)
            newest = store.e_id[nodes, 0]
            memory.last_update[nodes] = torch.where(newest >= 0, table.t[newest.clamp(min=0)], torch.zeros_like(newest))
            extra["nodes"] = int(nodes.numel())
        elif kind != "store":
            if kind == "khop":                    # window events before the edit (the window of run_lira.py)
                window = torch.cat([memory.batch_events[k] for k in range(int(self.step[deleted].min()), memory.step)])
            memory.edit(delete=deleted)
            if kind == "khop":
                seeds = torch.cat([S.src[deleted], S.dst[deleted]]).unique()
                stats = memory.repair("khop", khop_mask=khop_mask_for(table, seeds, window, int(arg), S.num_nodes))
            elif kind == "cert":                  # delta-bounded repair: each memory within delta of exact deletion
                stats = memory.repair("cert", eps=0.2, delta=float(arg), rho=self.rho, cert_norm="cell")
            elif kind == "bexact":                # exact repair, bit-identical to never seeing the events
                stats = memory.repair("exact", batch_exact=True)
            elif kind == "replay":
                stats = memory.repair("replay")
            else:
                stats = memory.repair(kind, eps=float(arg) if kind == "eps" else 0.0)
        return cost_of(stats, time.perf_counter() - started, extra)

    def statistics(self, memory, store, now):
        """[2, users]: per user, the average link score and the average cosine between memories over the user's pairs
        (as float32)."""
        score = score_pairs(self.model, memory, store, self.table, self.pair_u, self.pair_v, now).double().numpy()
        cosine = torch.nn.functional.cosine_similarity(memory.memory[self.pair_u], memory.memory[self.pair_v], dim=1,
                                                       eps=1e-12).double().numpy()
        per_user = np.stack([np.bincount(self.pair_owner, score, minlength=self.n_users),
                             np.bincount(self.pair_owner, cosine, minlength=self.n_users)]) / self.pairs_per_user
        return per_user.astype(np.float32).astype(np.float64)

    def log_request(self, r, request, selected, deleted, costs, store_sec, memories, pre):
        """The target's record of a single request: its users and events, the cost of each method, and the checks
        against bit-exact repair and against a replay of the same request."""
        e = dict(request=r + 1, step=request, users=int(np.unique(self.owner[selected]).size), events=int(deleted.numel()),
                 k0=int(self.step[deleted].min()), store_sec=store_sec, methods=costs)
        if "bexact" in memories:
            bexact = memories["bexact"]
            for m in self.methods:
                costs[m]["maxdiff_bexact"] = maxdiff(memories[m], bexact)
            pre.count_changed = False
            pre.edit(delete=deleted)
            started = time.perf_counter()
            stats = pre.repair("replay")
            sec = time.perf_counter() - started
            e["replay"] = dict(recomputed=int(stats.recomputed), window_updates=int(stats.window_updates), sec=sec,
                               k0=int(stats.k0), bitequal_bexact=same(pre, bexact), maxdiff_bexact=maxdiff(pre, bexact))
            if "exact" in memories:
                e["replay"]["maxdiff_exact"] = maxdiff(pre, memories["exact"])
                e["replay"]["bitequal_exact"] = same(pre, memories["exact"])
                e["maxdiff_exact_bexact"] = maxdiff(memories["exact"], bexact)
        for m in self.methods:
            if m.startswith("cert"):
                costs[m]["cert_sup"] = float(memories[m].cert_sup)
                if "exact" in memories:
                    costs[m]["maxdiff_exact"] = maxdiff(memories[m], memories["exact"])
        print(f"[{time.time() - self.started:.0f}s] target request {r + 1}/{self.R} at step {request}: {e['users']} users, "
              f"{e['events']} events from step {e['k0']} | "
              + ", ".join(f"{m} {c['recomputed']}/{c['window_updates']} {c['sec']:.2f}s" for m, c in costs.items())
              + (f" | replay {e['replay']['recomputed']} {e['replay']['sec']:.2f}s bit-equal to bexact "
                 f"{e['replay']['bitequal_bexact']}" if "replay" in e else "")
              + (f" | exact-bexact {e['maxdiff_exact_bexact']:.1e}" if "maxdiff_exact_bexact" in e else "")
              + "".join(f" | {m} sup {c['cert_sup']:.4f} vs exact {c.get('maxdiff_exact', float('nan')):.4f}"
                        for m, c in costs.items() if "cert_sup" in c), flush=True)
        return e

    def batched_replay(self, observed, memories):
        """For R > 1, the target: all requests deferred to a single replay at the end, starting from the memory of
        'store'."""
        all_deleted = torch.sort(self.deleted[torch.from_numpy(observed[self.owner])]).values
        replayed = self.fresh().copy_state_from(memories["store"])
        replayed.count_changed = False
        replayed.edit(delete=all_deleted)
        started = time.perf_counter()
        stats = replayed.repair("replay")
        sec = time.perf_counter() - started
        record = dict(events=int(all_deleted.numel()), k0=int(stats.k0), recomputed=int(stats.recomputed),
                      window_updates=int(stats.window_updates), sec=sec)
        if "bexact" in memories:
            record.update(bitequal_bexact=same(replayed, memories["bexact"]),
                          maxdiff_bexact=maxdiff(replayed, memories["bexact"]))
        if "exact" in memories:
            record["maxdiff_exact"] = maxdiff(replayed, memories["exact"])
            record["bitequal_exact"] = same(replayed, memories["exact"])
        print(f"[{time.time() - self.started:.0f}s] one batched replay at the end: {record['recomputed']} updates from step "
              f"{record['k0']}, {sec:.2f}s, bit-equal to bexact {record.get('bitequal_bexact')}", flush=True)
        return record

    def world(self, observed, log=None):
        """A single world: the users ``observed`` are observed and deleted at their requests, the others are never
        observed. Returns the per-user statistics of each method after the last request, the memories and the
        neighbour store. With ``log`` (for the target), also the costs and checks of every request, and for R > 1 a
        single batched replay at the end."""
        S = self.S
        hidden = self.removed.clone()
        hidden[self.deleted[torch.from_numpy(~observed[self.owner])]] = True
        memory = self.fresh().copy_state_from(self.warm)
        store = self.history_store.clone()
        memories, previous_step, previous_end = None, 0, S.test0
        for r, (request, end) in enumerate(zip(self.requests, self.ends)):
            visible = [events[~hidden[events]] for events in self.step_events[previous_step:request]]
            if memories is None:                  # all methods share one memory before the first request
                for events in visible:
                    memory.advance(events)
                memories = {m: self.fresh().copy_state_from(memory) for m in self.methods}
            else:
                for m in self.methods:
                    for events in visible:
                        memories[m].advance(events)
            seen = torch.arange(previous_end, end)
            store.insert(seen[~hidden[seen]])
            previous_step, previous_end = request, end
            selected = observed[self.owner] & (self.request_of == r)
            deleted = torch.sort(self.deleted[torch.from_numpy(selected)]).values
            if deleted.numel() == 0:
                if log is not None:
                    log["requests"].append(dict(request=r + 1, step=request, users=0, events=0))
                continue
            started = time.perf_counter()
            store.remove(deleted)
            store_sec = time.perf_counter() - started
            pre = self.fresh().copy_state_from(memories["bexact"]) if log is not None and "bexact" in memories else None
            costs = {m: self.delete(m, memories[m], store, deleted, int(self.grid.T[request])) for m in self.methods}
            if log is not None:
                log["requests"].append(self.log_request(r, request, selected, deleted, costs, store_sec, memories, pre))
                del pre
        if log is not None and self.R > 1 and "store" in memories:
            log["batched_replay"] = self.batched_replay(observed, memories)
        now = int(self.grid.T[self.requests[-1]])
        return {m: self.statistics(memories[m], store, now) for m in self.methods}, memories, store


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Likelihood-ratio membership audit of user-level deletion.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--users", choices=("returning", "new"), default="returning")
    p.add_argument("--requests", type=int, default=1, help="number of deletion requests R")
    p.add_argument("--K", type=int, default=None, help="users per group (default min(300, |candidates| // 2))")
    p.add_argument("--bq", type=int, default=200)
    p.add_argument("--jdel", type=float, default=0.5, help="R = 1: request step / J")
    p.add_argument("--shadows", type=int, default=None, help="default 64 on wikipedia and mooc, 32 otherwise")
    p.add_argument("--methods", default=None, help=f"default {METHODS_ONE} (R = 1), {METHODS_REP}[,cert:0.02] (R > 1), "
                                                    f"{METHODS_BLOCK} (--block)")
    p.add_argument("--block", type=int, default=0, help="B > 0: block-invariant memories with B-row kernel calls (0 = off)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--tag", default="", help="suffix of the output file name (e.g. smoke)")
    return p.parse_args()


def summarize(audit, results, log, checks, started):
    """JSON record of the run."""
    args, R = audit.args, audit.R
    requests = [q for q in log["requests"] if q.get("events")]
    total = lambda part, key: sum(part(q)[key] for q in requests)
    repair_cost = {m: dict(recomputed=total(lambda q: q["methods"][m], "recomputed"),
                           window_updates=total(lambda q: q["methods"][m], "window_updates"),
                           sec=total(lambda q: q["methods"][m], "sec")) for m in audit.methods}
    if requests and "replay" in requests[0]:
        repair_cost["replay"] = dict(recomputed=total(lambda q: q["replay"], "recomputed"),
                                     window_updates=total(lambda q: q["replay"], "window_updates"),
                                     sec=total(lambda q: q["replay"], "sec"))
    n_events, n_pairs, n_a = audit.events_per_user, audit.pairs_per_user, len(audit.A)
    return dict(config=vars(args), methods_run=audit.methods, J=audit.J, request_steps=audit.requests,
                request_ends=audit.ends, shadows=audit.n_shadows,
                candidates=dict(returning=int(audit.returning.sum()), new=int(audit.new.sum()), used=int(len(audit.candidates)),
                                per_request=np.bincount(audit.assign[audit.candidates], minlength=R).tolist()),
                K=int(audit.K), users_A=int(len(audit.A)), users_B=int(len(audit.B)),
                users_A_per_request=np.bincount(audit.assign[audit.A], minlength=R).tolist(),
                users_B_per_request=np.bincount(audit.assign[audit.B], minlength=R).tolist(),
                deleted_events=int(n_events[:n_a].sum()), hidden_events_B=int(n_events[n_a:].sum()),
                events_per_user=dict(mean=float(n_events.mean()), median=float(np.median(n_events)), max=int(n_events.max())),
                pairs=int(len(audit.pair_keys)), pairs_per_user=dict(mean=float(n_pairs.mean()), median=float(np.median(n_pairs)),
                                                                     max=int(n_pairs.max())),
                removed_later_events=int(audit.removed.sum()), tested=int(audit.tested.sum()), repair_cost=repair_cost,
                requests=log["requests"], batched_replay=log["batched_replay"], checks=checks, methods=results,
                wall_sec=time.time() - started)


def main():
    """Run the user-level deletion audit (with one or several requests) for each method and write the JSON record
    (results/lira_users/, or results/lira_users_rep/ when requests repeat)."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    audit = UserAudit(args, started)
    print(f"[{time.time() - started:.0f}s] {args.data}: {len(audit.candidates)} candidate {args.users} users "
          f"({int(audit.returning.sum())} returning, {int(audit.new.sum())} new), {len(audit.A)} + {len(audit.B)} selected "
          f"with {int(audit.events_per_user.sum())} window events ({int(audit.events_per_user[:len(audit.A)].sum())} of A) "
          f"and {len(audit.pair_keys)} pairs, {int(audit.removed.sum())} later events removed; requests at steps "
          f"{audit.requests} of {audit.J}; {audit.n_shadows} shadows", flush=True)
    audit.prepare()
    methods, n_users, n_shadows = audit.methods, audit.n_users, audit.n_shadows
    log = dict(requests=[], batched_replay=None)
    target, target_memories, target_store = audit.world(np.r_[np.ones(len(audit.A), bool), np.zeros(len(audit.B), bool)], log)
    print(f"[{time.time() - started:.0f}s] target done", flush=True)
    rng = np.random.default_rng(1000 + args.seed)
    inside = np.zeros((n_shadows, n_users), bool)
    shadow_stats = {m: np.zeros((n_shadows, 2, n_users)) for m in methods}
    checks = dict(shadows=n_shadows, store_equal_worlds=0)
    exactish = [m for m in ("exact", "bexact") if m in methods]
    for m in exactish:
        checks[f"{m}_bitequal_worlds"] = 0
    for r in range(n_shadows):
        inside[r] = rng.random(n_users) < 0.5
        stats, memories, store = audit.world(inside[r])
        for m in methods:
            shadow_stats[m][r] = stats[m]
        for m in exactish:                        # after bit-exact deletion all worlds are one and the same
            checks[f"{m}_bitequal_worlds"] += int(same(memories[m], target_memories[m]))
        checks["store_equal_worlds"] += int(torch.equal(store.e_id, target_store.e_id) and torch.equal(store.nbr, target_store.nbr))
        del memories, store
        if r % 8 == 7 or r == n_shadows - 1:
            print(f"[{time.time() - started:.0f}s] shadow {r + 1}/{n_shadows}", flush=True)
    results = {}
    for m in methods:
        results[m] = out = lira(shadow_stats[m], inside, target[m], audit.y, audit.tested)
        print(f"{m:>9s}: LiRA logit AUC {out['logit']['auc']:.3f} (TPR@1%FPR {out['logit']['tpr1']:.3f}) | LiRA cosine AUC "
              f"{out['cosine']['auc']:.3f} (TPR@1% {out['cosine']['tpr1']:.3f}) | raw logit AUC {out['raw_logit_auc']:.3f}",
              flush=True)
    requests = [q for q in log["requests"] if q.get("events")]
    for m in exactish:                            # at chance by construction: each statistic is equal for A and B
        checks[f"{m}_chance"] = bool(all(results[m][f]["auc"] == 0.5 and results[m][f]["in_out_gap"] == 0.0
                                         for f in ("logit", "cosine")))
    if requests and "replay" in requests[0]:
        checks["replay_bitequal_bexact"] = bool(all(q["replay"]["bitequal_bexact"] for q in requests))
        if "bitequal_exact" in requests[0]["replay"]:
            checks["replay_bitequal_exact"] = bool(all(q["replay"]["bitequal_exact"] for q in requests))
    if requests and "maxdiff_exact_bexact" in requests[0]:
        checks["maxdiff_exact_bexact"] = max(q["maxdiff_exact_bexact"] for q in requests)
    if log["batched_replay"] is not None:
        for m in exactish:
            checks[f"batched_replay_bitequal_{m}"] = log["batched_replay"][f"bitequal_{m}"]
    print("checks: " + json.dumps(checks), flush=True)
    summary = summarize(audit, results, log, checks, started)
    folder = paths.RESULTS / ("lira_users" if audit.R == 1 else "lira_users_rep")
    folder.mkdir(parents=True, exist_ok=True)
    name = ("lira_users_" + args.model.removeprefix("tgn_") + ("" if f"_s{args.seed}" in args.model else f"_p{args.seed}")
            + ("_new" if args.users == "new" else "") + (f"_R{audit.R}" if audit.R > 1 else "")
            + (f"_block{args.block}" if args.block > 0 else "") + (f"_{args.tag}" if args.tag else ""))
    with open(folder / f"{name}.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"done in {time.time() - started:.0f}s -> {folder / name}.json", flush=True)


if __name__ == "__main__":
    main()
