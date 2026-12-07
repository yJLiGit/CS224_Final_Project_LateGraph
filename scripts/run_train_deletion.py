"""Deleting events from the training period, which are remembered by the weights as well as by the memory.

Design. The candidates are pairs (u, v) whose events all lie in the training period and whose user has at least 3
other events before the test period. A random half (A) is trained on and processed; the other half (B) is taken out of
the training data and the stream (never seen). At the start of deployment (the first test step) the A pairs have to be
forgotten. Methods:
  none      weights trained with A, memory with A, neighbour list with A (nothing is deleted)
  store     delete only from the log and the neighbour store
  memory    exact repair of the memory with the weights unchanged: unlearning of the memory only
  finetune  repair of the memory plus one epoch of fine-tuning the weights on the data without A (approximate
            unlearning of the weights)
  retrain   train from scratch without A and rebuild the memory (exact unlearning, the reference)
The attacks are those of run_deletion.py (link score, rank of v among all items, memory probe with 5-fold
cross-validation) at the first test step, and utility is the MRR over the following 50 steps. The cost of repairing
the memory is its cone in the (journaled) history.

  python scripts/run_train_deletion.py --data wikipedia --seed 0

Writes results/train_deletion/tgn_<data>_s<seed>_trdel[_recent<r>][_nemb].json. The trained models are saved as
checkpoints (<tag>_full, <tag>_retrain) and reused by later runs.
"""
import argparse
import copy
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
from lategraph import paths                                              # noqa: E402
from lategraph.data import BatchGrid, load                               # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory            # noqa: E402
from lategraph.model import TGNConfig, load_checkpoint                   # noqa: E402
from lategraph.neighbors import TimeOrderedNeighborStore                 # noqa: E402
from lategraph.stream import score_pairs                                 # noqa: E402
from lategraph.train import train_tgn                                    # noqa: E402


def auc(a, b):
    """ROC AUC of the scores a (members) against the scores b (non-members)."""
    return float(roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b]))


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Deleting training-period events: memory repair against retraining.")
    p.add_argument("--data", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--K", type=int, default=500)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--ft_epochs", type=int, default=1)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--mrr_steps", type=int, default=50)
    p.add_argument("--out", default=None)
    p.add_argument("--recent", type=float, default=0.0,
                   help="only pairs whose events all lie in the last `recent` share of the training period (e.g. 0.2)")
    p.add_argument("--node_emb", action="store_true", help="TGNs with a learned static embedding per node (tag suffix _nemb)")
    return p.parse_args()


def training_pairs(S, K, recent, rng):
    """Candidate pairs (all events in the training period, a user with at least 3 other events before the test
    period; with ``recent``, only pairs that begin in the last part of the training period) and their split into A
    and B. Returns (candidates, A, B, the events of every pair)."""
    src, dst = S.src.numpy(), S.dst.numpy()
    pair_events, last = {}, {}
    for e in range(S.num_events):
        p = (int(src[e]), int(dst[e]))
        pair_events.setdefault(p, []).append(e)
        last[p] = e
    user_events = np.bincount(src[:S.test0], minlength=S.num_nodes)
    first_allowed = int((1 - recent) * S.val0) if recent else 0
    candidates = [p for p, events in pair_events.items()
                  if last[p] < S.val0 and events[0] >= first_allowed and user_events[p[0]] - len(events) >= 3]
    order = rng.permutation(len(candidates))[: 2 * min(K, len(candidates) // 2)]
    return candidates, [candidates[i] for i in order[0::2]], [candidates[i] for i in order[1::2]], pair_events


def train_models(args, S_full, S_without, config, tag):
    """Models trained with A (full) and without A (retrain), both saved as checkpoints and reused, and the model
    fine-tuned from full without A; plus the minutes each one took."""
    log = lambda message: print(message, flush=True)
    models, seconds = {}, {}
    for name, stream in (("full", S_full), ("retrain", S_without)):
        checkpoint = paths.CKPT / f"{tag}_{name}.pt"
        started = time.time()
        if checkpoint.exists():
            models[name] = load_checkpoint(checkpoint)
        else:
            models[name], _ = train_tgn(stream, copy.deepcopy(config), epochs=args.epochs, seed=args.seed,
                                        threads=args.threads, ckpt_path=checkpoint, log=log, meta=dict(tag=f"{tag}_{name}"))
        seconds[name] = time.time() - started
    started = time.time()
    models["finetune"], _ = train_tgn(S_without, copy.deepcopy(config), epochs=args.ft_epochs, seed=args.seed,
                                      threads=args.threads, log=log, init_state=models["full"].state_dict())
    seconds["finetune"] = time.time() - started
    return models, seconds


class History:
    """History (training and validation events) in fixed batches of 200 by position, used as the steps of a journal."""

    def __init__(self, S):
        self.S = S
        self.grid = BatchGrid(S.t, S.test0, 200)
        self.step = torch.full((S.num_events,), -1, dtype=torch.long)
        self.step[:S.test0] = torch.arange(S.test0) // 200 - (S.test0 + 199) // 200     # history steps < 0, in order
        self.test = torch.arange(S.test0, S.num_events)
        self.step[self.test] = self.grid.step_of_time(S.t[self.test])
        self.table = EventTable(S.src, S.dst, S.t, S.msg, self.step)
        self.batches = [torch.arange(b, min(b + 200, S.test0)) for b in range(0, S.test0, 200)]

    def memory(self, model, drop):
        """Memory of the model after the history without the events ``drop`` (same batches, hence the same batching)."""
        memory = RetroactiveTGNMemory.from_trained(model.memory, self.table)
        for batch in self.batches:
            memory.apply(batch[~drop[batch]])
        return memory

    def store(self, drop, n_neighbors):
        """Neighbour store of the history without the events ``drop``."""
        S = self.S
        store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, n_neighbors)
        store.rebuild_from((torch.arange(S.num_events) < S.test0) & ~drop)
        return store

    def journaled(self, model, drop):
        """Memory of the model after the history without ``drop``, journaled so that it can be repaired."""
        memory = RetroactiveTGNMemory.from_trained(model.memory, self.table)
        memory.step = int(self.step[0])
        for batch in self.batches:
            memory.advance(batch[~drop[batch]])
        return memory


def repair_cost(history, full, in_b, events_a, memory_state, A, pair_events, rng):
    """Cost of repairing the memory: the cone of deleting all A events in the journaled history, checked against the
    memory rebuilt without A, and the cone of deleting a single A pair at a time (100 random pairs)."""
    journaled = history.journaled(full, in_b)
    journaled.edit(delete=events_a)
    started = time.time()
    stats = journaled.repair("exact")
    seconds = time.time() - started
    max_abs = float((journaled.memory - memory_state.memory).abs().max())
    single = []
    one = RetroactiveTGNMemory.from_trained(full.memory, history.table)
    before = history.journaled(full, in_b)
    for i in rng.permutation(len(A))[:100]:
        one.copy_state_from(before)
        one.edit(delete=torch.tensor(pair_events[A[i]], dtype=torch.long))
        started = time.time()
        r = one.repair("exact")
        single.append((r.recomputed / max(r.window_updates, 1), r.recomputed, time.time() - started,
                       r.extra.get("visited_steps", 0), r.steps))
    return stats, seconds, max_abs, journaled.normal_updates, np.array(single)


def attacks(history, states, A, B, mrr_steps):
    """For each method: the attacks at the first test step and the MRR over the following steps."""
    S, table, grid, test, step = history.S, history.table, history.grid, history.test, history.step
    uA, vA = torch.tensor([p[0] for p in A]), torch.tensor([p[1] for p in A])
    uB, vB = torch.tensor([p[0] for p in B]), torch.tensor([p[1] for p in B])
    items = torch.arange(S.dst_min, S.dst_max + 1)
    now = int(grid.T[0])

    def features(model, memory, store, u, v):
        """Link scores of the pairs, plus the features of the probe."""
        score = score_pairs(model, memory, store, table, u, v, now).numpy()
        su, sv = memory.memory[u], memory.memory[v]
        cosine = torch.nn.functional.cosine_similarity(su, sv, dim=1, eps=1e-12)
        F = torch.cat([su * sv, (su - sv).abs(), cosine.view(-1, 1), su.norm(dim=1, keepdim=True),
                       sv.norm(dim=1, keepdim=True)], 1)
        return score, np.c_[F.numpy(), score]

    def rank_score(model, memory, store, u, v):
        """The negative of the number of items that score higher than v for u."""
        out = np.empty(len(u))
        for b in range(0, len(u), 100):
            uu, vv = u[b:b + 100], v[b:b + 100]
            scores = score_pairs(model, memory, store, table, uu.repeat_interleave(items.numel()), items.repeat(uu.numel()),
                                 now).view(len(uu), -1)
            out[b:b + 100] = -(scores > scores.gather(1, (vv - S.dst_min).view(-1, 1))).sum(1).numpy()
        return out

    negatives_gen = torch.Generator().manual_seed(4321)
    n_items = S.dst_max - S.dst_min + 1
    negatives = []
    for j in range(min(mrr_steps, grid.J)):
        batch = test[step[test] == j]
        negatives.append((batch, (S.dst[batch].view(-1, 1) - S.dst_min
                                  + torch.randint(1, n_items, (batch.numel(), 100), generator=negatives_gen)) % n_items
                          + S.dst_min))
    results = {}
    for method, (model, memory, store) in states.items():
        scoreA, FA = features(model, memory, store, uA, vA)
        scoreB, FB = features(model, memory, store, uB, vB)
        X, y = np.r_[FA, FB], np.r_[np.ones(len(FA)), np.zeros(len(FB))]
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        p = cross_val_predict(probe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        record = dict(logit=auc(scoreA, scoreB),
                      rank=auc(rank_score(model, memory, store, uA, vA), rank_score(model, memory, store, uB, vB)),
                      probe=float(roc_auc_score(y, p)))
        streaming = RetroactiveTGNMemory.from_trained(model.memory, table).copy_state_from(memory)
        streaming_store = store.clone()
        rr = []
        for batch, negative in negatives:
            if batch.numel():
                q_src, q_dst = S.src[batch], S.dst[batch]
                both = score_pairs(model, streaming, streaming_store, table, torch.cat([q_src, q_src.repeat_interleave(100)]),
                                   torch.cat([q_dst, negative.reshape(-1)]), int(grid.T[int(step[batch[0]])]))
                positive, others = both[:q_dst.numel()], both[q_dst.numel():].view(q_dst.numel(), -1)
                rr.append((1.0 / (1 + (others > positive.view(-1, 1)).sum(1)
                                  + 0.5 * (others == positive.view(-1, 1)).sum(1))).numpy())
                streaming.apply(batch)
                streaming_store.insert(batch)
        record["mrr"] = float(np.concatenate(rr).mean())
        results[method] = record
        print(f"{method:>9s}: logit {record['logit']:.3f} rank {record['rank']:.3f} probe {record['probe']:.3f} | "
              f"MRR {record['mrr']:.4f}", flush=True)
    return results


def main():
    """Train the models, delete group A with each method, run the attacks, and write the record."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    S = load(args.data)
    rng = np.random.default_rng(args.seed)
    candidates, A, B, pair_events = training_pairs(S, args.K, args.recent, rng)
    events_a = torch.tensor(sorted(e for p in A for e in pair_events[p]), dtype=torch.long)
    events_b = torch.tensor(sorted(e for p in B for e in pair_events[p]), dtype=torch.long)
    in_a = torch.zeros(S.num_events, dtype=torch.bool)
    in_a[events_a] = True
    in_b = torch.zeros(S.num_events, dtype=torch.bool)
    in_b[events_b] = True
    print(f"[{time.time() - started:.0f}s] {args.data}: {len(candidates)} candidate pairs; A {len(A)} pairs "
          f"({events_a.numel()} events), B {len(B)} pairs ({events_b.numel()} events)", flush=True)
    tag = f"tgn_{args.data}_s{args.seed}_trdel" + (f"_recent{args.recent:g}" if args.recent else "") + \
        ("_nemb" if args.node_emb else "")
    config = TGNConfig(node_emb=args.node_emb)
    models, train_sec = train_models(args, S.subset(~in_b, "full"), S.subset(~(in_a | in_b), "without A"), config, tag)
    print(f"[{time.time() - started:.0f}s] models ready (train min: "
          + ", ".join(f"{k} {v / 60:.1f}" for k, v in train_sec.items()) + ")", flush=True)
    history = History(S)
    full, neighbors = models["full"], config.n_neighbors
    states = {"none": (full, history.memory(full, in_b), history.store(in_b, neighbors)),
              "store": (full, history.memory(full, in_b), history.store(in_a | in_b, neighbors)),
              "memory": (full, history.memory(full, in_a | in_b), history.store(in_a | in_b, neighbors)),
              "finetune": (models["finetune"], history.memory(models["finetune"], in_a | in_b),
                           history.store(in_a | in_b, neighbors)),
              "retrain": (models["retrain"], history.memory(models["retrain"], in_a | in_b), history.store(in_a | in_b, neighbors))}
    stats, repair_sec, max_abs, history_updates, single = repair_cost(history, full, in_b, events_a, states["memory"][1], A,
                                                                      pair_events, rng)
    print(f"[{time.time() - started:.0f}s] memory repair: {stats.recomputed} recomputed updates of {stats.window_updates} in "
          f"the window ({history_updates} in the history), {repair_sec:.1f}s; max |repaired - rebuilt| = {max_abs:.2e}; one "
          f"pair at a time: median cone {100 * np.median(single[:, 0]):.2f}% of the updates since its first event, "
          f"{1000 * np.median(single[:, 2]):.0f} ms", flush=True)
    results = attacks(history, states, A, B, args.mrr_steps)
    summary = dict(config=vars(args), candidates=len(candidates), pairs_A=len(A), pairs_B=len(B), events_A=int(events_a.numel()),
                   events_B=int(events_b.numel()), train_minutes={k: v / 60 for k, v in train_sec.items()},
                   memory_repair=dict(recomputed=stats.recomputed, window_updates=stats.window_updates,
                                      history_updates=history_updates, sec=repair_sec, max_abs_vs_rebuild=max_abs,
                                      single_pair=dict(cone_frac_median=float(np.median(single[:, 0])),
                                                       recomputed_median=float(np.median(single[:, 1])),
                                                       sec_median=float(np.median(single[:, 2])),
                                                       visited_median=float(np.median(single[:, 3])),
                                                       window_steps_median=float(np.median(single[:, 4])))),
                   methods=results, wall_sec=time.time() - started)
    folder = paths.RESULTS / "train_deletion"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{args.out or tag}.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
