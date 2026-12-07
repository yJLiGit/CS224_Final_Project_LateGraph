"""Train DyGFormer, the baseline without a memory, and evaluate it with the same protocol as the TGN models.

  python scripts/train_dygformer.py --data wikipedia --seed 0 --epochs 10 --threads 4

Training uses chronological batches of 200 training events with one random negative destination per positive, BCE and
Adam at 1e-4; the history store holds all events before the batch. The weights with the best validation AP are kept
(fixed negatives, as in lategraph/train.py). The test, with those weights and the history replayed, reports (1) test
AP with one random negative per positive (fixed seed, the negatives of scripts/eval_test_ap.py), and (2) the MRR of
the streaming evaluation with every event on time ('oracle'), against the 100 random and 100 historical negatives
that scripts/run_stream.py uses for this seed, on a fixed sample of at most --mrr_queries queries per step (the TGN
models are compared on these same queries). Writes results/dygformer/<tag>.json and the checkpoint
$LATEGRAPH_HOME/checkpoints/<tag>.pt.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                                   # noqa: E402
from lategraph.data import load                                               # noqa: E402
from lategraph.delays import arrival_times, make_delays                       # noqa: E402
from lategraph.dygformer import CONFIG, DyGFormer, HistoryStore               # noqa: E402
from lategraph.stream import make_setup, sample_negatives                     # noqa: E402

TEST_NEG_SEED = 54321                     # test negatives, as in scripts/eval_test_ap.py
VAL_NEG_SEED = 12345                      # validation negatives, as in lategraph/train.py


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Train and evaluate DyGFormer.")
    p.add_argument("--data", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--P", type=int, default=None)
    p.add_argument("--L", type=int, default=None)
    p.add_argument("--mrr_queries", type=int, default=40, help="queries per test step for the MRR (fixed sample)")
    p.add_argument("--time_init", default="torch", choices=["torch", "dyglib"], help="time-encoder frequencies: PyTorch's "
                   "default initialisation, or DyGLib's 10^(-9 i / (d - 1)) (trained in both cases); tag suffix _dyglib")
    p.add_argument("--patience", type=int, default=None, help="stop after this many epochs without a better validation AP")
    return p.parse_args()


class Run:
    """DyGFormer on a single stream: training, validation and test AP over chronological batches of 200 events."""

    def __init__(self, S, model):
        self.S, self.model = S, model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        self.bce = torch.nn.BCEWithLogitsLoss()

    def batches(self, history, lo, hi, train, negatives):
        """A single pass over events lo..hi-1 in batches of 200: each batch is scored against one random negative
        destination and then added to ``history``. With ``train`` the model learns from each batch; otherwise the
        mean AP over the batches is returned."""
        S, model = self.S, self.model
        aps = []
        for b in range(lo, hi, 200):
            events = torch.arange(b, min(b + 200, hi))
            src, dst, t = S.src[events], S.dst[events], S.t[events]
            negative = torch.randint(S.dst_min, S.dst_max + 1, (events.numel(),), generator=negatives)
            if train:
                self.optimizer.zero_grad()
                positive_logit, negative_logit = model(history, S.t, S.msg, src, dst, t), model(history, S.t, S.msg, src, negative, t)
                loss = self.bce(positive_logit, torch.ones_like(positive_logit)) + \
                    self.bce(negative_logit, torch.zeros_like(negative_logit))
                loss.backward()
                self.optimizer.step()
            else:
                with torch.no_grad():
                    positive_logit = model(history, S.t, S.msg, src, dst, t)
                    negative_logit = model(history, S.t, S.msg, src, negative, t)
                labels = np.r_[np.ones(events.numel()), np.zeros(events.numel())]
                aps.append(average_precision_score(labels, torch.cat([positive_logit, negative_logit]).numpy()))
            history.insert(events)
        return None if train else float(np.mean(aps))


def streaming_mrr(S, model, L, seed, queries_per_step):
    """MRR with all events on time against the 100 random and 100 historical negatives of run_stream.py, on a fixed
    sample of queries per step. Returns (query events, reciprocal ranks against random negatives, against historical
    ones)."""
    setup = make_setup(S, arrival_times(S, make_delays(S, "rand", seed=seed)), bq=200)
    negatives_random, negatives_historical = sample_negatives(S, setup, seed=1234 + seed)
    history = HistoryStore(S.src, S.dst, S.t, S.num_nodes, L - 1)
    history.insert(torch.arange(S.test0))
    pick_gen = torch.Generator().manual_seed(77)
    queries, rr_random, rr_historical = [], [], []
    for j in range(setup.grid.J):
        events = setup.queries[j]
        if events.numel():
            pick = torch.randperm(events.numel(), generator=pick_gen)[:queries_per_step]
            q = events[pick]
            candidates = torch.cat([S.dst[q].view(-1, 1), negatives_random[j][pick], negatives_historical[j][pick]], 1)
            n_q, n_c = candidates.shape
            now = torch.full((n_q * n_c,), int(setup.grid.T[j]), dtype=torch.long)
            sources, flat = S.src[q].repeat_interleave(n_c), candidates.reshape(-1)
            with torch.no_grad():                                   # 4,000 pairs per chunk
                logits = torch.cat([model(history, S.t, S.msg, sources[i:i + 4000], flat[i:i + 4000], now[i:i + 4000])
                                    for i in range(0, n_q * n_c, 4000)]).view(n_q, n_c)
            positive, random_neg, historical_neg = logits[:, :1], logits[:, 1:101], logits[:, 101:]
            rr_random.append((1.0 / (1 + (random_neg > positive).sum(1) + 0.5 * (random_neg == positive).sum(1))).numpy())
            rr_historical.append((1.0 / (1 + (historical_neg > positive).sum(1)
                                         + 0.5 * (historical_neg == positive).sum(1))).numpy())
            queries.append(q.numpy())
        history.insert(setup.batches[j])                            # all events of the step, on time
    return np.concatenate(queries), np.concatenate(rr_random), np.concatenate(rr_historical)


def main():
    """Train DyGFormer, keep the epoch with the highest validation AP, and write its test AP and its streaming MRR."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    started = time.time()
    S = load(args.data)
    P, L = CONFIG.get(args.data, (1, 32))
    P, L = args.P or P, args.L or L
    tag = f"dygformer_{args.data}_s{args.seed}" + ("_dyglib" if args.time_init == "dyglib" else "")
    model = DyGFormer(S.msg_dim, L, P)
    if args.time_init == "dyglib":
        with torch.no_grad():
            model.time_w.weight.copy_((1.0 / 10 ** torch.linspace(0, 9, model.time_dim)).view(-1, 1))
            model.time_w.bias.zero_()
    run = Run(S, model)
    best, best_epoch, best_state, history = -1.0, None, None, []
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.time()
        store = HistoryStore(S.src, S.dst, S.t, S.num_nodes, L - 1)
        model.train()
        run.batches(store, 0, S.val0, True, torch.Generator().manual_seed(1000 * args.seed + epoch))
        model.eval()
        val_ap = run.batches(store, S.val0, S.test0, False, torch.Generator().manual_seed(VAL_NEG_SEED))
        history.append(dict(epoch=epoch, val_ap=val_ap, sec=time.time() - epoch_started))
        print(f"{tag} ep {epoch:02d} val AP {val_ap:.4f} ({time.time() - epoch_started:.0f}s)", flush=True)
        if val_ap > best:
            best, best_epoch = val_ap, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if args.patience is not None and epoch - best_epoch >= args.patience:
            print(f"no better validation AP for {args.patience} epochs: stop after {epoch} epochs", flush=True)
            break
    model.load_state_dict(best_state)
    model.eval()
    torch.save(dict(state=best_state, P=P, L=L, msg_dim=S.msg_dim, meta=dict(best_val_ap=best, best_epoch=best_epoch)),
               paths.CKPT / f"{tag}.pt")
    # test AP: history = training and validation events, then the test period, one batch at a time
    store = HistoryStore(S.src, S.dst, S.t, S.num_nodes, L - 1)
    store.insert(torch.arange(S.test0))
    test_ap = run.batches(store, S.test0, S.num_events, False, torch.Generator().manual_seed(TEST_NEG_SEED))
    print(f"[{time.time() - started:.0f}s] {tag}: best val AP {best:.4f} (epoch {best_epoch}), test AP {test_ap:.4f}",
          flush=True)
    queries, rr_random, rr_historical = streaming_mrr(S, model, L, args.seed, args.mrr_queries)
    out = dict(config=vars(args), P=P, L=L, best_val_ap=best, best_epoch=best_epoch, test_ap=test_ap, history=history,
               mrr_queries=int(queries.size), mrr_rand=float(rr_random.mean()), mrr_hist=float(rr_historical.mean()),
               query_event=queries.tolist(), rr_r=rr_random.tolist(), rr_h=rr_historical.tolist(),
               wall_sec=time.time() - started)
    folder = paths.RESULTS / "dygformer"
    folder.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(folder / f"{tag}.json", "w"))
    print(f"[{time.time() - started:.0f}s] {tag}: MRR (oracle, {queries.size} queries) random {rr_random.mean():.4f}, "
          f"historical {rr_historical.mean():.4f}")


if __name__ == "__main__":
    main()
