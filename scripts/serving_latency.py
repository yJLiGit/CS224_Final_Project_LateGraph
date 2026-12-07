"""Serving cost on this CPU: how long it takes to score link queries with a memory-based TGN and with DyGFormer.

  python scripts/serving_latency.py --data wikipedia reddit mooc --threads 4

At the start of the test period (memories and histories built from the training and validation events), the script
scores batches of 200 queries, each against its true destination and 100 random ones (20,200 pairs per batch, as in
the streaming evaluation). It does so with TGN (memory lookup, one TransformerConv layer over the last 10 neighbours,
link predictor) and with DyGFormer (its neighbour sequences, the co-occurrence encoding and a Transformer of two
layers). It also times TGN's memory update for a step of 200 events (only the update, starting from a copy of the
memory made outside the timed region), and the scoring time of this repository's models without a memory
(GraphMixer-like and TGAT-like) through TGN's code path. Times are medians over repetitions after a warm-up. Writes
results/serving_v2/latency_<data>.json (results/serving holds an earlier run).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                                   # noqa: E402
from lategraph.data import load                                               # noqa: E402
from lategraph.dygformer import DyGFormer, HistoryStore                       # noqa: E402
from lategraph.memory import EventTable                                       # noqa: E402
from lategraph.model import load_checkpoint                                   # noqa: E402
from lategraph.stream import score_pairs, warm_start                          # noqa: E402


def score_pairs_mixer(model, mem, store, events, q_src, q_dst, now):
    """GraphMixer reads only the queried nodes' own links, so only those nodes are encoded (score_pairs encodes every
    node of the one-hop subgraph, which TGN's attention layer needs but the mixer does not)."""
    n_id = torch.cat([q_src, q_dst]).unique()
    all_id, edge_index, e_id = store(n_id)
    position = torch.full((mem.num_nodes,), -1, dtype=torch.long)
    position[n_id] = torch.arange(n_id.numel())
    centre = position[all_id[edge_index[1]]]
    z = model.mixer(n_id.numel(), torch.stack([edge_index[0], centre]), events.t[e_id], events.msg[e_id], now)
    if model.cfg.node_emb:
        z = z + model.node_emb(n_id).to(z.dtype)
    return model.score(z[position[q_src]], z[position[q_dst]])


def timed(f, reps):
    """Median time of ``reps`` calls of f, after one warm-up call."""
    f()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def timed_updates(memory, copy, events, reps, journaled):
    """Median time of the memory update of one step (journaled: keeping the journal that repair needs), each run
    starting from a fresh copy of ``memory`` made outside the timed region; the first of the reps + 1 runs is a
    warm-up."""
    times = []
    for _ in range(reps + 1):
        copy.copy_state_from(memory)
        if journaled:
            copy.journal, copy.step = {}, 0
        t0 = time.perf_counter()
        (copy.advance if journaled else copy.apply)(events)
        times.append(time.perf_counter() - t0)
    return float(np.median(times[1:]))


@torch.no_grad()
def run(name, reps, threads):
    """Time every model on one dataset and write results/serving_v2/latency_<name>.json."""
    torch.set_num_threads(threads)
    S = load(name)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    step[S.test0:] = 0
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    queries = torch.arange(S.test0, S.test0 + 200)
    n_items = S.dst_max - S.dst_min + 1
    negatives = (S.dst[queries].view(-1, 1) - S.dst_min
                 + torch.randint(1, n_items, (200, 100), generator=torch.Generator().manual_seed(0))) % n_items + S.dst_min
    candidates = torch.cat([S.dst[queries].view(-1, 1), negatives], 1).reshape(-1)
    sources = S.src[queries].repeat_interleave(101)
    now = int(S.t[S.test0])
    out = dict(data=name, threads=threads, queries=200, candidates=101)
    model = load_checkpoint(paths.CKPT / f"tgn_{name}_s0.pt")
    model.eval()
    memory, store = warm_start(model, S, table)
    out["tgn_score_batch_sec"] = timed(lambda: score_pairs(model, memory, store, table, sources, candidates, now), reps)
    step_events = torch.arange(S.test0, S.test0 + 200)
    copy = type(memory).from_trained(model.memory, table)
    out["tgn_step_update_sec"] = timed_updates(memory, copy, step_events, reps, journaled=False)
    out["tgn_step_journaled_sec"] = timed_updates(memory, copy, step_events, reps, journaled=True)
    # this repository's models without a memory, scored through the same code path (node embeddings computed once for
    # each node of the batch, then the link predictor on every pair): GraphMixer-like ('mixer') and TGAT-like ('nomem')
    for kind in ("mixer", "nomem"):                   # blog's test-AP model (seeds 0-2) if present, else DyGLib's
        for tag in (f"tgn_{name}_s0_{kind}", f"tgn_{name}_s0_{kind}_k20_dyglib"):
            if not (paths.CKPT / f"{tag}.pt").exists():
                continue
            other = load_checkpoint(paths.CKPT / f"{tag}.pt")
            other.eval()
            other_memory, other_store = warm_start(other, S, table)
            out[f"{kind}_model"] = tag
            score = lambda: score_pairs(other, other_memory, other_store, table, sources, candidates, now)
            out[f"{kind}_score_batch_sec"] = timed(score, reps)
            if kind == "mixer":                       # the mixer's faster path, giving the same scores
                fast = lambda: score_pairs_mixer(other, other_memory, other_store, table, sources, candidates, now)
                out["mixer_fast_max_abs_diff"] = float((score() - fast()).abs().max())
                out["mixer_score_batch_sec_subgraph"] = out["mixer_score_batch_sec"]
                out["mixer_score_batch_sec"] = timed(fast, reps)
            break
    checkpoint = torch.load(paths.CKPT / f"dygformer_{name}_s0.pt", map_location="cpu", weights_only=False)
    dygformer = DyGFormer(checkpoint["msg_dim"], checkpoint["L"], checkpoint["P"])
    dygformer.load_state_dict(checkpoint["state"])
    dygformer.eval()
    history = HistoryStore(S.src, S.dst, S.t, S.num_nodes, checkpoint["L"] - 1)
    history.insert(torch.arange(S.test0))
    times = torch.full((candidates.numel(),), now, dtype=torch.long)
    out["dyg_score_batch_sec"] = timed(lambda: torch.cat([dygformer(history, S.t, S.msg, sources[i:i + 4000],
                                                                    candidates[i:i + 4000], times[i:i + 4000])
                                                          for i in range(0, candidates.numel(), 4000)]), reps)
    out["dyg_L"], out["dyg_P"] = checkpoint["L"], checkpoint["P"]
    out["ratio_score"] = out["dyg_score_batch_sec"] / out["tgn_score_batch_sec"]
    for kind in ("mixer", "nomem"):
        if f"{kind}_score_batch_sec" in out:
            out[f"ratio_score_{kind}"] = out["dyg_score_batch_sec"] / out[f"{kind}_score_batch_sec"]
    print(f"{name}: one batch of 200 x 101 pairs: TGN {1e3 * out['tgn_score_batch_sec']:.0f} ms, DyGFormer "
          f"{1e3 * out['dyg_score_batch_sec']:.0f} ms ({out['ratio_score']:.0f}x); TGN memory update of a 200-event step "
          f"{1e3 * out['tgn_step_update_sec']:.2f} ms; " + ", ".join(f"{k} {1e3 * out[k + '_score_batch_sec']:.0f} ms"
                                                               for k in ("mixer", "nomem") if k + "_score_batch_sec" in out),
          flush=True)
    folder = paths.RESULTS / "serving_v2"                # the earlier run is in results/serving
    folder.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(folder / f"latency_{name}.json", "w"), indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serving cost of TGN, the memory-free models and DyGFormer.")
    parser.add_argument("--data", nargs="+", default=["wikipedia", "reddit", "mooc"])
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args()
    for data in arguments.data:
        run(data, arguments.reps, arguments.threads)
