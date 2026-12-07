"""Exact counterfactual explanations: which past events does a TGN prediction rely on, and does attention reveal them?

For sampled test queries (u, v) at step j0, each of u's last C events is deleted in turn and the exact change in the
model's link score s(u, v) is measured (as if the deleted event had never happened: the memory is repaired exactly and
the event is taken out of the neighbour list). The two channels are also measured on their own:
  memory   only the memory is repaired (the event stays in the neighbour list)
  list     only the neighbour list loses the event (the memory keeps it)
  both     the complete deletion (= the exact influence of leaving that one event out)
These are compared with the attention weights of PyG's TransformerConv on u's neighbour edges (the usual
"explanation"), which can only ever see u's last k = 10 events.

  python scripts/run_influence.py --data wikipedia --model tgn_wikipedia_s0 --queries 200

Writes results/influence/influence_<model>.json (the summary) and influence_<model>_records.json (one record per
deleted event, analysed further by scripts/analyze_influence.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                                 # noqa: E402
from lategraph.data import BatchGrid, load                                  # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory               # noqa: E402
from lategraph.model import load_checkpoint                                 # noqa: E402
from lategraph.neighbors import TimeOrderedNeighborStore                    # noqa: E402
from lategraph.stream import score_pairs                                    # noqa: E402


@torch.no_grad()
def score_with_attention(model, mem, store, table, u: int, v: int, now: int):
    """Returns s(u, v) and the attention on u's incoming neighbour edges (averaged over heads) as {event id: weight}."""
    n_id = torch.tensor(sorted({u, v}))
    all_id, edge_index, e_id = store(n_id)
    position = torch.empty(mem.num_nodes, dtype=torch.long)
    position[all_id] = torch.arange(all_id.numel())
    z, (_, alpha) = model.gnn(mem.memory[all_id], mem.last_update[all_id], edge_index, table.t[e_id], table.msg[e_id],
                              return_attention=True)
    score = float(model.score(z[position[torch.tensor([u])]], z[position[torch.tensor([v])]]))
    into_u = (edge_index[1] == position[u]).nonzero().view(-1)     # TransformerConv adds no self-loops; edges in order
    return score, {int(e_id[i]): float(alpha[i].mean()) for i in into_u.tolist()}


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Exact leave-one-event-out influence against attention.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--queries", type=int, default=200)
    p.add_argument("--C", type=int, default=30)
    p.add_argument("--j0", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default=None)
    return p.parse_args()


def influences(model, S, table, memory, store, now, queries, user_events, C, started):
    """A record for every query and candidate event: the score change through each channel, plus the event's
    attention."""
    work = RetroactiveTGNMemory.from_trained(model.memory, table)
    records = []
    for qi, e_q in enumerate(queries):
        u, v = int(S.src[e_q]), int(S.dst[e_q])
        uu, vv = torch.tensor([u]), torch.tensor([v])
        s0, attention = score_with_attention(model, memory, store, table, u, v, now)
        for rank, e in enumerate(user_events[u][-C:][::-1]):              # last C events of u, most recent first
            event = torch.tensor([e])
            work.copy_state_from(memory)
            work.edit(delete=event)
            stats = work.repair("exact")
            store_without = store.clone()
            store_without.remove(event)
            s_memory = float(score_pairs(model, work, store, table, uu, vv, now))
            s_list = float(score_pairs(model, memory, store_without, table, uu, vv, now))
            s_both = float(score_pairs(model, work, store_without, table, uu, vv, now))
            records.append(dict(q=qi, u=u, v=v, e=e, rank=rank, item=int(S.dst[e]), same_item=int(S.dst[e]) == v,
                                age_h=(now - int(S.t[e])) / 3600, att=attention.get(e), in_list=e in attention,
                                d_mem=s0 - s_memory, d_list=s0 - s_list, d_both=s0 - s_both, cone=stats.recomputed))
        if qi % 50 == 49:
            print(f"[{time.time() - started:.0f}s] {qi + 1}/{len(queries)} queries", flush=True)
    return records


def analyse(records, n_queries, C):
    """Summary: the sources of the influence, and how closely attention follows it."""
    R = {k: np.array([r[k] for r in records], dtype=bool if k in ("in_list", "same_item") else float)
         for k in ("q", "rank", "d_mem", "d_list", "d_both", "in_list", "same_item", "age_h", "cone")}
    attention = np.array([r["att"] if r["att"] is not None else np.nan for r in records])
    total = np.abs(R["d_both"])
    out = dict(share_outside_list=float(total[~R["in_list"]].sum() / max(total.sum(), 1e-12)),    # unseen by attention
               share_memory_channel=float(np.abs(R["d_mem"]).sum()
                                          / max(np.abs(R["d_mem"]).sum() + np.abs(R["d_list"]).sum(), 1e-12)),
               additivity_err=float(np.median(np.abs(R["d_both"] - R["d_mem"] - R["d_list"]) / (total + 1e-9))))
    rho, top1, top_inside = [], [], []
    for qi in range(n_queries):
        listed = (R["q"] == qi) & R["in_list"]
        if listed.sum() >= 3:
            rho.append(spearmanr(attention[listed], total[listed]).statistic)
            top1.append(int(np.argmax(attention[listed]) == np.argmax(total[listed])))
        mine = R["q"] == qi
        top_inside.append(bool(R["in_list"][mine][np.argmax(total[mine])]))
    out["spearman_att_vs_influence_median"] = float(np.nanmedian(rho)) if rho else None
    out["top1_attention_is_top1_influence"] = float(np.mean(top1)) if top1 else None
    out["top1_influence_inside_list"] = float(np.mean(top_inside))
    out["mean_abs_influence_by_rank"] = [float(total[R["rank"] == r].mean()) for r in range(C)]
    out["mean_abs_mem_by_rank"] = [float(np.abs(R["d_mem"])[R["rank"] == r].mean()) for r in range(C)]
    out["mean_abs_list_by_rank"] = [float(np.abs(R["d_list"])[R["rank"] == r].mean()) for r in range(C)]
    out["same_item_mean_abs"] = float(total[R["same_item"]].mean()) if R["same_item"].any() else None
    out["other_item_mean_abs"] = float(total[~R["same_item"]].mean())
    out["median_cone"] = float(np.median(R["cone"]))
    return out


def main():
    """Measure the influence for sampled queries and write the summary and the records."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    S = load(args.data)
    model = load_checkpoint(paths.CKPT / f"{args.model}.pt")
    assert model.cfg.emb == "attn", "the attention comparison needs the standard TGN embedding"
    grid = BatchGrid(S.t, S.test0, 200)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    j0 = int(args.j0 * grid.J)
    memory = RetroactiveTGNMemory.from_trained(model.memory, table)
    memory.warmup(0, S.test0)
    for j in range(j0):                                          # journal spans the test period up to j0
        memory.advance(test[step[test] == j])
    store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, model.cfg.n_neighbors)
    seen = torch.arange(S.num_events) < S.test0
    seen[test[step[test] < j0]] = True
    store.rebuild_from(seen)
    now = int(grid.T[j0])
    # queries: step-j0 events whose user has at least C events inside the journaled window (so all can be repaired)
    user_events = {}
    for e in test[(step[test] >= 0) & (step[test] < j0)].tolist():
        user_events.setdefault(int(S.src[e]), []).append(e)
    eligible = [e for e in test[step[test] == j0].tolist() if len(user_events.get(int(S.src[e]), [])) >= args.C]
    queries = [eligible[i] for i in np.random.default_rng(args.seed).permutation(len(eligible))[: args.queries]]
    print(f"[{time.time() - started:.0f}s] {args.data}: {len(eligible)} eligible queries at step {j0}/{grid.J}; using "
          f"{len(queries)}", flush=True)
    records = influences(model, S, table, memory, store, now, queries, user_events, args.C, started)
    out = dict(queries=len(queries), candidates=args.C, j0=j0, J=grid.J, records=len(records),
               **analyse(records, len(queries), args.C), wall_sec=time.time() - started)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items() if not isinstance(v, list)},
                     indent=1))
    folder = paths.RESULTS / "influence"
    folder.mkdir(parents=True, exist_ok=True)
    name = args.out or f"influence_{args.model}"
    with open(folder / f"{name}.json", "w") as f:
        json.dump(dict(config=vars(args), summary=out), f, indent=1)
    with open(folder / f"{name}_records.json", "w") as f:
        json.dump(records[:4000], f)
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
