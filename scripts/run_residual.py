"""What log-only deletion leaves behind in the memory and how it fades, measured directly on the memories.

  python scripts/run_residual.py --data reddit --model tgn_reddit_s0_ssm0.9c0.8 --after 200

Uses the A/B pairs and the request step of run_lira.py. At the request, the events of the A pairs are deleted from
the log only (memories untouched) in one copy and exactly (with repair) in the other; both copies then process the
same later events, without the later events of the candidate pairs. Every 10th step, for every node whose memory
differs, the script records the residual ||s_log-only - s_exact|| in the norm the memory contracts in (the inf-norm
for the GRU), the number of updates the node has had since the request, and its contraction depth c_n (c_n = 0 where
memories or last-update times differ at the request or at an update, c_n <- 1 + min(c_n, c_partner) otherwise), so
that the residual can be compared with the bound D * rho^c_n of a contractive memory. Writes
results/residual/residual_<model>.npz (plus a .json summary).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lategraph import paths                                                       # noqa: E402
from lategraph.data import BatchGrid, load                                        # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory                     # noqa: E402
from lategraph.model import load_checkpoint                                       # noqa: E402
from run_lira import select_pairs                                                 # noqa: E402


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="The residual of log-only deletion in the memory, and how it fades.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--K", type=int, default=1000)
    p.add_argument("--jdel", type=float, default=0.5)
    p.add_argument("--after", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--threads", type=int, default=2)
    return p.parse_args()


def main():
    """Track the residual of log-only deletion after the request and write the record."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()
    S = load(args.data)
    model = load_checkpoint(paths.CKPT / f"{args.model}.pt")
    cell = model.memory.gru
    norm = getattr(cell, "norm", lambda x: x.abs().amax(-1))
    rho = cell.rho() if hasattr(cell, "rho") else None
    grid = BatchGrid(S.t, S.test0, 200)
    J = grid.J
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    jdel = int(args.jdel * J)
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    A, B, pair_events, _ = select_pairs(S, step, jdel, args.K, np.random.default_rng(args.seed))
    pair_set = set(A + B)
    hidden = torch.zeros(S.num_events, dtype=torch.bool)
    for p in B:
        hidden[torch.tensor(pair_events[p])] = True
    deleted = torch.tensor(sorted(e for p in A for e in pair_events[p]), dtype=torch.long)
    memory = RetroactiveTGNMemory.from_trained(model.memory, table)
    memory.warmup(0, S.test0)
    for j in range(jdel):
        events = test[step[test] == j]
        memory.advance(events[~hidden[events]])
    log_only = RetroactiveTGNMemory.from_trained(model.memory, table).copy_state_from(memory)
    exact = RetroactiveTGNMemory.from_trained(model.memory, table).copy_state_from(memory)
    exact.edit(delete=deleted)
    exact.repair("exact")
    depth = torch.full((S.num_nodes,), float("inf"))
    depth[(norm(log_only.memory - exact.memory) > 0) | (log_only.last_update != exact.last_update)] = 0
    updates = torch.zeros(S.num_nodes, dtype=torch.long)
    snapshots = []
    users_A, users_B = torch.tensor([p[0] for p in A]), torch.tensor([p[0] for p in B])
    end = min(jdel + args.after, J)
    for j in range(jdel, end):
        events = test[step[test] == j]
        if events.numel():                                     # minus the later events of the candidate pairs
            events = events[torch.tensor([(int(S.src[e]), int(S.dst[e])) not in pair_set for e in events.tolist()], dtype=torch.bool)]
        if events.numel():
            nodes, other, _ = log_only.choose(events)
            same_time = log_only.last_update[nodes] == exact.last_update[nodes]
            new_depth = torch.where(same_time, 1 + torch.minimum(depth[nodes], depth[other]), torch.zeros_like(depth[nodes]))
            log_only.advance(events)
            exact.advance(events)
            depth[nodes] = new_depth
            updates[nodes] += 1
        if (j - jdel + 1) % args.every == 0 or j == end - 1:
            residual = norm(log_only.memory - exact.memory)
            differ = (residual > 0).nonzero().view(-1)
            snapshots.append(dict(step=j - jdel + 1, nodes=differ.numpy(), residual=residual[differ].numpy(),
                                  updates=updates[differ].numpy(), depth=depth[differ].numpy()))
    last = snapshots[-1]
    residual = norm(log_only.memory - exact.memory)
    summary = dict(config=vars(args), rho=rho, steps=last["step"], changed_nodes=int(last["nodes"].size),
                   residual_users_A_median=float(residual[users_A].median()),
                   residual_users_B_max=float(residual[users_B].max()), max_residual=float(residual.max()))
    if rho is not None:
        D = 2.0 if not getattr(cell, "heads", 0) else 2.0 * (cell.hidden_size / cell.heads) ** 0.5
        bound = lambda d: D * np.power(rho, np.minimum(d, 1e6))
        summary["bound_holds"] = bool(np.all(last["residual"] <= bound(last["depth"]) + 1e-5))
        summary["bound_holds_all_snapshots"] = bool(all(np.all(s["residual"] <= bound(s["depth"]) + 1e-5) for s in snapshots))
        summary["D"] = D
    for lo, hi in ((0, 0), (1, 4), (5, 19), (20, 10 ** 9)):
        chosen = (updates[users_A] >= lo) & (updates[users_A] <= hi)
        summary[f"users_A_upd_{lo}_{hi}"] = dict(n=int(chosen.sum()),
                                                 median_residual=float(residual[users_A][chosen].median()) if chosen.any() else None)
    print(json.dumps(summary, indent=1), flush=True)
    folder = paths.RESULTS / "residual"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"residual_{args.model}.npz", users_A=users_A.numpy(), residual_A=residual[users_A].numpy(),
                        updates_A=updates[users_A].numpy(), depth_A=depth[users_A].numpy(),
                        snap_steps=np.array([s["step"] for s in snapshots]),
                        snap_median=np.array([float(np.median(s["residual"])) if s["residual"].size else 0.0 for s in snapshots]))
    json.dump(summary, open(folder / f"residual_{args.model}.json", "w"), indent=1)
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
