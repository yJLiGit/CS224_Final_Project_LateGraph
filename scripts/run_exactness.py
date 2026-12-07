"""Is exact repair of the dependency cone truly exact?

For many random edits the repaired memory is compared with an independent reference: a fresh sequential recomputation
of the corrected stream from a complete checkpoint taken before the edited step (no journal, no cone logic). Kinds of
edit:
  insert  an event missing from the stream arrives late and is inserted into its own step
  delete  an event is taken out
  amend   an event is replaced by a corrected version (new features and, sometimes, a new time or step)
  mixed   2-10 edits of all three kinds together
With --pyg, the reference for the first single edits is PyG's own TGNMemory (valid only where the stream has no ties
in its timestamps; the record notes them).

  python scripts/run_exactness.py --data wikipedia --model tgn_wikipedia_s0 --trials 4000 --pyg 1000

Writes results/exactness/exactness_<model>[_f64][_nopad].json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                               # noqa: E402
from lategraph.data import BatchGrid, load                                # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory             # noqa: E402
from lategraph.model import load_checkpoint                               # noqa: E402

KINDS = ("insert", "delete", "amend", "mixed")


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Exact repair against a sequential recomputation of the corrected stream.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--trials", type=int, default=3000)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--bq", type=int, default=200)
    p.add_argument("--missing", type=float, default=0.05)
    p.add_argument("--pyg", type=int, default=0, help="first N single-edit trials also checked against PyG TGNMemory")
    p.add_argument("--double", action="store_true", help="run everything in float64")
    p.add_argument("--no_pad", action="store_true", help="disable the single-row padding (reproduces the float32 issue)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default=None)
    return p.parse_args()


class Window:
    """The test window, a pool of amended versions of its events (appended to the event table), and the journaled
    memory after the window with a random share of its events still missing."""

    def __init__(self, args, rng):
        S = self.S = load(args.data)
        model = load_checkpoint(paths.CKPT / f"{args.model}.pt")
        dtype = torch.float64 if args.double else torch.float32
        self.model = model.double() if args.double else model
        grid = BatchGrid(S.t, S.test0, args.bq, args.steps)
        self.W = grid.J
        E = S.num_events
        end = S.test0 + int((grid.step_of_time(S.t[S.test0:]) < self.W).sum())
        self.window = torch.arange(S.test0, end)
        # amended versions: one for each window event of a pool, appended to the event table
        self.pool = torch.from_numpy(rng.choice(self.window.numpy(), size=min(4000, self.window.numel()), replace=False))
        new_msg = S.msg[self.pool] + 0.5 * S.msg[:S.test0].std(0) * torch.randn(self.pool.numel(), S.msg_dim)
        shift = torch.zeros(self.pool.numel(), dtype=torch.long)
        moved = torch.from_numpy(rng.random(self.pool.numel()) < 0.3)     # 30% of the amendments correct the time too
        span = int(grid.T[self.W] - grid.T[0])
        shift[moved] = torch.from_numpy(rng.integers(-span // 10, span // 10, int(moved.sum()))).long()
        new_t = (S.t[self.pool] + shift).clamp(int(grid.T[0]), int(grid.T[self.W]) - 1)
        src, dst = torch.cat([S.src, S.src[self.pool]]), torch.cat([S.dst, S.dst[self.pool]])
        t, msg = torch.cat([S.t, new_t]), torch.cat([S.msg, new_msg]).to(dtype)
        self.step = torch.full((src.numel(),), -1, dtype=torch.long)
        test_ids = torch.cat([self.window, torch.arange(E, E + self.pool.numel())])
        self.step[test_ids] = grid.step_of_time(t[test_ids])
        self.table = EventTable(src, dst, t, msg, self.step)
        self.table.msg = msg
        self.version_of = {int(p): E + i for i, p in enumerate(self.pool.tolist())}
        # base trajectory: the window processed in order with a random share of its events still missing (they come in
        # late); the full state before each step is kept for the reference
        self.missing = torch.zeros(src.numel(), dtype=torch.bool)
        self.missing[self.window[torch.from_numpy(rng.random(self.window.numel()) < args.missing)]] = True
        self.base = RetroactiveTGNMemory.from_trained(self.model.memory, self.table)
        self.base.pad_single_rows = not args.no_pad
        self.base.warmup(0, S.test0)
        self.before_step, self.step_events = [], []
        for k in range(self.W):
            events = self.window[(self.step[self.window] == k) & ~self.missing[self.window]]
            self.before_step.append((self.base.memory.clone(), self.base.last_update.clone()))
            self.step_events.append(events)
            self.base.advance(events)
        self.final = self.base.memory.clone()

    def reference(self, contents, k0, use_pyg=False):
        """Recompute steps k0..W-1 of ``contents`` one after another, starting from the state before step k0 (with
        PyG's TGNMemory or with this package's plain updates)."""
        memory0, last_update0 = self.before_step[k0]
        table = self.table
        if use_pyg:
            memory = self.model.memory
            memory.eval()
            memory.memory.copy_(memory0)
            memory.last_update.copy_(last_update0)
            memory._reset_message_store()
            for events in contents[k0:]:
                if events.numel():
                    memory.update_state(table.src[events], table.dst[events], table.t[events], table.msg[events])
            return memory.memory.clone(), memory.last_update.clone()
        reference = RetroactiveTGNMemory.from_trained(self.model.memory, table)
        reference.memory.copy_(memory0)
        reference.last_update.copy_(last_update0)
        for events in contents[k0:]:
            reference.apply(events)
        return reference.memory, reference.last_update

    def has_ties(self, contents, k0):
        """Does any node have two events at its latest timestamp inside a step? (If so, PyG chooses by array order.)"""
        table, N = self.table, self.S.num_nodes
        for events in contents[k0:]:
            if events.numel() < 2:
                continue
            node, t = torch.cat([table.src[events], table.dst[events]]), torch.cat([table.t[events], table.t[events]])
            latest = torch.full((N,), -1, dtype=torch.long).scatter_reduce(0, node, t, reduce="amax")
            if bool((torch.bincount(node[t == latest[node]], minlength=N) > 1).any()):
                return True
        return False


def random_edit(rng, kind, window):
    """Events to insert and events to delete for one random edit of ``kind`` (sorted lists; an amendment deletes the
    event and inserts its new version; amending a missing event is skipped)."""
    present, absent, pool = window.present, window.absent, window.pool_ids
    insert, delete = [], []
    for _ in range(int(rng.integers(2, 11)) if kind == "mixed" else 1):
        k = kind if kind != "mixed" else rng.choice(["insert", "delete", "amend"])
        if k == "insert":
            insert.append(int(rng.choice(absent)))
        elif k == "delete":
            delete.append(int(rng.choice(present)))
        else:
            e = int(rng.choice(pool))
            if window.missing[e]:
                continue
            delete.append(e)
            insert.append(window.version_of[e])
    return sorted(set(insert) - set(delete)), sorted(set(delete))


def trial(window, work, kind, insert, delete, check_pyg, degree):
    """Repair a single edit both exactly and by replay, and compare the results with the reference recomputation."""
    step, table = window.step, window.table
    insert_t, delete_t = torch.tensor(insert, dtype=torch.long), torch.tensor(delete, dtype=torch.long)
    contents = list(window.step_events)                          # corrected contents of each step
    for k in torch.unique(torch.cat([step[insert_t], step[delete_t]])).tolist():
        kept = contents[k][~torch.isin(contents[k], delete_t)]
        contents[k] = torch.unique(torch.cat([kept, insert_t[step[insert_t] == k]]))
    k0 = int(torch.cat([step[insert_t], step[delete_t]]).min())
    record = dict(kind=kind, n_edits=len(insert) + len(delete), k0=k0, steps_back=window.W - k0)
    for mode in ("exact", "replay"):
        work.copy_state_from(window.base)
        work.edit(insert=insert_t, delete=delete_t)
        t0 = time.perf_counter()
        stats = work.repair(mode)
        record[f"{mode}_sec"] = time.perf_counter() - t0
        if mode == "exact":
            repaired, repaired_lu = work.memory.clone(), work.last_update.clone()
            record.update(recomputed=stats.recomputed, window_updates=stats.window_updates, changed_nodes=stats.changed_nodes)
        else:
            record["replay_vs_exact"] = float((work.memory - repaired).abs().max())
    reference, reference_lu = window.reference(contents, k0)
    record["max_abs_diff"] = float((repaired - reference).abs().max())
    record["lu_equal"] = bool((repaired_lu == reference_lu).all())
    record["changed_vs_base"] = float((reference - window.final).abs().max())
    if check_pyg:
        pyg, _ = window.reference(contents, k0, use_pyg=True)
        record["max_abs_diff_pyg"] = float((repaired - pyg).abs().max())
        record["ties"] = window.has_ties(contents, k0)
    edited = torch.cat([insert_t, delete_t])
    record["endpoint_max_degree"] = int(degree[torch.cat([table.src[edited], table.dst[edited]])].max())
    return record


def summarize(args, window, records):
    """Summary of the run: the largest differences, how often repair is bit-identical, and the cone for each kind of
    edit."""
    diffs = np.array([r["max_abs_diff"] for r in records])
    of_kind = lambda k: [r for r in records if r["kind"] == k]
    summary = dict(config=vars(args), trials=len(records), window_steps=window.W, window_events=int(window.window.numel()),
                   max_abs_diff=float(diffs.max()), frac_below_1e5=float((diffs < 1e-5).mean()),
                   frac_exact_zero=float((diffs == 0).mean()), lu_all_equal=bool(all(r["lu_equal"] for r in records)),
                   replay_vs_exact_max=float(max(r["replay_vs_exact"] for r in records)),
                   by_kind={k: dict(n=len(of_kind(k)), max_abs_diff=float(max([r["max_abs_diff"] for r in of_kind(k)] or [0])),
                                    median_cone_frac=float(np.median([r["recomputed"] / max(r["window_updates"], 1)
                                                                      for r in of_kind(k)] or [0])))
                            for k in KINDS})
    pyg = [r for r in records if "max_abs_diff_pyg" in r]
    if pyg:
        without_ties = [r["max_abs_diff_pyg"] for r in pyg if not r["ties"]]
        summary["pyg_reference"] = dict(n=len(pyg), max_abs_diff=float(max(r["max_abs_diff_pyg"] for r in pyg)),
                                        frac_below_1e5=float(np.mean(np.array([r["max_abs_diff_pyg"] for r in pyg]) < 1e-5)),
                                        n_without_ties=len(without_ties),
                                        max_abs_diff_without_ties=float(max(without_ties)) if without_ties else None,
                                        n_with_ties=len(pyg) - len(without_ties))
    return summary


def main():
    """Run the random edits and write the record."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    window = Window(args, rng)
    S = window.S
    print(f"{args.data}: window {window.W} steps, {window.window.numel()} events, {int(window.missing.sum())} missing; "
          f"pool {window.pool.numel()} amendments", flush=True)
    work = RetroactiveTGNMemory.from_trained(window.model.memory, window.table)
    window.present = window.window[~window.missing[window.window]].numpy()
    window.absent = window.window[window.missing[window.window]].numpy()
    window.pool_ids = window.pool.numpy()
    degree = torch.bincount(torch.cat([S.src[:S.test0], S.dst[:S.test0]]), minlength=S.num_nodes)
    records = []
    started = time.time()
    for i in range(args.trials):
        kind = rng.choice(["insert", "delete", "amend", "mixed"], p=[0.3, 0.3, 0.3, 0.1])
        insert, delete = random_edit(rng, kind, window)
        if not insert and not delete:
            continue
        records.append(trial(window, work, kind, insert, delete, bool(args.pyg and i < args.pyg and kind != "mixed"), degree))
        if (i + 1) % 250 == 0:
            print(f"[{time.time() - started:5.0f}s] {i + 1} trials, worst |repair - reference| = "
                  f"{max(r['max_abs_diff'] for r in records):.2e}", flush=True)
    summary = summarize(args, window, records)
    name = args.out or f"exactness_{args.model}" + ("_f64" if args.double else "") + ("_nopad" if args.no_pad else "")
    folder = paths.RESULTS / "exactness"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}.json", "w") as f:
        json.dump(dict(summary=summary, trials=records), f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
