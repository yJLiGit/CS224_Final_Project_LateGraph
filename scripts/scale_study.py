"""Scale study: is exact deletion still cheap when the graph is large? (tgbl-coin: 22.8M events and 638k nodes, run on a
laptop CPU)

  python scripts/scale_study.py --data tgbl-coin --threads 4 --window 17107   # results/scale/*_<data>.json

(The runs behind results/scale are listed in scripts/jobs/scale_exp_jobs.txt; scripts/scale_summary.py writes
SUMMARY.md.) It runs the trained default TGN (tgn_<data>_s0) with RetroactiveTGNMemory over the longest test window the
machine's memory can hold. Unless told otherwise it takes the entire test period, cut into 200-event steps like all
other experiments. For tgbl-coin, --window 17107 covers the entire test period too: the 17 events that share the final
timestamp join the last step instead of forming a step by themselves. Requests come at the end of the window, so an
edit's age is how many window steps follow it (age 1 means the last step). Each experiment writes one JSON file:

  stream   normal processing. After a warm-up pass over the history, every window step is handled the way a deployed
           TGN handles it: score the step's events (each one against its real destination and a single random
           negative, with an embedding over the time-ordered neighbour store and the link predictor), add them to the
           store, and move the memory forward (journaled). The file holds the time of each step, the test AP of the
           pass, the journal's size, and the hubs (nodes that are updated in at least --hub of the steps).
  cones    random single deletions whose age is close to 1, 10, 100, 1000 or 10000 steps (drawn uniformly within 10% of
           that age, except ages 1 and 10, which are exact), plus deletions at uniformly random window steps. For each
           one: the size of the structural cone (structural_cone(), which computes no update) relative to the later
           updates, how long counting it takes, and whether it ever contains a hub (cone_percolation.first_hub_step,
           hubs as cone_percolation defines them)
  repair   the first --n_time deletions of every `cones` group, each served in four ways from the same journaled
           state: repair('replay') (roll back, then replay), repair('exact') (exact repair using the step index),
           batch_exact=True (bit-exact repair) and repair_auto(policy='predict') (count first, then decide). The file
           holds the wall-clock times and whether each result equals replay's memory bit for bit (exact repair is
           within about 1e-6 in float32, while bit-exact repair has to match exactly), as in bench_bitexact.py
  users    requests at the user level, built as in cone_sweep.py --requests: pick a random source node of the window
           and delete all of its window events at once (`src`: the events it sent, cone_sweep's definition; `any`:
           the events it received as well), then record the cone, the hub check and the same four timings
  rates    how many requests the stream can absorb, from the measured costs. With r requests per hour of stream,
           each costing c seconds (the group's mean), repair needs an extra r * c seconds for every hour of stream.
           If normal processing takes P seconds per hour of stream, the largest rate that keeps repair within a
           fraction f of it (1%, 10%) is r_max = f * P / c; this is given for every method (exact, bit-exact,
           count-then-decide, replay) and for two choices of P (memory updates only, or the whole step with
           scoring, store and memory)

Modes that run on their own and write their own file: --only_apcheck (validation AP measured the way the window pass
measures, apcheck_*), --only_datainfo (where the event table comes from and how it is split, data_*),
--only_overheads (per-request costs of the implementation that do not depend on the cone, at this graph's size,
overheads_*), --only_rates (rates_* computed again from the saved files) and --only_resummarize (the summaries of
cones_* / repair_* / users_* computed again from their saved rows). The machine is shared, so the load average and
the other experiment processes are stored next to every measurement.
"""
import argparse
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lategraph import paths                                                   # noqa: E402
from lategraph.data import BatchGrid, load                                    # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory                 # noqa: E402
from lategraph.model import load_checkpoint                                   # noqa: E402
from lategraph.neighbors import TimeOrderedNeighborStore                      # noqa: E402
from lategraph.stream import score_pairs                                      # noqa: E402
from cone_percolation import first_hub_step, upd_share                        # noqa: E402
from train_tgn_scale import machine                                           # noqa: E402

TEST_NEG_SEED = 54321          # seed of eval_test_ap.py for the test negatives
METHODS = ("replay", "exact", "batch_exact", "auto")
MIRROR = dict(repo="stanford-star/tgb", revision="af2aaea1b75bf58dcc9d01521d0347c89afec878")   # pinned HF revision


def rss_gb():
    """Peak resident memory of this process in GB (ru_maxrss counted bytes on the laptop of these runs; on Linux it
    counts kilobytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30


def other_jobs():
    """Other experiment processes on this machine (python scripts/..., found with pgrep): their number and the
    threads they requested."""
    try:
        lines = subprocess.run(["pgrep", "-fl", "python"], capture_output=True, text=True, timeout=10).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    processes = threads = 0
    for line in lines:
        pid, _, command = line.partition(" ")
        parts = command.split()
        if not pid.isdigit() or int(pid) == os.getpid() or not parts or not parts[0].endswith("python") \
                or not any(x.startswith("scripts/") for x in parts) or any("jobrunner" in x for x in parts):
            continue
        processes += 1
        if "--threads" in parts[:-1] and parts[parts.index("--threads") + 1].isdigit():
            threads += int(parts[parts.index("--threads") + 1])
    return dict(processes=processes, threads=threads)


def machine_now():
    """The machine (train_tgn_scale.machine) and the other experiment processes that run on it."""
    return dict(machine(), other_jobs=other_jobs())


class Ctx:
    """The stream, the trained model and the journaled memory after the whole window (the state in which a request
    arrives). The memory class is looked up in this module while the state is built, so that scale_blockinv.py can
    replace it."""

    def __init__(self, a, log):
        torch.set_num_threads(a.threads)
        self.a, self.log = a, log
        S = self.S = load(a.data)
        model = self.model = load_checkpoint(paths.CKPT / f"{a.model}.pt")
        grid = self.grid = BatchGrid(S.t, S.test0, 200, a.window or None)
        J = self.J = grid.J
        step = self.step = torch.full((S.num_events,), -1, dtype=torch.long)
        test = torch.arange(S.test0, S.num_events)
        step[test] = grid.step_of_time(S.t[test])
        self.table = EventTable(S.src, S.dst, S.t, S.msg, step)
        win = self.win = test[(step[test] >= 0) & (step[test] < J)]
        window_steps = step[win]
        assert bool((window_steps[1:] >= window_steps[:-1]).all())   # events in time order, hence their steps too
        bounds = torch.searchsorted(window_steps, torch.arange(J + 1))
        self.steps = [win[bounds[k]:bounds[k + 1]] for k in range(J)]
        base = self.base = RetroactiveTGNMemory.from_trained(model.memory, self.table)
        self.info = dict(machine_start=machine_now(), window_steps=J, window_events=int(win.numel()),
                         window_start=str(np.datetime64(int(grid.T[0]), "s")),
                         window_end=str(np.datetime64(int(grid.T[-1]), "s")),
                         stream_hours=float(grid.T[-1] - grid.T[0]) / 3600, history_events=int(S.test0))
        t0 = time.perf_counter()
        base.warmup(0, S.test0)
        self.info["history_pass_sec"] = time.perf_counter() - t0
        log(f"history pass ({S.test0:,} events): {self.info['history_pass_sec']:.0f} s")
        self.sec, aps = self._window_pass(log)
        self._describe(aps, log)
        self.w = RetroactiveTGNMemory.from_trained(model.memory, self.table)

    def _window_pass(self, log):
        """Handle each window step as a deployed TGN would (score, insert into the store, advance the memory);
        returns the seconds spent on each part per step and the AP of each step."""
        S, model, base, grid = self.S, self.model, self.base, self.grid
        store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, model.cfg.n_neighbors)
        for lo in range(0, S.test0, 1_000_000):
            store.insert(torch.arange(lo, min(lo + 1_000_000, S.test0)))
        negatives = torch.Generator().manual_seed(TEST_NEG_SEED)
        sec = {k: np.zeros(self.J) for k in ("score", "store", "memory")}
        aps = []
        wall0, cpu0 = time.perf_counter(), time.process_time()
        with torch.no_grad():
            for k in range(self.J):
                events = self.steps[k]
                if events.numel():
                    t0 = time.perf_counter()
                    sources, destinations = S.src[events], S.dst[events]
                    negative = torch.randint(S.dst_min, S.dst_max + 1, (events.numel(),), generator=negatives)
                    logits = score_pairs(model, base, store, self.table, torch.cat([sources, sources]),
                                         torch.cat([destinations, negative]), int(grid.T[k]))
                    sec["score"][k] = time.perf_counter() - t0
                    labels = np.r_[np.ones(events.numel()), np.zeros(events.numel())]
                    aps.append(average_precision_score(labels, logits.sigmoid().numpy()))
                    t0 = time.perf_counter()
                    store.insert(events)
                    sec["store"][k] = time.perf_counter() - t0
                t0 = time.perf_counter()
                base.advance(events)
                sec["memory"][k] = time.perf_counter() - t0
                if (k + 1) % 2000 == 0:
                    log(f"window step {k + 1}/{self.J} ({time.perf_counter() - wall0:.0f} s, load {os.getloadavg()[0]:.1f})")
        self.info["window_pass_wall_sec"] = time.perf_counter() - wall0
        self.info["window_pass_cpu_sec"] = time.process_time() - cpu0
        return sec, aps

    def _describe(self, aps, log):
        """Statistics of the window: updates, size of the journal, costs per step and per hour of stream, test AP and
        hubs."""
        S, base, J, win, sec = self.S, self.base, self.J, self.win, self.sec
        updates = np.array([base.journal[k].nodes.numel() for k in range(J)])
        active_steps = np.zeros(S.num_nodes, dtype=np.int64)
        for k in range(J):
            active_steps[base.journal[k].nodes.numpy()] += 1
        self.share = active_steps / J
        self.hub = self.share >= self.a.hub
        sources, destinations = S.src[win].numpy(), S.dst[win].numpy()
        new_pairs = np.unique(sources * S.num_nodes + destinations).size
        active = np.unique(np.r_[sources, destinations]).size
        total = {k: float(v.sum()) for k, v in sec.items()}
        hours = self.info["stream_hours"]
        self.info.update(
            window_updates=int(updates.sum()), updates_per_step_median=float(np.median(updates)),
            updates_per_step_mean=float(updates.mean()), journal_GB=base.journal_bytes() / 2 ** 30,
            sec_total=dict(total, step=sum(total.values())),
            ms_per_step=dict({k: 1000 * float(v.mean()) for k, v in sec.items()}, step=1000 * sum(total.values()) / J),
            ms_per_step_p50_p90=dict({k: [1000 * float(np.median(v)), 1000 * float(np.percentile(v, 90))]
                                      for k, v in sec.items()}),
            sec_per_update=base.update_sec / max(base.normal_updates, 1),
            # normal processing per hour of stream (P in the rate model): the memory alone, and the whole step
            P_memory_sec_per_stream_hour=total["memory"] / hours, P_step_sec_per_stream_hour=sum(total.values()) / hours,
            events_per_stream_hour=int(win.numel()) / hours, steps_per_stream_hour=J / hours,
            test_ap=float(np.mean(aps)), test_ap_steps=len(aps),
            hub_share=self.a.hub, hubs=int(self.hub.sum()), hub_update_share=upd_share(base, self.hub, J),
            active_nodes=int(active), repeat_pair_share=float(1 - new_pairs / max(win.numel(), 1)),
            new_partners_per_node_step=float(2 * new_pairs / max(active * J, 1)), rss_GB_after_window=rss_gb(),
            machine_after_window=machine_now())
        info = self.info
        log(f"window: {J} steps ({hours:.0f} stream hours), {updates.sum():,} updates, journal {info['journal_GB']:.2f} GB, "
            f"memory {info['ms_per_step']['memory']:.2f} ms/step, whole step {info['ms_per_step']['step']:.2f} ms/step, "
            f"test AP {info['test_ap']:.4f}, {info['hubs']} hubs ({100 * info['hub_update_share']:.1f}% of the updates)")

    # ------------------------------------------------------------------------------------------------ deletion requests
    def cone(self, dele: torch.Tensor) -> dict:
        """Structural cone of deleting ``dele`` (plus the time to count it), and whether and when it reaches a hub."""
        work = self.w
        work.copy_state_from(self.base)
        work.edit(delete=dele)
        first = min(work.pending)
        t0 = time.perf_counter()
        cone = work.structural_cone()
        ms = 1000 * (time.perf_counter() - t0)
        hub_step = first_hub_step(work, first, self.hub) if cone["recomputed"] else -1
        return dict(age=self.J - first, k0=first, cone=int(cone["recomputed"]), window=int(cone["window"]),
                    visited=int(cone["visited"]), share=cone["recomputed"] / max(cone["window"], 1), ms_count=ms,
                    reaches_hub=bool(hub_step >= 0), hub_after=(int(hub_step - first) if hub_step >= 0 else -1))

    def time_request(self, dele: torch.Tensor) -> dict:
        """Replay, exact, bit-exact and count-then-decide repair of one request, all from the same state."""
        work, base = self.w, self.base
        out = dict(load1=os.getloadavg()[0], other_jobs=other_jobs())
        work.copy_state_from(base)
        work.edit(delete=dele)
        cpu0, t0 = time.process_time(), time.perf_counter()
        stats = work.repair("replay")
        out["sec_replay"], out["cpu_replay"] = time.perf_counter() - t0, time.process_time() - cpu0
        out.update(recomputed_replay=int(stats.recomputed), window_steps=int(stats.steps),
                   window_updates=int(stats.window_updates))
        replay_memory, replay_last = work.memory.clone(), work.last_update.clone()
        out["changed_nodes"] = int(stats.changed_nodes)
        for method in METHODS[1:]:
            work.copy_state_from(base)
            work.edit(delete=dele)
            cpu0, t0 = time.process_time(), time.perf_counter()
            if method == "auto":
                stats = work.repair_auto(policy="predict")
            else:
                stats = work.repair("exact", batch_exact=(method == "batch_exact"))
            out[f"sec_{method}"], out[f"cpu_{method}"] = time.perf_counter() - t0, time.process_time() - cpu0
            out[f"recomputed_{method}"] = int(stats.recomputed)
            out[f"equal_{method}"] = bool(torch.equal(work.memory, replay_memory) and torch.equal(work.last_update, replay_last))
            out[f"maxdiff_{method}"] = float((work.memory - replay_memory).abs().max())
            if method == "exact":
                out["visited_steps"] = int(stats.extra["visited_steps"])
            if method == "auto":
                out["auto_choice"] = stats.extra["auto"]
        out["load1_end"] = os.getloadavg()[0]
        return out


def summarize(rows, keys=METHODS):
    """For each group: shares of the cone, reach of hubs, and (where timed) the times of each method and the
    exactness checks."""
    out = dict(n=len(rows))
    if not rows:
        return out
    share = np.array([r["share"] for r in rows])
    effective = share > 0
    # cone_nonempty means the structural cone holds at least one update. A memory can change even when the cone is
    # empty: if an endpoint's only event in a step is deleted, its update vanishes and it keeps its pre-step memory
    out.update(age_median=float(np.median([r["age"] for r in rows])), cone_nonempty=float(effective.mean()),
               share_mean=float(share.mean()), share_median=float(np.median(share)),
               share_median_effective=float(np.median(share[effective])) if effective.any() else None,
               share_p90=float(np.percentile(share, 90)), over_half=float(np.mean(share > 0.5)),
               reaches_hub=float(np.mean([r["reaches_hub"] for r in rows])),
               reaches_hub_effective=(float(np.mean([r["reaches_hub"] for r in rows if r["share"] > 0]))
                                      if effective.any() else None),
               ms_count_median=float(np.median([r["ms_count"] for r in rows])),
               ms_count_max=float(max(r["ms_count"] for r in rows)))
    hub_after = [r["hub_after"] for r in rows if r["hub_after"] >= 0]
    if hub_after:
        out["hub_after_median_steps"] = float(np.median(hub_after))
    with_hub = [r["share"] for r in rows if r["reaches_hub"]]
    without_hub = [r["share"] for r in rows if not r["reaches_hub"] and r["share"] > 0]
    out["share_median_hub"] = float(np.median(with_hub)) if with_hub else None
    out["share_median_nohub_effective"] = float(np.median(without_hub)) if without_hub else None
    timed = [r for r in rows if "sec_replay" in r]
    if timed:
        timing = dict(n=len(timed))
        for method in keys:
            wall = np.array([r[f"sec_{method}"] for r in timed])
            cpu = np.array([r[f"cpu_{method}"] for r in timed])
            timing[method] = dict(mean=float(wall.mean()), median=float(np.median(wall)), p90=float(np.percentile(wall, 90)),
                                  max=float(wall.max()), total=float(wall.sum()), cpu_mean=float(cpu.mean()),
                                  cpu_over_wall=float(cpu.sum() / wall.sum()))
        replay = np.array([r["sec_replay"] for r in timed])
        for method in keys[1:]:
            wall = np.array([r[f"sec_{method}"] for r in timed])
            timing[method].update(over_replay_median=float(np.median(wall / replay)),
                                  over_replay_total=float(wall.sum() / replay.sum()),
                                  equal_replay=float(np.mean([r[f"equal_{method}"] for r in timed])),
                                  maxdiff=float(max(r[f"maxdiff_{method}"] for r in timed)))
        timing["auto_replay_chosen"] = float(np.mean([r["auto_choice"] == "replay" for r in timed]))
        timing["recomputed_exact_over_replayed"] = float(sum(r["recomputed_exact"] for r in timed)
                                                         / max(sum(r["recomputed_replay"] for r in timed), 1))
        timing["load1_mean"] = float(np.mean([r["load1"] for r in timed]))
        out["timing"] = timing
    return out


def dump(path, obj):
    """Write the JSON record via a temporary file, so that no reader ever sees half a file."""
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


RATE_DEFINITION = ("r_max = f * P / c: requests per stream hour whose repair time, at the mean measured cost c (seconds "
                   "per request of the class), stays within the fraction f of the normal processing time per stream "
                   "hour P; P 'memory' = memory updates only (advance), P 'step' = the whole step (scoring + store + "
                   "memory). overhead_pct: 100 * c / P at 1 request per stream hour (and / 24 at 1 per stream day)")


def rates(od: Path, a, log, extra=None):
    """The model of request rates, built from the saved stream / repair / users files (so that --only_rates can
    derive it again)."""
    stream = json.load(open(od / f"stream_{a.data}.json"))
    timed = {g: v["rows"] for g, v in json.load(open(od / f"repair_{a.data}.json"))["groups"].items()}
    users_file = od / f"users_{a.data}.json"
    users = json.load(open(users_file))["kinds"] if users_file.exists() else {}
    P = dict(memory=stream["P_memory_sec_per_stream_hour"], step=stream["P_step_sec_per_stream_hour"])
    classes = {f"delete_age_{g}": v for g, v in timed.items()}
    classes.update({f"user_{k}": v["rows"] for k, v in users.items()})
    model = {}
    for name, rows in classes.items():
        if not rows:
            continue
        cost = {m: float(np.mean([r[f"sec_{m}"] for r in rows])) for m in METHODS}
        entry = dict(n=len(rows), age_median=float(np.median([r["age"] for r in rows])), mean_sec=cost,
                     median_sec={m: float(np.median([r[f"sec_{m}"] for r in rows])) for m in METHODS}, r_max={},
                     overhead_pct={})
        for which, per_hour in P.items():
            for f in a.fractions:
                entry["r_max"][f"{which}|{f:g}"] = {m: f * per_hour / cost[m] for m in METHODS}
            # conversely: the extra processing time (as % of P) at 1 request per hour and per day of stream
            entry["overhead_pct"][f"{which}|1/h"] = {m: 100 * cost[m] / per_hour for m in METHODS}
            entry["overhead_pct"][f"{which}|1/day"] = {m: 100 * cost[m] / (24 * per_hour) for m in METHODS}
        entry["exact_over_replay_rate"] = cost["replay"] / cost["exact"]
        model[name] = entry
    dump(od / f"rates_{a.data}.json", dict(
        experiment="rates", config=vars(a), data=a.data, model=stream["model"], threads=stream["threads"],
        window_steps=stream["window_steps"], definition=RATE_DEFINITION, P_sec_per_stream_hour=P,
        stream_hours=stream["stream_hours"], events_per_stream_hour=stream["events_per_stream_hour"],
        fractions=a.fractions, classes=model, machine_end=machine_now(), **(extra or {})))
    for name, entry in model.items():
        r = entry["r_max"]
        log(f"rate {name}: mean cost replay {entry['mean_sec']['replay']:.3f} s, exact {entry['mean_sec']['exact']:.3f} s; "
            f"r_max at 10% of memory processing: exact {r['memory|0.1']['exact']:.3g}/h, replay "
            f"{r['memory|0.1']['replay']:.3g}/h; at 10% of the whole step: exact {r['step|0.1']['exact']:.3g}/h, replay "
            f"{r['step|0.1']['replay']:.3g}/h")


def apcheck(a, log):
    """Validation AP of the trained model, measured the way the window pass measures (the memory is rebuilt from the
    history using the final weights, neighbours come from the time-ordered store, steps hold 200 events, and each
    positive gets one random negative). It can then be set next to the validation AP that training logged (with the
    memory carried over) and next to the test AP of the window pass."""
    torch.set_num_threads(a.threads)
    S = load(a.data)
    model = load_checkpoint(paths.CKPT / f"{a.model}.pt")
    J_val = (S.test0 - S.val0) // 200                                  # complete steps within the validation period
    grid = BatchGrid(S.t, S.val0, 200, J_val)
    val = torch.arange(S.val0, S.test0)
    step = grid.step_of_time(S.t[val])
    inside = (step >= 0) & (step < J_val)
    val, step = val[inside], step[inside]
    bounds = torch.searchsorted(step, torch.arange(J_val + 1))
    table = EventTable(S.src, S.dst, S.t, S.msg, torch.full((S.num_events,), -1, dtype=torch.long))
    memory = RetroactiveTGNMemory.from_trained(model.memory, table)
    t0 = time.perf_counter()
    memory.warmup(0, S.val0)
    history_sec = time.perf_counter() - t0
    store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, model.cfg.n_neighbors)
    for lo in range(0, S.val0, 1_000_000):
        store.insert(torch.arange(lo, min(lo + 1_000_000, S.val0)))
    negatives = torch.Generator().manual_seed(12345)                    # seed of train_tgn for the validation negatives
    aps = []
    with torch.no_grad():
        for k in range(J_val):
            events = val[bounds[k]:bounds[k + 1]]
            if events.numel() == 0:
                continue
            negative = torch.randint(S.dst_min, S.dst_max + 1, (events.numel(),), generator=negatives)
            logits = score_pairs(model, memory, store, table, torch.cat([S.src[events], S.src[events]]),
                                 torch.cat([S.dst[events], negative]), int(grid.T[k]))
            aps.append(average_precision_score(np.r_[np.ones(events.numel()), np.zeros(events.numel())],
                                               logits.sigmoid().numpy()))
            store.insert(events)
            memory.advance(events, journal=False)
    out = dict(experiment="apcheck", config=vars(a), data=a.data, model=a.model, val_steps=J_val,
               val_events=int(val.numel()), val_ap_rebuilt=float(np.mean(aps)),
               val_ap_logged_in_training=model.meta.get("best_val_ap"), history_pass_sec=history_sec,
               machine_end=machine_now())
    dump(Path(a.outdir) / f"apcheck_{a.data}.json", out)
    log(f"validation AP, memory rebuilt from the history (window-pass protocol): {out['val_ap_rebuilt']:.4f} over {J_val} "
        f"steps; logged during training: {out['val_ap_logged_in_training']}")


def overheads(a, log):
    """Costs per request that the implementation pays whatever the cone, at this graph's size: repair('exact') and
    repair('replay') read every journal record twice to look for slack of approximate repair (memory.py, repair()),
    and the replay path (_repair_walk) copies the whole memory so that it can count the changed nodes afterwards
    (only a statistic: RepairStats.changed_nodes). The timing uses tensors with the sizes of the window; their values
    are irrelevant."""
    from lategraph.memory import StepRecord
    torch.set_num_threads(a.threads)
    stream = json.load(open(Path(a.outdir) / f"stream_{a.data}.json"))
    N, J = load(a.data).num_nodes, stream["window_steps"]
    memory = torch.randn(N, 100)
    no_events, no_rows = torch.empty(0, dtype=torch.long), torch.empty(0, 100)
    journal = {k: StepRecord(no_events, no_events, no_events, no_rows, no_events, no_rows, no_events) for k in range(J)}
    snapshot, scan = [], []
    for _ in range(30):
        t0 = time.perf_counter()
        before = memory.clone()
        int(((memory - before).abs().amax(dim=1) > 0).sum())
        snapshot.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        {k: True for k, record in journal.items() if record.slack is not None}
        any(record.slack is not None for record in journal.values())
        scan.append(time.perf_counter() - t0)
    # the same in a process like the experiment's: the trained model's memory (at this graph's size), a short
    # journal (20 steps after at most 200,000 history events; the values do not affect the time), and replay of the
    # last step after deleting one of its events, next to a normal processing step and a snapshot + diff of the memory
    S = load(a.data)
    model = load_checkpoint(paths.CKPT / f"{a.model}.pt")
    grid = BatchGrid(S.t, S.test0, 200, 20)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    in_window = test[(step[test] >= 0) & (step[test] < grid.J)]
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    base.warmup(0, min(200_000, S.test0))
    advance = []
    for k in range(grid.J):
        t0 = time.perf_counter()
        base.advance(in_window[step[in_window] == k])
        advance.append(time.perf_counter() - t0)
    work = RetroactiveTGNMemory.from_trained(model.memory, table)
    last = in_window[step[in_window] == grid.J - 1]
    replay_wall, snapshot_in_process, replay_cpu = [], [], []
    for i in range(15):
        work.copy_state_from(base)
        work.edit(delete=last[i % last.numel()].view(1))
        cpu0, t0 = time.process_time(), time.perf_counter()
        work.repair("replay")
        replay_wall.append(time.perf_counter() - t0)
        replay_cpu.append(time.process_time() - cpu0)
        t0 = time.perf_counter()
        before = work.memory.clone()
        int(((work.memory - before).abs().amax(dim=1) > 0).sum())
        snapshot_in_process.append(time.perf_counter() - t0)
    out = dict(experiment="overheads", config=vars(a), data=a.data, num_nodes=N, memory_dim=100, journal_steps=J,
               replay_snapshot_sec_median=float(np.median(snapshot)), replay_snapshot_sec=snapshot,
               journal_scan_sec_median=float(np.median(scan)), journal_scan_sec=scan,
               in_process=dict(journal_steps=grid.J, replay_last_step_sec_median=float(np.median(replay_wall[1:])),
                               replay_last_step_cpu_sec_median=float(np.median(replay_cpu[1:])),
                               snapshot_sec_median=float(np.median(snapshot_in_process[1:])),
                               advance_step_sec_median=float(np.median(advance)), replay_last_step_sec=replay_wall,
                               snapshot_sec=snapshot_in_process, note="first trial dropped from the medians (warm-up)"),
               machine_end=machine_now())
    dump(Path(a.outdir) / f"overheads_{a.data}.json", out)
    log(f"fixed costs per request: replay's memory snapshot + diff {1000 * out['replay_snapshot_sec_median']:.1f} ms, "
        f"journal scans {1000 * out['journal_scan_sec_median']:.2f} ms (median of 30)")
    ip = out["in_process"]
    log(f"in a process of this size: replay of the last step {1000 * ip['replay_last_step_sec_median']:.1f} ms, snapshot "
        f"+ diff {1000 * ip['snapshot_sec_median']:.1f} ms, one normal step {1000 * ip['advance_step_sec_median']:.2f} ms")


def datainfo(a, log):
    """Where the downloaded TGB event table comes from and how it is split: the file, its sha256, the number of rows,
    and the 70/15/15 split (TGB's quantile rule, checked against TGB_SPLITS in lategraph/data.py)."""
    import hashlib
    import pyarrow.parquet as pq
    from lategraph.data import TGB_SPLITS
    path = paths.DATA / "tgb" / a.data / "db" / "events.parquet"
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    S = load(a.data)
    t = S.t.numpy()
    q70, q85 = np.quantile(t, [0.70, 0.85])
    assert (int((t <= q70).sum()), int((t <= q85).sum())) == (S.val0, S.test0), "TGB_SPLITS differs from TGB's quantile split"
    out = dict(experiment="data", config=vars(a), data=a.data, mirror=dict(MIRROR, file=f"{a.data}/db/events.parquet"),
               sha256=digest.hexdigest(), bytes=path.stat().st_size, rows=pq.ParquetFile(path).metadata.num_rows,
               summary=S.summary(), val0=S.val0, test0=S.test0, split_dates_utc=list(TGB_SPLITS[a.data]),
               q70_utc=str(np.datetime64(int(q70), "s")), q85_utc=str(np.datetime64(int(q85), "s")),
               first_ts_utc=str(np.datetime64(int(t[0]), "s")), last_ts_utc=str(np.datetime64(int(t[-1]), "s")),
               unique_timestamps=int(np.unique(t).size), events_at_last_timestamp=int((S.t == S.t[-1]).sum()))
    test = torch.arange(S.test0, S.num_events)
    for key, J in (("default_grid", None), ("window_grid", a.window or None)):     # 200-test-event steps (BatchGrid)
        grid = BatchGrid(S.t, S.test0, 200, J)
        step = grid.step_of_time(S.t[test])
        counts = torch.bincount(step[(step >= 0) & (step < grid.J)], minlength=grid.J)
        out[key] = dict(steps=grid.J, events=int(counts.sum()), last_step_events=int(counts[-1]),
                        median_step_events=float(counts.float().median()))
    dump(Path(a.outdir) / f"data_{a.data}.json", out)
    log(f"{a.data}: {out['rows']:,} events, sha256 {out['sha256'][:12]}..., val0 {S.val0:,}, test0 {S.test0:,} "
        f"(= TGB's quantile split)")


def resummarize(a, log):
    """Compute the summaries of cones / repair / users again from their saved rows (the rows hold the measurements)."""
    folder = Path(a.outdir)
    for name, key in (("cones", "groups"), ("repair", "groups"), ("users", "kinds")):
        path = folder / f"{name}_{a.data}.json"
        record = json.load(open(path))
        for group in record[key].values():
            group["summary"] = summarize(group["rows"])
        record["resummarized"] = time.strftime("%Y-%m-%d %H:%M:%S")
        dump(path, record)
        log(f"re-derived the summaries of {path.name}")


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Exact deletion on a large graph: cones, repair times, user requests, rates.")
    p.add_argument("--data", default="tgbl-coin")
    p.add_argument("--model", default=None, help="checkpoint name (default tgn_<data>_s0)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--window", type=int, default=0, help="window steps (0: the whole test period)")
    p.add_argument("--ages", type=int, nargs="+", default=[1, 10, 100, 1000, 10000])
    p.add_argument("--n_cone", type=int, default=200, help="deletions per age group for the cones")
    p.add_argument("--n_uniform", type=int, default=200, help="deletions at uniformly random window steps")
    p.add_argument("--n_time", type=int, default=20, help="of those, timed per group (the first ones)")
    p.add_argument("--n_users", type=int, default=20, help="user-level requests (each in two variants: src, any)")
    p.add_argument("--hub", type=float, default=0.5, help="a hub is updated in at least this share of the window's steps")
    p.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.1])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default=str(paths.RESULTS / "scale"))
    p.add_argument("--only_rates", action="store_true", help="only re-derive the rate model from the saved files")
    p.add_argument("--only_apcheck", action="store_true", help="only: validation AP under the window pass's protocol")
    p.add_argument("--only_overheads", action="store_true", help="only: fixed per-request costs at this graph's size")
    p.add_argument("--only_datainfo", action="store_true", help="only: provenance and split of the downloaded event table")
    p.add_argument("--only_resummarize", action="store_true", help="only: re-derive the summaries from the saved rows")
    return p.parse_args()


def deletion_groups(a, J):
    """Age groups of the single deletions: name -> (lowest age, highest age, number of deletions)."""
    groups = {}
    for age in a.ages:
        if age > J:
            continue
        lo, hi = (age, age) if age <= 10 else (int(math.ceil(0.9 * age)), min(J, int(math.floor(1.1 * age))))
        groups[str(age)] = (lo, hi, a.n_cone)
    groups["uniform"] = (1, J, a.n_uniform)
    return groups


def main():
    """Run one of the separate modes, or else the whole study (stream, cones, repair, users, rates)."""
    a = parse_args()
    a.model = a.model or f"tgn_{a.data}_s0"
    od = Path(a.outdir)
    od.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def log(message):
        print(f"[{time.time() - started:6.0f}s] {message}", flush=True)

    if a.only_rates:
        return rates(od, a, log)
    if a.only_apcheck:
        return apcheck(a, log)
    if a.only_overheads:
        return overheads(a, log)
    if a.only_datainfo:
        return datainfo(a, log)
    if a.only_resummarize:
        return resummarize(a, log)

    C = Ctx(a, log)
    J = C.J
    common = dict(config=vars(a), data=a.data, model=a.model, threads=a.threads)
    dump(od / f"stream_{a.data}.json", dict(experiment="stream", **common, **C.info,
                                             sec_per_step={k: v.tolist() for k, v in C.sec.items()}))

    # ---------------------------------------------------------------------------------- cones of the deletions
    rng = np.random.default_rng(a.seed)
    groups = deletion_groups(a, J)
    cones = {}
    for g, (lo, hi, n) in groups.items():
        rows, seen, tries = [], set(), 0
        while len(rows) < n and tries < 50 * n:
            tries += 1
            age = int(rng.integers(lo, hi + 1))
            candidates = C.steps[J - age]
            if candidates.numel() == 0:
                continue
            e = int(candidates[int(rng.integers(0, candidates.numel()))])
            if e in seen:
                continue
            seen.add(e)
            u, v = int(C.S.src[e]), int(C.S.dst[e])
            rows.append(dict(event=e, u=u, v=v, share_u=float(C.share[u]), share_v=float(C.share[v]), hub_u=bool(C.hub[u]),
                             hub_v=bool(C.hub[v]), **C.cone(torch.tensor([e]))))
        cones[g] = rows
        s = summarize(rows)
        log(f"cones age {g}: {len(rows)} deletions, {100 * s['cone_nonempty']:.0f}% with a non-empty cone, mean share "
            f"{100 * s['share_mean']:.1f}% (median of effective {100 * (s['share_median_effective'] or 0):.1f}%), reach a "
            f"hub {100 * s['reaches_hub']:.0f}%, count {s['ms_count_median']:.1f} ms median")
        dump(od / f"cones_{a.data}.json", dict(experiment="cones", **common, window_steps=J,
                                                groups={k: dict(band=list(groups[k][:2]), summary=summarize(v), rows=v)
                                                        for k, v in cones.items()}, machine_end=machine_now()))

    # ---------------------------------------------------------------------------------- timing those deletions
    timed = {}
    for g, rows in cones.items():
        out = []
        for i, row in enumerate(rows[:a.n_time]):
            times = C.time_request(torch.tensor([row["event"]]))
            out.append(dict(row, **times))
            if times["sec_replay"] + times["sec_exact"] > 1:
                log(f"  age {g} #{i + 1}: age {row['age']}, share {100 * row['share']:.1f}%, replay {times['sec_replay']:.2f} s, "
                    f"exact {times['sec_exact']:.2f} s, bit-exact {times['sec_batch_exact']:.2f} s, auto {times['sec_auto']:.2f} s "
                    f"({times['auto_choice']}), bit-exact = replay: {times['equal_batch_exact']}, load {times['load1']:.0f}")
        timed[g] = out
        s = summarize(out)["timing"]
        log(f"repair age {g}: {len(out)} deletions, mean replay {s['replay']['mean']:.3f} s, exact {s['exact']['mean']:.3f} s, "
            f"bit-exact {s['batch_exact']['mean']:.3f} s, auto {s['auto']['mean']:.3f} s; bit-exact = replay in "
            f"{100 * s['batch_exact']['equal_replay']:.0f}%, exact max diff {s['exact']['maxdiff']:.1e}; load "
            f"{s['load1_mean']:.1f}")
        dump(od / f"repair_{a.data}.json", dict(experiment="repair", **common, window_steps=J,
                                                 groups={k: dict(summary=summarize(v), rows=v) for k, v in timed.items()},
                                                 rss_GB=rss_gb(), machine_end=machine_now()))

    # ---------------------------------------------------------------------------------- requests from users
    rng_users = np.random.default_rng(1)                                # seed of cone_sweep.py for the requests
    sources, destinations = C.S.src[C.win], C.S.dst[C.win]
    users = np.unique(sources.numpy())
    requests = {"src": [], "any": []}
    for i in range(a.n_users):
        u = int(rng_users.choice(users))
        for kind in ("src", "any"):
            dele = C.win[(sources == u) if kind == "src" else ((sources == u) | (destinations == u))]
            row = dict(user=u, events=int(dele.numel()), steps_touched=int(torch.unique(C.step[dele]).numel()),
                       user_share=float(C.share[u]), user_hub=bool(C.hub[u]), **C.cone(dele))
            row.update(C.time_request(dele))
            requests[kind].append(row)
        last = requests["any"][-1]
        log(f"user {i + 1}/{a.n_users}: node {u}, {requests['src'][-1]['events']} sent / {last['events']} events, age "
            f"{last['age']}, share {100 * last['share']:.1f}%, replay {last['sec_replay']:.2f} s, exact {last['sec_exact']:.2f} s")
        dump(od / f"users_{a.data}.json", dict(experiment="users", **common, window_steps=J, users_in_window=int(users.size),
                                                kinds={k: dict(summary=summarize(v), rows=v) for k, v in requests.items()},
                                                machine_end=machine_now()))

    # ---------------------------------------------------------------------------------- model of request rates
    rates(od, a, log, dict(wall_sec=time.time() - started, rss_GB=rss_gb()))
    log(f"done ({(time.time() - started) / 60:.1f} min, max RSS {rss_gb():.1f} GB)")


if __name__ == "__main__":
    main()
