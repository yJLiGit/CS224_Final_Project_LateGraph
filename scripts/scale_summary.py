"""Write results/scale/SUMMARY.md from the scale study's result files, so that none of its numbers is typed by hand.

  python scripts/scale_summary.py --data tgbl-coin

It reads results/scale/{train_tgn_<data>_s0, apcheck, stream, cones, repair, users, overheads, rates,
data}_<data>.json and fills in the tables and the numbers of the text; the wording (method, limitations) lives in
this file.
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GROUP_NAMES = {"1": "1", "10": "10", "100": "100", "1000": "1,000", "10000": "10,000", "uniform": "uniform"}
METHODS = ("replay", "exact", "batch_exact", "auto")


def pct(x, d=1):
    """A share formatted as a percentage with ``d`` decimals ('n/a' if missing)."""
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def sec(x):
    """A duration in seconds, shown in ms when below one second."""
    if x is None:
        return "n/a"
    if x < 0.01:
        return f"{1000 * x:.1f} ms"
    if x < 1:
        return f"{1000 * x:.0f} ms"
    return f"{x:.1f} s"


def per_day(r):
    """Convert r requests per hour of stream into requests per day of stream, with 2 significant digits."""
    return f"{24 * r:.2g}"


def table(head, rows):
    """Format a Markdown table."""
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def load_info(stream, repair, users):
    """One-minute load averages and the other experiment processes recorded while the experiments ran: (lowest,
    highest and mean load, (fewest, most) other processes or None)."""
    loads = [stream["machine_start"]["loadavg"][0], stream["machine_after_window"]["loadavg"][0]]
    jobs = [x["other_jobs"] for x in (stream["machine_start"], stream["machine_after_window"]) if x.get("other_jobs")]
    for group in list(repair["groups"].values()) + list(users["kinds"].values()):
        loads += [r["load1"] for r in group["rows"] if "load1" in r]
        jobs += [r["other_jobs"] for r in group["rows"] if r.get("other_jobs")]
    processes = [j["processes"] for j in jobs]
    return min(loads), max(loads), float(np.mean(loads)), (min(processes), max(processes)) if processes else None


def by_cone_size(rows):
    """The pooled timed requests, grouped by the share of later updates in their cone: none, up to half, more than
    half."""
    out = []
    for label, keep in (("empty cone (nothing recomputed)", lambda r: r["share"] == 0),
                        ("cone <= 1/2 of later updates", lambda r: 0 < r["share"] <= 0.5),
                        ("cone > 1/2 of later updates", lambda r: r["share"] > 0.5)):
        chosen = [r for r in rows if keep(r)]
        if not chosen:
            continue
        times = {m: np.array([r[f"sec_{m}"] for r in chosen]) for m in METHODS}
        better = np.minimum(times["exact"], times["replay"])
        out.append(dict(label=label, n=len(chosen), age=float(np.median([r["age"] for r in chosen])),
                        share=float(np.median([r["share"] for r in chosen])), replay=float(np.median(times["replay"])),
                        exact=float(np.median(times["exact"])), ex_rep=float(np.median(times["exact"] / times["replay"])),
                        be_rep=float(np.median(times["batch_exact"] / times["replay"])),
                        auto_opt=float(np.median(times["auto"] / better)), auto_opt_max=float(np.max(times["auto"] / better))))
    return out


class Study:
    """Result files of one scale study, together with the values the sections share."""

    def __init__(self, folder, data):
        def read(name):
            """Load a result file of the study, or return None."""
            p = folder / name
            return json.load(open(p)) if p.exists() else None

        self.data = data
        self.train = read(f"train_tgn_{data}_s0.json")
        self.apcheck, self.overheads = read(f"apcheck_{data}.json"), read(f"overheads_{data}.json")
        self.dataset = read(f"data_{data}.json")
        self.stream, cones, repair, users, self.rates = (read(f"{x}_{data}.json")
                                                         for x in ("stream", "cones", "repair", "users", "rates"))
        self.cones, self.repair, self.kinds = cones["groups"], repair["groups"], users["kinds"]
        self.single = [r for group in self.repair.values() for r in group["rows"]]
        self.requests = self.single + [r for kind in self.kinds.values() for r in kind["rows"]]
        self.sizes = by_cone_size(self.single)
        self.big = next((s for s in self.sizes if s["label"].startswith("cone >")), None)
        self.load_lo, self.load_hi, self.load_mean, self.processes = load_info(self.stream, repair, users)
        self.ms = self.stream["ms_per_step"]
        self.P_memory = self.rates["P_sec_per_stream_hour"]["memory"]
        self.P_step = self.rates["P_sec_per_stream_hour"]["step"]
        self.classes = self.rates["classes"]
        self.timing = {g: group["summary"]["timing"] for g, group in self.repair.items()}
        self.users = {k: v["summary"] for k, v in self.kinds.items()}
        self.max_diff = max(r["maxdiff_exact"] for r in self.requests)


def key_numbers(s):
    """The question, the main numbers and the answer."""
    tr, st, cg, t, ms = s.train, s.stream, s.cones, s.timing, s.ms
    lines = [f"# Scale study: exact deletion in TGN memory on {s.data}\n",
             "Generated by `scripts/scale_summary.py` from the JSON files in this folder, so no number below was typed by "
             "hand. Runs: `scripts/jobs/scale_train_jobs.txt`, then `scripts/jobs/scale_exp_jobs.txt` "
             "(`scripts/train_tgn_scale.py`, `scripts/scale_study.py`).\n",
             "**Question (reviewers):** does exact deletion stay cheap on a large graph, with absolute repair and replay times "
             "under realistic request rates?\n",
             "## Key numbers\n"]
    if tr:
        lines.append(f"* **Model:** default TGN (GRU memory) trained for {tr['epochs_run']} epoch on the whole training period in "
                     f"{tr['history'][0]['sec'] / 60:.0f} min. A second epoch would have ended after about "
                     f"{2 * tr['history'][0]['sec'] / 3600:.1f} h, past the 2-hour budget. Validation AP was "
                     f"**{tr['best_val_ap']:.3f}** as logged during training (memory carried over from training)"
                     + (f", and {s.apcheck['val_ap_rebuilt']:.3f} on validation / {st['test_ap']:.3f} on test with the memory "
                        f"rebuilt from the history using the final weights. All deletion experiments use the rebuilt memory."
                        if s.apcheck else "."))
    lines.append(f"* **Normal processing:** the memory update takes {ms['memory']:.2f} ms per step of 200 events, and the whole "
                 f"step (score + store + memory) takes {ms['step']:.1f} ms. The stream has {st['steps_per_stream_hour']:.0f} "
                 f"steps per hour, so normal processing costs only **{1000 * s.P_memory:.0f} ms (memory) / "
                 f"{1000 * s.P_step:.0f} ms (whole step) per hour of stream**. The journal for the {st['window_steps']:,}-step "
                 f"window ({st['stream_hours'] / 24:.0f} days) takes {st['journal_GB']:.2f} GB.")
    shares = ", ".join(f"{pct(v['summary']['share_mean'])} (age {GROUP_NAMES[g]})" for g, v in cg.items() if g != "uniform")
    no_hub = [r["cone"] for r in cg["10000"]["rows"] if r["share"] > 0 and not r["reaches_hub"]]
    hub_shares = ", ".join(f"{pct(cg[g]['summary']['share_median_hub'], 0)} (age {GROUP_NAMES[g]})" for g in ("100", "1000", "10000"))
    reach = lambda g: pct(cg[g]["summary"]["reaches_hub_effective"], 0)
    lines.append(f"* **Cones grow with age.** The mean share of later updates in the cone is {shares}, with ages in steps; for "
                 f"uniformly random window steps it is {pct(cg['uniform']['summary']['share_mean'])}. The distribution has two "
                 f"modes. Among deletions with a non-empty cone, a cone that reaches one of the {st['hubs']} hubs covers a median "
                 f"of {hub_shares} of later updates. A cone that does not reach a hub stays small: at age 10,000 the median is "
                 f"{np.median(no_hub):.0f} updates, a share of {cg['10000']['summary']['share_median_nohub_effective']:.0e}. The "
                 f"fraction of these deletions whose cone reaches a hub rises with age: {reach('1')} (age 1), {reach('100')} "
                 f"(100), {reach('1000')} (1,000), {reach('10000')} (10,000).")
    lines.append("* **Absolute times** (mean per request; exact / bit-exact / count-then-decide / replay): "
                 + "; ".join(f"{'uniform ages' if g == 'uniform' else 'age ' + GROUP_NAMES[g]}: {sec(t[g]['exact']['mean'])} / "
                             f"{sec(t[g]['batch_exact']['mean'])} / {sec(t[g]['auto']['mean'])} / {sec(t[g]['replay']['mean'])}"
                             for g in s.repair) + ".")
    if s.big:
        large = [r for r in s.single if r["share"] > 0.5]
        us_exact = np.median([1e6 * r["sec_exact"] / r["recomputed_exact"] for r in large])
        us_replay = np.median([1e6 * r["sec_replay"] / r["recomputed_replay"] for r in large])
        lines.append(f"  * {s.big['n']} of the {len(s.single)} timed deletions have a cone covering more than half of the later "
                     f"updates. For them, exact repair takes a median of **{s.big['ex_rep']:.2f}x** replay's time. It spends "
                     f"{us_exact:.1f} us per recomputed update, against replay's {us_replay:.1f} us per replayed update. The "
                     f"indexed repair does per-node bookkeeping in Python (backups, step-index pushes), while replay recomputes "
                     f"whole steps in batched calls. Count-then-decide (`repair_auto(policy='predict')`) replays these "
                     f"deletions. Its time is a median of {s.big['auto_opt']:.2f}x the better of the two methods (at most "
                     f"{s.big['auto_opt_max']:.2f}x), the extra being the time to count the cone.")
    if s.overheads:
        ov = s.overheads
        replay_last = float(np.median([r["sec_replay"] for r in s.repair["1"]["rows"]]))
        inproc = ov["in_process"]
        lines.append(f"  * The times include fixed costs of the implementation that do not depend on the cone. In the experiment, "
                     f"replaying the last step took a median of {sec(replay_last)}, while processing that step normally takes "
                     f"{ms['memory']:.1f} ms. The replay path snapshots and diffs the whole {ov['num_nodes']:,} x "
                     f"{ov['memory_dim']} memory to count the changed nodes. Measured separately, in a smaller process with the "
                     f"same memory, replaying the last step took {1000 * inproc['replay_last_step_sec_median']:.1f} ms, of which "
                     f"the snapshot and diff took {1000 * inproc['snapshot_sec_median']:.1f} ms. Scanning the "
                     f"{ov['journal_steps']:,}-record journal takes another {1000 * ov['journal_scan_sec_median']:.1f} ms, which "
                     f"exact repair also pays. So replay has a fixed cost of roughly {sec(inproc['replay_last_step_sec_median'])} "
                     f"to {sec(replay_last)} per request, larger in the big experiment process, and it dominates replay at ages "
                     f"1-10. Exact repair's {sec(t['1']['exact']['median'])} at age 1 also includes fixed work: the journal scan "
                     f"and index arrays over all {ov['num_nodes']:,} nodes.")
    lines.append(f"* **Bit-exact:** batch-exact repair gave replay's memory bit for bit in "
                 f"**{sum(r['equal_batch_exact'] for r in s.requests)} of {len(s.requests)}** timed requests (single and "
                 f"user-level). Plain exact repair agrees with replay to within {s.max_diff:.1e} (max abs, float32).")
    any_kind = s.users["any"]
    lines.append(f"* **User-level requests** (all window events of a random source node; {s.users['src']['n']} users). The "
                 f"median request deletes {np.median([r['events'] for r in s.kinds['any']['rows']]):.0f} events (`any`: sent or "
                 f"received). Its first event is a median of {any_kind['age_median']:,.0f} steps old, and the mean cone is "
                 f"{pct(any_kind['share_mean'], 0)} of later updates. Mean times: exact {sec(any_kind['timing']['exact']['mean'])}, "
                 f"count-then-decide {sec(any_kind['timing']['auto']['mean'])}, replay {sec(any_kind['timing']['replay']['mean'])}.")
    uniform, user_any = s.classes["delete_age_uniform"], s.classes["user_any"]
    memory1, memory10, step10 = uniform["r_max"]["memory|0.01"], uniform["r_max"]["memory|0.1"], uniform["r_max"]["step|0.1"]
    newest = s.classes["delete_age_1"]["r_max"]
    lines.append(f"* **Request rates** (r_max = f P / c, in requests per stream day; the JSON stores them per stream hour). For "
                 f"single deletions at uniformly random ages, the 1% / 10% budgets of memory-update time give: exact "
                 f"{per_day(memory1['exact'])} / {per_day(memory10['exact'])}, count-then-decide {per_day(memory1['auto'])} / "
                 f"{per_day(memory10['auto'])}, replay {per_day(memory1['replay'])} / {per_day(memory10['replay'])}. The 10% "
                 f"budget of whole-step time gives exact {per_day(step10['exact'])} and replay {per_day(step10['replay'])} for "
                 f"the same deletions, and exact {per_day(user_any['r_max']['step|0.1']['exact'])} and replay "
                 f"{per_day(user_any['r_max']['step|0.1']['replay'])} for user-level requests (`any`). For the most recent "
                 f"deletions (age 1) it gives exact {per_day(newest['step|0.1']['exact'])} and replay "
                 f"{per_day(newest['step|0.1']['replay'])}.")
    lines.append(f"* **Answer.** Exact deletion stays cheap on this graph only for recent events. Up to an age of 100 steps "
                 f"(about {100 / st['steps_per_stream_hour']:.1f} hours of stream), exact repair takes at most "
                 f"{sec(max(t[g]['exact']['mean'] for g in ('1', '10', '100')))} on average, against {sec(t['1']['replay']['mean'])} "
                 f"to {sec(t['100']['replay']['mean'])} for replay. Older deletions with a non-empty cone mostly have cones that "
                 f"reach a hub ({reach('1000')} at 1,000 steps, about {1000 / st['steps_per_stream_hour'] / 24:.0f} days), and "
                 f"such a cone covers most later updates. For these deletions exact repair is no cheaper than replay"
                 + (f" (median {s.big['ex_rep']:.2f}x replay when the cone is more than half)" if s.big else "")
                 + f", and count-then-decide replays. In absolute terms, count-then-decide, which needs no advance knowledge of "
                 f"the cone, never took more than {sec(max(r['sec_auto'] for r in s.requests))} per request. Replay never took "
                 f"more than {sec(max(r['sec_replay'] for r in s.requests))} and exact repair never more than "
                 f"{sec(max(r['sec_exact'] for r in s.requests))}. Relative to normal processing, though, deletion is expensive, "
                 f"because this stream is cheap to process ({1000 * s.P_step:.0f} ms per stream hour for the whole step). One "
                 f"deletion of a uniformly random window event costs as much as {uniform['mean_sec']['auto'] / s.P_step:.0f} "
                 f"stream hours of normal processing. A 10% budget therefore allows about {per_day(step10['auto'])} such requests "
                 f"per stream day, one every {1 / (24 * step10['auto']):.0f} stream days.\n")
    return lines


def setup(s):
    """Machine, data, training, window and hubs."""
    tr, st, dj, ms = s.train, s.stream, s.dataset, s.ms
    start = st["machine_start"]
    if s.processes:
        processes = (", and no other experiment process was running when a request was timed" if s.processes[1] == 0 else
                     f", and {s.processes[0]}-{s.processes[1]} other experiment processes were running when requests were timed")
    else:
        processes = ""
    cpu_ratio = np.mean([sum(r["cpu_" + m] for r in s.requests) / sum(r["sec_" + m] for r in s.requests) for m in METHODS])
    lines = ["## Setup and how it was measured\n",
             f"* **Machine:** one laptop ({start['cores']} cores), CPU only, PyTorch on {st['threads']} threads per process. "
             f"Training ran first, then the experiments, one process at a time. During the experiments the 1-minute load "
             f"average was {s.load_lo:.0f}-{s.load_hi:.0f} (mean {s.load_mean:.0f})" + processes
             + ". Training ran while another session's jobs were also running (load average "
             f"{tr['machine_start']['loadavg'][0]:.0f} at the start, {tr['machine_end']['loadavg'][0]:.0f} at the end). Times "
             f"are wall-clock (`time.perf_counter`). Process CPU time is recorded too (`cpu_*`): it is about {cpu_ratio:.1f}x the "
             f"wall-clock, so the repair code mostly uses one core."]
    if dj:
        sm = dj["summary"]
        lines.append(f"* **Data:** TGB {s.data} from the Hugging Face mirror `{dj['mirror']['repo']}` (revision "
                     f"`{dj['mirror']['revision']}`, `{dj['mirror']['file']}`, {dj['bytes'] / 2 ** 20:.0f} MiB, sha256 "
                     f"`{dj['sha256']}`), read with pyarrow. It has {dj['rows']:,} events, {sm['nodes']:,} nodes and "
                     f"{dj['unique_timestamps']:,} distinct timestamps (seconds), from {dj['first_ts_utc']} to "
                     f"{dj['last_ts_utc']} UTC. The split is TGB's chronological 70/15/15 (training up to the 0.70 quantile of the "
                     f"timestamps, {dj['q70_utc']}; test after the 0.85 quantile, {dj['q85_utc']}). That gives {sm['train']:,} "
                     f"training, {sm['val']:,} validation and {sm['test']:,} test events (`TGB_SPLITS` in `lategraph/data.py`: "
                     f"{dj['split_dates_utc'][0]} / {dj['split_dates_utc'][1]}). The edge weight is the 1-d edge feature.")
    if tr:
        lines.append(f"* **Training** (`scripts/train_tgn_scale.py`, same model and loop as `scripts/train_tgn.py`: batch 200, "
                     f"Adam 1e-4, one random negative per positive). Another epoch starts only if it would end within "
                     f"{tr['config']['hours']:g} h. Checkpoint `{tr['tag']}`. Validation AP covers all {tr['val_events']:,} "
                     f"validation events.")
    short_grid = dj and dj["default_grid"]["steps"] != st["window_steps"]
    lines.append(f"* **Window:** the whole test period ({st['window_events']:,} events, {st['window_start']} to "
                 f"{st['window_end']} UTC, {st['stream_hours']:.0f} stream hours) in {st['window_steps']:,} steps of 200 events"
                 + (f". The default grid has {dj['default_grid']['steps']:,} steps; its last step holds only the "
                    f"{dj['default_grid']['last_step_events']} events of the final timestamp. With one step fewer, these events "
                    f"join the last step ({dj['window_grid']['last_step_events']} events), so age 1 is a full step"
                    if short_grid else "")
                 + f". The history ({st['history_events']:,} events) is processed first in {st['history_pass_sec']:.0f} s. The "
                 f"window has {st['window_updates']:,} memory updates ({st['updates_per_step_median']:.0f} per step, median) and "
                 f"a {st['journal_GB']:.2f} GB journal; the process peaked at {s.rates.get('rss_GB', float('nan')):.1f} GB. "
                 f"Requests arrive after the last step, so an edit's age is the number of window steps after it.")
    lines.append(f"* **Normal processing** is one pass over the window as a deployed TGN would run it: score each step's events "
                 f"against one random negative each, insert them into the time-ordered neighbour store, then update the memory "
                 f"with the journal. Per step: scoring {ms['score']:.2f} ms, store {ms['store']:.2f} ms, memory "
                 f"{ms['memory']:.2f} ms.")
    lines.append(f"* **Hubs:** {st['hubs']} nodes are updated in at least {100 * st['hub_share']:.0f}% of the window's steps "
                 f"(the hub definition of `scripts/cone_percolation.py`). They make {pct(st['hub_update_share'])} of the "
                 f"updates.\n")
    return lines


def cones_section(s):
    """Section 1: structural cones of single deletions, by age."""
    rows = []
    for g, v in s.cones.items():
        x = v["summary"]
        nohub = x["share_median_nohub_effective"]
        rows.append([GROUP_NAMES.get(g, g), x["n"], f"{x['age_median']:,.0f}", pct(x["cone_nonempty"], 0), pct(x["share_mean"]),
                     pct(x["share_median_effective"]), pct(x["over_half"], 0), pct(x["reaches_hub_effective"], 0),
                     pct(x["share_median_hub"]), f"{nohub:.1e}" if nohub else "n/a",
                     f"{x.get('hub_after_median_steps', float('nan')):.0f}", f"{x['ms_count_median']:.0f} / {x['ms_count_max']:.0f}"])
    return ["## 1. Structural cones of single deletions, by age (`cones_tgbl-coin.json`)\n",
            "`structural_cone()` counts the updates exact repair would recompute, without computing any. The share is the cone "
            "divided by all updates from the edited step to the end of the window. Ages 1 and 10 are exact (all deletions come "
            "from one step); other ages are uniform within +-10%. `uniform` means uniformly random window steps. A cone *reaches "
            "a hub* when some hub's memory changes (`cone_percolation.first_hub_step`). \"if > 0\" means among the deletions "
            "that have a non-empty cone. A cone is empty when each endpoint falls into one of two cases. Either the deleted "
            "event was not its latest event in the step (TGN's last-message aggregation reads only the latest), or it was the "
            "endpoint's only event there and the endpoint is not updated again in the window. In the second case the "
            "endpoint's update is dropped and its memory reverts to before the step, but nothing is recomputed.\n",
            table(["age (steps)", "deletions", "median age", "non-empty cone", "mean share", "median share (if > 0)",
                   "share > 1/2", "reach a hub (if > 0)", "median share, hub reached",
                   "median share, no hub (if > 0; fraction)", "steps to the hub (median)", "count ms (median / max)"], rows) + "\n"]


def timing_section(s):
    """Section 2: wall-clock times of exact repair, bit-exact repair and replay for the same deletions."""
    mean_median = lambda t, m: f"{sec(t[m]['mean'])} ({sec(t[m]['median'])})"
    rows = []
    for g, group in s.repair.items():
        t = group["summary"]["timing"]
        rows.append([GROUP_NAMES.get(g, g), t["n"], mean_median(t, "replay"), mean_median(t, "exact"),
                     mean_median(t, "batch_exact"), mean_median(t, "auto"), f"{t['exact']['over_replay_total']:.2f}",
                     pct(t["batch_exact"]["equal_replay"], 0), pct(t["exact"]["equal_replay"], 0),
                     f"{t['exact']['maxdiff']:.1e}", pct(t["auto_replay_chosen"], 0), f"{t['load1_mean']:.0f}"])
    pooled = [[x["label"], x["n"], f"{x['age']:,.0f}", pct(x["share"], 2), sec(x["replay"]), sec(x["exact"]), f"{x['ex_rep']:.2f}",
               f"{x['be_rep']:.2f}", f"{x['auto_opt']:.2f} ({x['auto_opt_max']:.2f})"] for x in s.sizes]
    return ["## 2. Wall-clock of exact repair, bit-exact repair and replay for the same deletions (`repair_tgbl-coin.json`)\n",
            "For the first 20 deletions of every group above, each method starts from the same journaled state: rollback + "
            "replay (`repair('replay')`), exact repair with the step index (`repair('exact')`), bit-exact repair "
            "(`repair('exact', batch_exact=True)`) and count-then-decide (`repair_auto(policy='predict')`, which counts the cone "
            "and replays if it covers more than half of the window's updates). Means are shown, medians in brackets. \"= "
            "replay\" is the share of requests whose memory and last-update times equal replay's bit for bit.\n",
            table(["age", "n", "replay", "exact", "bit-exact", "count-then-decide", "exact / replay (total time)",
                   "bit-exact = replay", "exact = replay", "exact max abs diff", "count-then-decide replayed", "load avg"],
                  rows) + "\n",
            "Plain exact repair differs from replay in the last bits whenever an edited step is recomputed with a different "
            "number of rows. This includes empty cones whose deleted event was an endpoint's only event in its step: replay "
            "recomputes that step with one row fewer, and float32 rounding changes for a few nodes. Bit-exact repair recomputes "
            "every edited and visited step in full, with replay's shapes, for exactly this reason.\n",
            "Pooled over the groups, by cone size (medians):\n",
            table(["timed single deletions", "n", "age", "share", "replay", "exact", "exact / replay", "bit-exact / replay",
                   "count-then-decide / better of the two (max)"], pooled) + "\n"]


def users_section(s):
    """Section 3: requests at the user level."""
    rows = []
    for kind, v in s.kinds.items():
        x, t, rs = v["summary"], v["summary"]["timing"], v["rows"]
        events = [r["events"] for r in rs]
        rows.append([kind, x["n"], f"{np.median(events):.0f} ({min(events)}-{max(events)})", f"{x['age_median']:,.0f}",
                     pct(x["cone_nonempty"], 0), pct(x["share_mean"], 0), pct(x["reaches_hub"], 0),
                     f"{sec(t['replay']['mean'])} ({sec(t['replay']['median'])})",
                     f"{sec(t['exact']['mean'])} ({sec(t['exact']['median'])})", sec(t["batch_exact"]["mean"]),
                     sec(t["auto"]["mean"]), f"{t['exact']['over_replay_total']:.2f}", pct(t["batch_exact"]["equal_replay"], 0)])
    return ["## 3. User-level requests (`users_tgbl-coin.json`)\n",
            "Each request deletes all window events of a random source node of the window at once (sampled as in "
            "`cone_sweep.py --requests`, seed 1). `src` is cone_sweep's definition (the events the node sent); `any` also "
            "includes the events it received. The age is the number of steps after the node's first deleted event. Times are "
            "means, medians in brackets.\n",
            table(["request", "n", "events (median, range)", "median age", "non-empty cone", "mean share", "reach a hub",
                   "replay", "exact", "bit-exact", "count-then-decide", "exact / replay (total)", "bit-exact = replay"], rows)
            + "\n"]


def rates_section(s):
    """Section 4: the model of request rates."""
    st = s.stream
    lines = ["## 4. Request-rate model (`rates_tgbl-coin.json`)\n",
             "Suppose requests of one class arrive at r per hour of stream, and each costs c seconds (the class's mean above). "
             "Then repair adds r c seconds per stream hour. The largest rate that stays within a fraction f of the stream's "
             f"normal processing time per stream hour P is r_max = f P / c. P is either the memory updates alone "
             f"({1000 * s.P_memory:.1f} ms per stream hour) or the whole step: scoring, store and memory "
             f"({1000 * s.P_step:.0f} ms). In the tables, r_max is in **requests per stream day** (divide by 24 for requests "
             f"per stream hour, the unit of the JSON file). For scale: the stream has {24 * st['events_per_stream_hour']:,.0f} "
             f"events and {24 * st['steps_per_stream_hour']:.0f} steps per stream day.\n"]
    for part, label in (("memory", "P = memory updates only"), ("step", "P = whole step (scoring + store + memory)")):
        rows = []
        for name, e in s.classes.items():
            r1, r10 = e["r_max"][f"{part}|0.01"], e["r_max"][f"{part}|0.1"]
            g = name.replace("delete_age_", "")
            if name.startswith("delete_age_"):
                what = "single, uniform ages" if g == "uniform" else f"single, age {GROUP_NAMES[g]}"
            else:
                what = name.replace("user_", "user, ")
            rows.append([what, e["n"], sec(e["mean_sec"]["exact"]), sec(e["mean_sec"]["auto"]), sec(e["mean_sec"]["replay"]),
                         per_day(r1["exact"]), per_day(r1["batch_exact"]), per_day(r1["auto"]), per_day(r1["replay"]),
                         per_day(r10["exact"]), per_day(r10["batch_exact"]), per_day(r10["auto"]), per_day(r10["replay"])])
        lines.append(f"**{label}**\n")
        lines.append(table(["requests", "n", "mean exact", "mean count-then-decide", "mean replay", "1%: exact",
                            "1%: bit-exact", "1%: count-then-decide", "1%: replay", "10%: exact", "10%: bit-exact",
                            "10%: count-then-decide", "10%: replay"], rows) + "\n")
    return lines


def limitations(s):
    """Limitations of the study."""
    tr, st = s.train, s.stream
    replay_age1 = [r["sec_replay"] for r in s.repair["1"]["rows"]]
    items = [
        f"One model, one seed and {tr['epochs_run'] if tr else '?'} epoch of training, because of the 2-hour budget. The AP "
        "uses one random negative per positive, not TGB's official negatives or MRR. The validation AP logged during training "
        "(memory carried over from training) is much higher than with the memory rebuilt from the history using the final "
        "weights. That rebuilt memory is the one all deletion experiments use. Cone sizes do not depend on the weights; the "
        "repair times barely do.",
        f"A shared laptop. Training overlapped with another session's jobs (load average up to "
        f"{max(tr['machine_start']['loadavg'][0], tr['machine_end']['loadavg'][0]) if tr else float('nan'):.0f}). The "
        f"experiments ran with a load average of {s.load_lo:.0f}-{s.load_hi:.0f} on 16 cores, on 4 PyTorch threads. The repair "
        "code mostly uses one core, and the operating system may schedule it on slower cores. Absolute times would change on "
        "another machine; the ratios between methods are more robust.",
        "All requests come at one point in time, after the last test step, against one journaled state. Ages 1 and 10 sample "
        "the events of a single step each. The number of samples is modest: 100-200 cones per group, 20 timed deletions per "
        f"group and {s.users['src']['n']} users. Each request was timed once per method, without repetitions. The first "
        f"replay of the run took {sec(replay_age1[0])} at age 1, against a median of {sec(float(np.median(replay_age1)))}, "
        f"because it includes warm-up. Means of the costs are skewed by this and by the bimodal cones, so medians are given "
        f"as well.",
        "The times measure this research implementation. The indexed exact repair loops in Python per node (backup, "
        "step-index pushes), which makes it slower than replay once the cone covers most of the window. Replay carries a "
        "fixed snapshot of the whole memory. Both scan the journal per request. A production implementation could change "
        "these constants, but not the cone sizes.",
        "Only events inside the journaled window can be repaired. The window is the test month; deleting older (training or "
        f"validation) events would need a pass over the history ({st['history_pass_sec']:.0f} s here) or a longer journal "
        f"(about {st['journal_GB'] / st['window_steps'] * 1000:.2f} GB per 1,000 steps). Only the memory is repaired. The "
        "trained weights still contain training-period events, which needs unlearning or retraining.",
        "The rate model is deliberately simple. Requests are served one at a time at their class's mean cost; there is no "
        "queueing or batching. Batching favours replay: one replay from the oldest request serves a whole batch, and an exact "
        "repair of a batch costs the union of its cones. P counts one negative per event. A deployment that scores many "
        "candidates per query has a larger P and hence a larger r_max.",
        "User-level requests take a random *source* address of the window; coin addresses are not people, and hub addresses "
        "(exchanges, contracts) are rare in a uniform sample. Only TGN's default configuration (GRU memory, LastAggregator, "
        "steps of 200 events) was run at this scale.",
        f"Plain exact repair is exact up to float32 rounding (max abs difference {s.max_diff:.1e} after the longest cones). "
        "The bit-for-bit claim holds only for batch-exact repair, and only for the requests timed here.",
    ]
    return ["## Limitations\n"] + [f"* {x}" for x in items]


def main():
    """Read the result files of the study and write the summary."""
    parser = argparse.ArgumentParser(description="Write results/scale/SUMMARY.md from the scale study's result files.")
    parser.add_argument("--data", default="tgbl-coin")
    parser.add_argument("--dir", default=str(REPO / "results" / "scale"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    study = Study(Path(args.dir), args.data)
    lines = (key_numbers(study) + setup(study) + cones_section(study) + timing_section(study) + users_section(study)
             + rates_section(study) + limitations(study))
    out = Path(args.out or Path(args.dir) / "SUMMARY.md")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
