"""Facts about the data and the experimental protocols quoted by the final report and the blog post, computed here so
that no number has to be typed by hand. Writes results/final_facts.json, which scripts/make_numbers_final.py reads.

  python scripts/final_facts.py

* tgbl-review: the timestamps are whole days, so the grid of 200-event steps (a boundary at every 200th test event,
  with each event's step set by its time) puts all events of a day into one step and leaves the others empty. Counted
  are the steps, the non-empty steps and their events, and the days covered by the 100-step window of the exactness
  and timing benchmarks and by the 20 and 50 steps that follow the request in the attacks.
* the sizes of tgbl-review and of the JODIE datasets, and the split of SEC Form 4 (by date, hence not 70/15/15);
* the deletion pairs of the attacks (selected as in scripts/run_lira.py, with the default K and seeds): how often a
  pair that was never seen shares its item with a deleted pair (in which case a reset also zeroes one of its memories),
  how many interactions a candidate pair has, and how many of the deleted pairs were ever written into a memory (only
  those can leave a trace there);
* the benchmark edits that change a memory without recomputing a single update (an endpoint whose only event in the
  step was deleted simply gets back its memory from before the step).
"""
import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from lategraph import paths                         # noqa: E402
from lategraph.data import BatchGrid, load          # noqa: E402

RESULTS = paths.RESULTS
JODIE = ("wikipedia", "reddit", "mooc", "lastfm")


def load_script(name):
    """Import a script from this folder as a module."""
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def review_facts():
    """Steps, non-empty steps and days in the test period of tgbl-review, and its size."""
    S = load("tgbl-review")
    t = S.t.numpy()
    day = 86400 if np.all(t % 86400 == 0) else 1             # day-resolution timestamps in seconds, or day numbers
    test = torch.arange(S.test0, S.num_events)
    grid = BatchGrid(S.t, S.test0, 200)
    step = grid.step_of_time(S.t[test]).numpy()
    counts = np.bincount(step[(step >= 0) & (step < grid.J)], minlength=grid.J)
    nonempty = counts[counts > 0]

    def days_of(first, end):
        """Number of distinct days among the test events of steps first..end-1."""
        chosen = (step >= first) & (step < end)
        return int(np.unique(t[test.numpy()[chosen]] // day).size)

    window = BatchGrid(S.t, S.test0, 200, 100)                # exactness and timing window: its first 100 steps
    step100 = window.step_of_time(S.t[test]).numpy()
    in_window = (step100 >= 0) & (step100 < window.J)
    request = int(0.5 * grid.J)                                # request step of the attacks
    return dict(events=int(S.num_events), nodes=int(S.num_nodes), steps=int(grid.J), nonempty_steps=int(nonempty.size),
                events_per_nonempty_step_median=float(np.median(nonempty)),
                window100_days=int(np.unique(t[test.numpy()[in_window]] // day).size),
                window100_events=int(in_window.sum()), after20_days=days_of(request, request + 20),
                after50_days=days_of(request, request + 50), timestamp_unit_seconds=int(day),
                test_days=int(np.unique(t[S.test0:] // day).size))


def attack_seeds(data):
    """Seeds of the interaction-level attacks on the standard TGN of ``data`` (results/lira)."""
    seeds = set()
    for path in glob.glob(str(RESULTS / "lira" / f"lira_tgn_{data}_s*_p*.json")):
        config = json.load(open(path))["config"]
        if config["model"] == f"tgn_{data}_s{config['seed']}":
            seeds.add(config["seed"])
    return sorted(seeds)


def last_events(S, step, events):
    """Those of the events ``events`` (ids) that are the last event of one of their two nodes in their step. With
    TGN's ``LastAggregator`` an event is written into a memory only in that case (the rule of
    ``RetroactiveTGNMemory.choose``: the latest time wins, and equal times go to the larger event id)."""
    node = np.r_[S.src.numpy()[events], S.dst.numpy()[events]]
    eid = np.r_[events, events]
    order = np.lexsort((eid, S.t.numpy()[eid], step[eid], node))     # by node, then step, then time, then event id
    node, node_step = node[order], step[eid][order]
    last = np.r_[(node[1:] != node[:-1]) | (node_step[1:] != node_step[:-1]), True]    # end of each (node, step)
    return np.unique(eid[order][last])


def pair_facts(data, seeds, run_lira):
    """Facts about the candidate pairs of the attack, for each seed and on average: how often a never-seen pair
    shares its item with a deleted pair; how many interactions a candidate pair has; and the share of the deleted
    pairs that were written into a memory of the deployed stream (the stream without the never-seen pairs), which
    means that one of their interactions is the last event of its user or of its item in its step."""
    S = load(data)
    grid = BatchGrid(S.t, S.test0, 200)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    shares, written, sizes = [], [], []
    for seed in seeds:
        deleted, never, pair_events, pre_end = run_lira.select_pairs(S, step, int(0.5 * grid.J), 1000,
                                                                     np.random.default_rng(seed))
        deleted_items = {item for _, item in deleted}
        shares.append(float(np.mean([item in deleted_items for _, item in never])))
        hidden = np.zeros(S.num_events, dtype=bool)                  # never-seen pairs are not in the deployed stream
        for pair in never:
            hidden[pair_events[pair]] = True
        deployed = np.arange(S.test0, pre_end)                       # the test events before the request
        last = set(last_events(S, step.numpy(), deployed[~hidden[deployed]]).tolist())
        written.append(float(np.mean([any(e in last for e in pair_events[pair]) for pair in deleted])))
        sizes.append(float(np.mean([len(pair_events[pair]) for pair in deleted + never])))
    return dict(seeds=seeds, never_seen_shares_item=float(np.mean(shares)), per_seed=shares,
                deleted_written=float(np.mean(written)), deleted_written_per_seed=written,
                events_per_pair=float(np.mean(sizes)), events_per_pair_per_seed=sizes)


def bench_facts():
    """For each dataset: the trials of the single-edit benchmark, how many changed a memory, and how many of those
    recomputed no update."""
    out = {}
    for data in (*JODIE, "tgbl-review"):
        path = RESULTS / "bench" / f"bench_{data}.json"
        if path.exists():
            trials = json.load(open(path))["single"]["trials_detail"]
            effective = [r for r in trials if r["changed"] > 0]
            out[data] = dict(trials=len(trials), effective=len(effective),
                             effective_no_recompute=sum(r["recomputed"] == 0 for r in effective))
    return out


run_lira = load_script("run_lira")
out = {"tgbl-review": review_facts()}
print("tgbl-review", out["tgbl-review"], flush=True)
out["jodie"] = {}
for data in JODIE:
    S = load(data)
    out["jodie"][data] = dict(events=int(S.num_events), nodes=int(S.num_nodes))
print("jodie", out["jodie"], flush=True)
sec = load("sec")
n = sec.num_events
out["sec"] = dict(events=int(n), train_frac=sec.val0 / n, val_frac=(sec.test0 - sec.val0) / n,
                  test_frac=(n - sec.test0) / n)
print("sec", out["sec"], flush=True)
out["pairs"] = {}
for data in (*JODIE, "tgbl-review"):
    seeds = attack_seeds(data)
    if seeds:
        out["pairs"][data] = pair_facts(data, seeds, run_lira)
        print(data, out["pairs"][data], flush=True)
out["bench"] = bench_facts()
print("bench", out["bench"])
json.dump(out, open(RESULTS / "final_facts.json", "w"), indent=1)
print("wrote", RESULTS / "final_facts.json")
