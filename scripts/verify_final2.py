"""Independent check of the numbers from scripts/make_numbers_final2.py (the blog post, version 2). Each value is
recomputed from the result files of the individual runs with separate code and compared with report/numbers2.json (or,
when LATEGRAPH_BLOG_DIR is set, with the blog post's copy in that folder). In that case the blog template is also
checked for numbers typed by hand (each number in its prose has to be a {{Macro}} placeholder or a listed design
constant), and each placeholder has to be recomputed either here or by scripts/verify_final.py (which this script runs).

  python scripts/verify_final2.py [--list-checked]   (exit status 1 if any check fails; --list-checked also prints, as
                                                       JSON, every macro recomputed here or by verify_final.py)
"""
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean, median

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
BLOG_SET = bool(os.environ.get("LATEGRAPH_BLOG_DIR"))   # blog post folder (macro files and template), if given
BLOG = Path(os.environ["LATEGRAPH_BLOG_DIR"]) if BLOG_SET else REPO / "report"
N = json.load(open(BLOG / "numbers2.json"))           # from scripts/make_numbers_final2.py
N1 = json.load(open(BLOG / "numbers.json"))           # from scripts/make_numbers_final.py (blog v1, still in use)
LAB = {"wikipedia": "Wiki", "reddit": "Reddit", "mooc": "Mooc", "lastfm": "Lastfm"}
tally = {"ok": 0, "bad": 0}
CHECKED = set()                                       # all macros checked here (needed by the coverage test at the end)


def verdict(holds, message):
    """Count a check, and print ``message`` if it fails."""
    if holds:
        tally["ok"] += 1
    else:
        tally["bad"] += 1
        print(message)


def check(name, value, fmt):
    """Compare a recomputed value, formatted with ``fmt``, with the blog's numbers2.json."""
    CHECKED.add(name)
    if name not in N:
        verdict(False, f"  FAIL {name} missing from numbers2.json")
        return
    recomputed = fmt.format(value)
    verdict(recomputed == N[name], f"  FAIL {name}: recomputed {recomputed}, numbers2.json has {N[name]}")


def check1(name, value, fmt):
    """Like check(), for a number in the blog's numbers.json."""
    CHECKED.add(name)
    recomputed = fmt.format(value)
    verdict(N1.get(name) == recomputed, f"  FAIL {name}: recomputed {recomputed}, numbers.json has {N1.get(name)}")


def js(path):
    """Load a result file."""
    with open(path) as f:
        return json.load(f)


def serving(data):
    """The serving-cost run of a dataset used by the blog: the re-timed one (results/serving_v2) if present, else the
    first."""
    p = R / "serving_v2" / f"latency_{data}.json"
    return p if p.exists() else R / "serving" / f"latency_{data}.json"


def files(folder, pattern):
    """Paths in results/<folder> whose names match the regular expression ``pattern``, sorted by name."""
    d = R / folder
    return sorted(d / f for f in os.listdir(d) if re.fullmatch(pattern, f)) if d.exists() else []


def runs(folder, pattern):
    """The result files of files(folder, pattern), loaded."""
    return [js(p) for p in files(folder, pattern)]


def total(r, m, key="recomputed"):
    """Sum of ``key`` over the requests of a run with repeated requests, for method ``m`` (0 for requests that lack
    it)."""
    return sum(q["methods"][m][key] for q in r["requests"] if m in q["methods"])


def replay_total(r, key="recomputed"):
    """Sum of ``key`` for replaying at every request of a run with repeated requests."""
    return sum(q["replay"][key] for q in r["requests"])


print("== Pt: test AP under both protocols")
memory_free_seeds = []
for data, n in LAB.items():
    for label, suffix in (("Gru", ""), ("Jodie", "_jodie"), ("Ssm", "_ssm0.9c0.8"), ("Nomem", "_nomem"), ("Mixer", "_mixer")):
        pairs = [(js(p)["test_ap"], js(R / "test_ap_carried" / p.name)["test_ap"])
                 for p in files("test_ap", rf"tgn_{data}_s\d{re.escape(suffix)}\.json") if (R / "test_ap_carried" / p.name).exists()]
        if pairs:
            rebuilt, carried = [a for a, _ in pairs], [b for _, b in pairs]
            check(f"PtRebuilt{label}{n}", mean(rebuilt), "{:.3f}")
            check(f"PtCarried{label}{n}", mean(carried), "{:.3f}")
            check(f"PtGap{label}{n}", 100 * (mean(carried) - mean(rebuilt)), "{:.1f}")
            check(f"PtSeeds{label}{n}", len(rebuilt), "{:d}")
            if label in ("Mixer", "Nomem") and data != "lastfm":
                memory_free_seeds.append(len(rebuilt))
    dygformer = [js(p)["test_ap"] for p in files("dygformer", rf"dygformer_{data}_s\d\.json")]
    if dygformer:
        check(f"PtDyg{n}", mean(dygformer), "{:.3f}")
        check(f"PtDygSeeds{n}", len(dygformer), "{:d}")
if memory_free_seeds:
    check("MfSeedsMin", min(memory_free_seeds), "{:d}")
    check("MfSeedsMax", max(memory_free_seeds), "{:d}")

print("== Dq / Sv: DyGFormer on the same queries, serving cost")
for data, n in LAB.items():
    same = runs("dygformer", rf"same_queries_{data}_s\d\.json")
    if same:
        check(f"DqDyg{n}", mean(x["dygformer"] for x in same), "{:.3f}")
    if serving(data).exists():
        s = js(serving(data))
        check(f"SvDygRatio{n}", s["dyg_score_batch_sec"] / s["tgn_score_batch_sec"], "{:,.0f}")
        check(f"SvTgnMs{n}", 1e3 * s["tgn_score_batch_sec"], "{:.1f}")

print("== Bi: block-invariant updates")
every_block, every_normal = [], []
for data, n in LAB.items():
    p = R / "blockinv" / f"blockinv_{data}_s0.json"
    if not p.exists():
        continue
    trials = js(p)["trials"]
    every_block += [t["block|exact"]["bit_identical"] for t in trials]
    every_normal += [t["normal|exact"]["bit_identical"] for t in trials]
    check(f"BiNormalExactPct{n}", 100 * mean(t["normal|exact"]["bit_identical"] for t in trials), "{:.0f}")
    for kind, label in (("user", "User"), ("event", "Event")):
        sub = [t for t in trials if t["kind"] == kind]
        if sub:
            check(f"BiMsNormalExact{label}{n}", median(t["normal|exact"]["ms"] for t in sub), "{:.1f}")
            check(f"BiMsBlockExact{label}{n}", median(t["block|exact"]["ms"] for t in sub), "{:.1f}")
            check(f"BiMsReplay{label}{n}", median(t["normal|replay"]["ms"] for t in sub), "{:.1f}")
if every_block:
    check("BiBlockExactPctAll", 100 * mean(every_block), "{:.0f}")
    check("BiTrialsAll", len(every_block), "{:,}")
    check("BiNormalExactPctAll", 100 * mean(every_normal), "{:.0f}")
# claim in Table 3's caption: the (kind of request, dataset) cells where replay beats both cone-only repairs
BEATS = {("events", "reddit"), ("events", "lastfm"), ("user", "lastfm"), ("users50", "reddit"), ("users50", "mooc"),
         ("users50", "lastfm")}
beats = set()
for data in LAB:
    p = R / "blockinv" / f"blockinv_{data}_s0.json"
    if p.exists():
        trials = js(p)["trials"]
        for kind in ("event", "events", "user", "users50"):
            med = {v: median(t[v]["ms"] for t in trials if t["kind"] == kind) for v in ("normal|exact", "block|exact", "normal|replay")}
            if med["normal|replay"] < min(med["normal|exact"], med["block|exact"]):
                beats.add((kind, data))
verdict(beats == BEATS, f"  FAIL Table 3's caption: replay beats both cone-only repairs in {sorted(beats)}, "
                        f"the caption names {sorted(BEATS)}")

print("== Lb: pair-level attack with block-invariant memories")
block_pairs = runs("lira_block", r"lira_.*_block64\.json")
if block_pairs:
    aucs = [r["methods"]["exact"][f]["auc"] for r in block_pairs for f in ("logit", "cosine")]
    check("LbExactAucMin", min(aucs), "{:.3f}")
    check("LbExactAucMax", max(aucs), "{:.3f}")
    check("LbRuns", len(block_pairs), "{:d}")

print("== Ul / Un / Ub: user-level deletion")
for data, n in LAB.items():
    for prefix, pattern in (("Ul", rf"lira_users_{data}_s\d\.json"), ("Un", rf"lira_users_{data}_s\d_new\.json")):
        rs = runs("lira_users", pattern)
        for m, label in (("store", "Store"), ("reset", "Reset"), ("exact", "Exact"), ("bexact", "Bexact")):
            have = [r for r in rs if m in r["methods"]]
            if have:
                check(f"{prefix}Q{label}{n}", mean(r["methods"][m]["logit"]["auc"] for r in have), "{:.2f}")
                check(f"{prefix}W{label}{n}", mean(r["methods"][m]["cosine"]["auc"] for r in have), "{:.2f}")
        if rs and prefix == "Ul":
            costs = [(r["repair_cost"]["exact"]["recomputed"], r["repair_cost"]["replay"]["recomputed"]) for r in rs]
            check(f"UlShareExact{n}", 100 * mean(a / max(b, 1) for a, b in costs), "{:.0f}")
            for m, label in (("exact", "Exact"), ("replay", "Replay")):     # median time of each deletion of 300 users
                check(f"UlMs{label}{n}", 1e3 * median([r["repair_cost"][m]["sec"] for r in rs]), "{:,.0f}")
            check(f"UlFasterExact{n}", sum(r["repair_cost"]["exact"]["sec"] < r["repair_cost"]["replay"]["sec"] for r in rs), "{:d}")
block_users = [r for data in LAB for r in runs("lira_users", rf"lira_users_{data}_s\d_block64\.json")
               + runs("lira_users_rep", rf"lira_users_{data}_s\d_R8_block64\.json")]
if block_users:
    aucs = [r["methods"]["exact"][f]["auc"] for r in block_users for f in ("logit", "cosine")]
    check("UbExactAucMax", max(aucs), "{:.3f}")
    check("UbExactAucMin", min(aucs), "{:.3f}")
    check("UbRunsAll", len(block_users), "{:d}")

print("== Rr / Rb: repeated requests")
for data, n in LAB.items():
    for prefix, pattern in (("Rr", rf"lira_users_{data}_s\d_R8\.json"), ("Rb", rf"lira_users_{data}_s\d_R8_block64\.json")):
        rs = runs("lira_users_rep", pattern)
        if not rs:
            continue
        check(f"{prefix}QStore{n}", mean(r["methods"]["store"]["logit"]["auc"] for r in rs), "{:.2f}")
        check(f"{prefix}QExact{n}", mean(r["methods"]["exact"]["logit"]["auc"] for r in rs), "{:.2f}")
        each = [replay_total(r) for r in rs]
        exact = [sum(q["methods"]["exact"]["recomputed"] for q in r["requests"]) for r in rs]
        check(f"{prefix}ExactShare{n}", 100 * mean(a / b for a, b in zip(exact, each)), "{:.0f}")
        check(f"{prefix}BatchGain{n}", mean(b / r["batched_replay"]["recomputed"] for b, r in zip(each, rs)), "{:.1f}")
        check(f"{prefix}Drift{n}", max(max(q.get("maxdiff_exact_bexact", 0.0) for q in r["requests"]) for r in rs), "{:.1e}")
for data, n in LAB.items():
    rs = runs("lira_users_rep", rf"lira_users_{data}_s\d_crnn0\.9_R8\.json")
    if rs:
        check(f"RcQCert{n}", mean(r["methods"]["cert:0.02"]["logit"]["auc"] for r in rs), "{:.2f}")

print("== Sr / Ba / Pf: scale study, edit-age benchmark, PyG fixes")
retime_file = R / "scale" / "retime_tgbl-coin.json"
retime = js(retime_file) if retime_file.exists() else None
if retime:
    check("CoinJournalGB", retime["journal_GB"], "{:.1f}")
    check("CoinMemoryGB", retime["memory_GB"], "{:.2f}")
    for g, label in (("1", "One"), ("100", "Hundred"), ("1000", "Thousand")):
        rows = retime["groups"][g]["rows"]
        fmt = "{:,.1f}" if g == "1" else "{:,.0f}"
        check(f"SrExactMed{label}", 1e3 * median(x["sec_exact"] for x in rows), fmt)
        check(f"SrReplayMed{label}", 1e3 * median(x["sec_replay"] for x in rows), fmt)
        check(f"SrBexactMed{label}", 1e3 * median(x["sec_batch_exact"] for x in rows), fmt)
block_scale = R / "scale" / "blockinv_tgbl-coin.json"
if block_scale.exists():
    groups = js(block_scale)["groups"]
    rows = [r for g in groups.values() for r in g["rows"]]
    check("SbEqAll", 100 * mean(r["equal"] for r in rows), "{:.0f}")
    check("SbNAll", len(rows), "{:d}")
    for g, label in (("1", "One"), ("1000", "Thousand")):
        fmt = "{:,.1f}" if g == "1" else "{:,.0f}"
        check(f"SbExactMed{label}", 1e3 * median(r["sec_exact"] for r in groups[g]["rows"]), fmt)
        check(f"SbReplayMed{label}", 1e3 * median(r["sec_replay"] for r in groups[g]["rows"]), fmt)
for data, n in LAB.items():
    p = R / "bench_age" / f"bench_age_{data}.json"
    if not p.exists():
        continue
    trials = js(p)["trials"]
    speed = [t["ms_replay"] / max(t["ms_indexed"], 1e-6) for t in trials if t["recomputed"] > 0 and t["age_steps"] <= 100]
    if speed:
        check(f"BaHundredSpeed{n}", median(speed), "{:.1f}")
    ages, speed = zip(*[(t["age_steps"], t["ms_replay"] / max(t["ms_indexed"], 1e-6)) for t in trials if t["recomputed"] > 0])
    check(f"BaAllSpeed{n}", median(speed), "{:.1f}")
    check(f"BaFasterPct{n}", 100 * sum(x > 1 for x in speed) / len(speed), "{:.0f}")
    check(f"BaFiftySpeed{n}", median(x for a, x in zip(ages, speed) if a <= 50), "{:.1f}")
    check(f"BaOldSpeed{n}", median(x for a, x in zip(ages, speed) if a > 50), "{:.1f}")
review = [js(p)["methods"] for p in files("stream", r"tgn_tgbl-review_s\d_rand_bq200_d\d\.json")]   # tgbl-review runs
if review:
    check1("ArrivalRelReview", mean(100 * m["arrival"]["dmrr_vs_exact_rand"][0] / m["exact"]["mrr"] for m in review), "{:+.2f}")
for data, n in (("wikipedia", "Wiki"), ("reddit", "Reddit"), ("mooc", "Mooc"), ("lastfm", "Lastfm"), ("tgbl-review", "Review")):
    check1(f"Seeds{n}", len(files("stream", rf"tgn_{data}_s\d_rand_bq200_d\d\.json")), "{:d}")   # runs per mean
for data, n in (("wikipedia", "Wiki"), ("reddit", "Reddit"), ("mooc", "Mooc")):                  # by seed, on arrival
    per_seed = [100 * m["arrival"]["dmrr_vs_exact_rand"][0] / m["exact"]["mrr"]
                for m in (js(p)["methods"] for p in files("stream", rf"tgn_{data}_s\d_rand_bq200_d\d\.json"))]
    if per_seed:
        check(f"ArrivalRelMin{n}", min(per_seed), "{:+.1f}")
        check(f"ArrivalRelMax{n}", max(per_seed), "{:+.1f}")
deltas = []
for fixed, original in (("test_ap_pygfixed", "test_ap"), ("test_ap_pygfixed_carried", "test_ap_carried")):
    for p in files(fixed, r"tgn_.*_s\d\.json"):
        if (R / original / p.name).exists():
            deltas.append(abs(js(p)["test_ap"] - js(R / original / p.name)["test_ap"]))
if deltas:
    check("PfMaxDelta", max(deltas), "{:.3f}")
    check("PfEvals", len(deltas), "{:d}")

# ---- other numbers of the blog, recomputed here from the per-run files or the raw data (separate code)
print("== Bi / Mk: block-invariant updates (medians over datasets, Intel MKL)")
block = {d: js(R / "blockinv" / f"blockinv_{d}_s0.json") for d in LAB if (R / "blockinv" / f"blockinv_{d}_s0.json").exists()}
if block:
    for kind, label in (("event", "Event"), ("events", "Events"), ("user", "User"), ("users50", "Users")):
        for v, vl in (("normal|exact", "NormalExact"), ("normal|bexact", "NormalBexact"), ("block|exact", "BlockExact"),
                      ("normal|replay", "Replay")):
            medians = [median([t[v]["ms"] for t in b["trials"] if t["kind"] == kind]) for b in block.values()]
            check(f"BiMs{vl}{label}All", median(medians), "{:,.1f}" if max(medians) < 100 else "{:,.0f}")
    check("BiBlockOverPlainMed", median([t["block|exact"]["ms"] / max(t["normal|exact"]["ms"], 1e-6)
                                         for b in block.values() for t in b["trials"]]), "{:.2f}")
    step_ratios = [b["step_ms"]["block"] / b["step_ms"]["normal"] for b in block.values()]
    check("BiStepRatioMin", min(step_ratios), "{:.2f}")
    check("BiStepRatioMax", max(step_ratios), "{:.2f}")
    for d, b in block.items():                               # cost of padding for each dataset
        check(f"BiStepRatio{LAB[d]}", b["step_ms"]["block"] / b["step_ms"]["normal"], "{:.2f}")
    check("BiNormalExactCountAll", sum(t["normal|exact"]["bit_identical"] for b in block.values() for t in b["trials"]), "{:,}")
    check("BiScoreDiffMax", max(b["agree"]["score_max_abs"] for b in block.values()), "{:.2e}")
mkl = runs("blockinv_mkl", r"blockinv_[a-z]+_s0\.json")
if mkl:
    if not all(b["env"]["blas"] == "mkl" for b in mkl):
        verdict(False, "  FAIL results/blockinv_mkl holds a run that did not use MKL")
    trials = [t for b in mkl for t in b["trials"]]
    check("MkTrialsAll", len(trials), "{:,}")
    check("MkDatasets", len(mkl), "{:d}")
    for v, vl in (("normal|exact", "NormalExact"), ("normal|bexact", "NormalBexact"), ("block|exact", "BlockExact"),
                  ("normal|replay", "Replay")):
        hits = sum(1 for t in trials if t[v]["bit_identical"])
        check(f"Mk{vl}CountAll", hits, "{:,}")
        check(f"Mk{vl}PctAll", 100 * hits / len(trials), "{:.0f}")

print("== Ul / Rr: user-level and repeated requests (the remaining numbers)")
for data, n in LAB.items():
    rs = runs("lira_users", rf"lira_users_{data}_s\d\.json")
    if rs:
        check(f"UlEventsMed{n}", median([r["events_per_user"]["median"] for r in rs]), "{:.0f}")
        costs = [(r["repair_cost"]["bexact"]["recomputed"], r["repair_cost"]["replay"]["recomputed"]) for r in rs
                 if "bexact" in r["repair_cost"]]
        if costs:
            check(f"UlShareBexact{n}", 100 * mean(a / max(b, 1) for a, b in costs), "{:.0f}")
    repeated = runs("lira_users_rep", rf"lira_users_{data}_s\d_R8\.json")
    if repeated:
        exact = [total(r, "exact") for r in repeated]
        check(f"RrExactOverBatched{n}", mean(a / r["batched_replay"]["recomputed"] for a, r in zip(exact, repeated)), "{:.1f}")
user_bexact = [r["methods"]["bexact"][f]["auc"] for data in LAB for r in runs("lira_users", rf"lira_users_{data}_s\d\.json")
               if "bexact" in r["methods"] for f in ("logit", "cosine")]
if user_bexact:
    check("UlBexactAucMin", min(user_bexact), "{:.3f}")
    check("UlBexactAucMax", max(user_bexact), "{:.3f}")

print("== Pt / Sv: train-order control, GraphMixer serving cost")
for data, n in LAB.items():
    train_order = [js(p)["test_ap"] for p in files("test_ap_trainorder", rf"tgn_{data}_s\d\.json")]
    if train_order:
        check(f"PtTrainOrderGru{n}", mean(train_order), "{:.3f}")
    if serving(data).exists():
        s = js(serving(data))
        check(f"SvMixerRatio{n}", s["mixer_score_batch_sec"] / s["tgn_score_batch_sec"], "{:.1f}")

print("== Sr: tgbl-coin, 1,000 and 10,000 steps back")
if retime:
    rows = retime["groups"]["1000"]["rows"]
    check("SrNThousand", len(rows), "{:d}")
    check("SrFasterThousand", sum(1 for x in rows if x["sec_exact"] < x["sec_replay"]), "{:d}")
    check("SrExactMeanThousand", 1e3 * mean(x["sec_exact"] for x in rows), "{:,.0f}")
    check("SrReplayMeanThousand", 1e3 * mean(x["sec_replay"] for x in rows), "{:,.0f}")
    fast = [x for x in rows if x["sec_exact"] < x["sec_replay"]]
    check("SrFastExactMedThousand", 1e3 * median([x["sec_exact"] for x in fast]), "{:,.0f}")
    share = lambda x: x["recomputed_exact"] / max(x["window_updates"], 1)
    tiny, big = [x for x in rows if share(x) < 0.01], [x for x in rows if share(x) >= 0.01]
    check("SrTinyThousand", len(tiny), "{:d}")
    check("SrBigNThousand", len(big), "{:d}")
    check("SrTinyRecompMaxThousand", max(x["recomputed_exact"] for x in tiny), "{:,}")
    check("SrTinyExactMedThousand", 1e3 * median([x["sec_exact"] for x in tiny]), "{:,.0f}")
    check("SrTinyReplayMedThousand", 1e3 * median([x["sec_replay"] for x in tiny]), "{:,.0f}")
    check("SrBigShareMinThousand", 100 * min(x["recomputed_exact"] / x["window_updates"] for x in big), "{:.0f}")
    check("SrBigShareMaxThousand", 100 * max(x["recomputed_exact"] / x["window_updates"] for x in big), "{:.0f}")
    check("SrBigSlowerThousand", sum(1 for x in big if x["sec_exact"] > x["sec_replay"]), "{:d}")
    rows = retime["groups"]["10000"]["rows"]
    check("SrNTenThousand", len(rows), "{:d}")
    check("SrFasterTenThousand", sum(1 for x in rows if x["sec_exact"] < x["sec_replay"]), "{:d}")

print("== Ds: dataset sizes from the raw files (JODIE csv, TGB parquet; SEC through the loader)")
HOME = Path(os.environ.get("LATEGRAPH_HOME", Path.home() / ".cache" / "lategraph")) / "data"
for data, n in LAB.items():
    path = HOME / "jodie" / data / "raw" / f"{data}.csv"
    if not path.exists():
        continue
    users = items = events = 0
    user_of, item_of, time_of, n_features, features_nonzero = [], [], [], None, False
    with open(path) as fh:
        reader = csv.reader(fh)
        next(reader)
        for row in reader:                           # user, item, timestamp, state label, features
            events += 1
            users, items = max(users, int(row[0]) + 1), max(items, int(row[1]) + 1)
            user_of.append(int(row[0]))
            item_of.append(int(row[1]))
            time_of.append(float(row[2]))
            n_features = len(row) - 4
            features_nonzero = features_nonzero or any(float(x) != 0.0 for x in row[4:])
    check(f"DsEvents{n}", events, "{:,}")
    check(f"DsNodes{n}", users + items, "{:,}")
    check(f"DsUsers{n}", users, "{:,}")
    check(f"DsItems{n}", items, "{:,}")
    check(f"DsFeat{n}", n_features if features_nonzero else 0, "{:d}")
    check(f"DsDays{n}", (max(time_of) - min(time_of)) / 86400, "{:,.0f}")
    import numpy as np
    times = np.array(time_of)
    test_from = np.quantile(times, 0.85)            # PyG splits by time: the test period begins after the 85% quantile
    active = np.unique(np.array(user_of)[times > test_from], return_counts=True)[1]
    check(f"DsUserMedTest{n}", float(np.median(active)), "{:.0f}")
    per_item = np.bincount(np.array(item_of)[times > test_from], minlength=items)   # test events per item
    check(f"DsItemMedTest{n}", float(np.median(per_item)), "{:.0f}")
    check(f"DsItemMinTest{n}", int(per_item.min()), "{:,}")
    ordered = np.sort(times)
    first_test = int((ordered <= test_from).sum())                       # first test event (PyG's split)
    n_steps = -(-(len(ordered) - first_test) // 200)                     # steps of 200 test events
    span = (ordered[min(first_test + n_steps * 200, len(ordered)) - 1] + 1) - ordered[first_test]   # start-to-end span
    check1(f"StepMin{n}", span / n_steps / 60, "{:.0f}")
try:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    coin = HOME / "tgb" / "tgbl-coin" / "db" / "events.parquet"
    if coin.exists():
        table = pq.read_table(coin, columns=["src_id", "dst_id"])
        check("DsEventsCoinM", table.num_rows / 1e6, "{:.1f}")
        check("DsNodesCoin", max(pc.max(table["src_id"]).as_py(), pc.max(table["dst_id"]).as_py()) + 1, "{:,}")
    review_db = HOME / "tgb" / "tgbl-review" / "db"
    if review_db.exists():
        check1("ReviewEventsM", pq.ParquetFile(review_db / "events.parquet").metadata.num_rows / 1e6, "{:.1f}")
        check1("ReviewNodesK", pq.ParquetFile(review_db / "nodes.parquet").metadata.num_rows / 1e3, "{:.0f}")
except ImportError:
    print("  (pyarrow missing: the TGB sizes are not checked)")
sys.path.insert(0, str(REPO))
load_stream = None
try:
    from lategraph.data import load as load_stream
    sec = load_stream("sec")
    check("DsEventsSec", sec.num_events, "{:,}")
    check("DsNodesSec", sec.num_nodes, "{:,}")
except (FileNotFoundError, ImportError) as e:
    print(f"  (SEC Form 4 not checked: {e})")

print("== the rest: protocols, repeated requests, serving, users, the single-edit benchmark")
for data, n in LAB.items():
    rebuilt = [js(p)["test_ap"] for p in files("test_ap", rf"tgn_{data}_s\d\.json") if (R / "test_ap_carried" / p.name).exists()]
    if rebuilt:
        check(f"PtRebuiltMinGru{n}", min(rebuilt), "{:.3f}")
        check(f"PtRebuiltMaxGru{n}", max(rebuilt), "{:.3f}")
    gru = [x["mrr"]["gru"] for x in runs("dygformer", rf"same_queries_{data}_s\d\.json") if x["mrr"].get("gru") is not None]
    if gru:
        check(f"DqGru{n}", mean(gru), "{:.3f}")
    repeated = runs("lira_users_rep", rf"lira_users_{data}_s\d_R8\.json")
    if repeated:
        each = [replay_total(r) for r in repeated]
        check(f"RrExactEach{n}", mean(total(r, "exact") for r in repeated), "{:,.0f}")
        check(f"RrReplayBatched{n}", mean(r["batched_replay"]["recomputed"] for r in repeated), "{:,.0f}")
        check(f"RrBexactShare{n}", 100 * mean(total(r, "bexact") / e for r, e in zip(repeated, each)), "{:.0f}")
        check(f"RrQBexact{n}", mean(r["methods"]["bexact"]["logit"]["auc"] for r in repeated), "{:.2f}")
    users = runs("lira_users", rf"lira_users_{data}_s\d\.json")
    if users:
        check(f"UlSeeds{n}", len(users), "{:d}")
        check(f"UlQRestart{n}", mean(r["methods"]["restart"]["logit"]["auc"] for r in users if "restart" in r["methods"]), "{:.2f}")
        check(f"UlTprStore{n}", 100 * mean(r["methods"]["store"]["logit"]["tpr1"] for r in users), "{:.0f}")
    p = R / "bench" / f"bench_{data}.json"
    if p.exists():
        speed = [t["ms_replay"] / max(t["ms_indexed"], 1e-6) for t in js(p)["single"]["trials_detail"] if t["recomputed"] > 0]
        if speed:
            check(f"BsSpeed{n}", median(speed), "{:.1f}")
for data, n in LAB.items():                                       # wall clock of the eight requests, plain and block
    for prefix, pattern in (("Rr", rf"lira_users_{data}_s\d_R8\.json"), ("Rb", rf"lira_users_{data}_s\d_R8_block64\.json")):
        repeated = runs("lira_users_rep", pattern)
        if repeated and all(r.get("batched_replay") for r in repeated):
            exact = [total(r, "exact", "sec") for r in repeated]
            replay = [replay_total(r, "sec") for r in repeated]
            check(f"{prefix}SecExactEach{n}", mean(exact), "{:.2f}")
            check(f"{prefix}SecReplayEach{n}", mean(replay), "{:.2f}")
            check(f"{prefix}SecBatched{n}", mean(r["batched_replay"]["sec"] for r in repeated), "{:.2f}")
            check(f"{prefix}TimeShareExact{n}", 100 * mean(a / b for a, b in zip(exact, replay)), "{:.0f}")
if retime and "uniform" in retime["groups"]:
    rows = retime["groups"]["uniform"]["rows"]
    check("SrNUniform", len(rows), "{:d}")
    check("SrFasterUniform", sum(1 for x in rows if x["sec_exact"] < x["sec_replay"]), "{:d}")
    check("SrExactMedUniformS", median([x["sec_exact"] for x in rows]), "{:.1f}")
    check("SrReplayMedUniformS", median([x["sec_replay"] for x in rows]), "{:.1f}")
reddit = [js(p)["methods"]["exact"]["logit"]["auc"] for p in files("lira_bexact", r"lira_tgn_reddit_s\d_p\d\.json")]
if reddit:
    check("LkThousandMinReddit", min(reddit), "{:.2f}")
    check("LkThousandMaxReddit", max(reddit), "{:.2f}")
    check("LkThousandRunsReddit", len(reddit), "{:d}")
threads = {js(serving(data))["threads"] for data in LAB if serving(data).exists()}
if len(threads) == 1:
    check("SvThreads", threads.pop(), "{:d}")
drifts = [max(max(q.get("maxdiff_exact_bexact", 0.0) for q in r["requests"]) for r in rs)
          for rs in (runs("lira_users_rep", rf"lira_users_{data}_s\d_R8\.json") for data in LAB) if rs]
if drifts:
    check("RrDriftMax", max(float(f"{x:.1e}") for x in drifts), "{:.1e}")
latency = {data: js(serving(data)) for data in LAB if serving(data).exists()}
if latency:
    ratios = [x["dyg_score_batch_sec"] / x["tgn_score_batch_sec"] for x in latency.values()]
    check("SvDygRatioMin", min(ratios), "{:,.0f}")
    check("SvDygRatioMax", max(ratios), "{:,.0f}")
    if "wikipedia" in latency:
        check("SvDygMsWiki", 1e3 * latency["wikipedia"]["dyg_score_batch_sec"], "{:,.0f}")

print("== numbers of blog/numbers.json the post uses (recomputed from the per-run files)")
f64 = R / "exactness" / "exactness_tgn_wikipedia_s0_f64.json"
if f64.exists():
    trials = js(f64)["trials"]
    check1("ExDoubleTrials", len(trials), "{:,}")
    if max(t["max_abs_diff"] for t in trials) != 0.0:
        verdict(False, "  FAIL the float64 exactness run is not bit-identical in every edit")


def lira_runs(data, variant=""):
    """Interaction-level attacks on a TGN variant of ``data``."""
    return [r for r in runs("lira", r"lira_tgn_.*\.json") if re.fullmatch(rf"tgn_{re.escape(data)}_s\d+{variant}", r["config"]["model"])]


review_lira = lira_runs("tgbl-review")
if review_lira:
    check1("LiraQEpsReview", mean(r["methods"]["eps:0.05"]["logit"]["auc"] for r in review_lira), "{:.2f}")
wiki_lira = lira_runs("wikipedia")                       # TGN on Wikipedia: deletion methods of Section 3.2
if wiki_lira:
    for m, label in (("khop:1", "Khop"), ("eps:0.05", "Eps")):
        check1(f"LiraQ{label}Wiki", mean(r["methods"][m]["logit"]["auc"] for r in wiki_lira), "{:.2f}")
jodie = lira_runs("wikipedia", "_jodie")
if jodie:
    check1("LiraQStoreJodieWiki", mean(r["methods"]["store"]["logit"]["auc"] for r in jodie), "{:.2f}")


def audit_pairs(path, seeds):
    """Two facts about the candidate pairs of the interaction-level attack, from the raw events of a JODIE dataset
    and without the package: the mean number of interactions of a candidate pair, and the share of the deleted pairs
    with an interaction that is the last event of its user or of its item in its step of the deployed stream (only
    such an event is written into a memory). Both are averaged over ``seeds``. The pairs are chosen as in
    scripts/run_lira.py: new in the test period before the request, from a user with at least 3 other events."""
    import numpy as np
    with open(path) as fh:
        rows = list(csv.reader(fh))[1:]                             # user, item, timestamp, state label, features
    users, items = np.array([int(r[0]) for r in rows]), np.array([int(r[1]) for r in rows])
    times = np.array([float(r[2]) for r in rows]).astype(np.int64)  # PyG keeps whole seconds
    first_test = int((times <= np.quantile(times, 0.85)).sum())     # PyG's split: test after the 85% quantile
    n_steps = -(-(len(times) - first_test) // 200)
    starts = times[first_test + 200 * np.arange(n_steps)]           # a step starts at every 200th test event ...
    step_of = np.searchsorted(starts, times, side="right") - 1      # ... and an event's step follows from its time
    request = int(0.5 * n_steps)                                    # the request comes halfway through the test period
    before = [e for e in range(first_test, len(times)) if step_of[e] < request]
    history = set(zip(users[:first_test].tolist(), items[:first_test].tolist()))
    pair_events = {}
    for e in before:
        pair_events.setdefault((int(users[e]), int(items[e])), []).append(e)
    by_user = np.bincount(users[:before[-1] + 1])
    candidates = [p for p, events in pair_events.items() if p not in history and by_user[p[0]] - len(events) >= 3]
    written, sizes = [], []
    for seed in seeds:
        order = np.random.default_rng(seed).permutation(len(candidates))[: 2 * min(1000, len(candidates) // 2)]
        deleted, never = [candidates[i] for i in order[0::2]], [candidates[i] for i in order[1::2]]
        hidden = {e for p in never for e in pair_events[p]}         # never-seen pairs are not in the deployed stream
        last_of_user, last_of_item = {}, {}
        for e in before:                                            # in time order: the final entry is the last event
            if e not in hidden:
                last_of_user[(users[e], step_of[e])] = last_of_item[(items[e], step_of[e])] = e
        last = set(last_of_user.values()) | set(last_of_item.values())
        written.append(mean(any(e in last for e in pair_events[p]) for p in deleted))
        sizes.append(mean(len(pair_events[p]) for p in deleted + never))
    return mean(written), mean(sizes)


for data, n in LAB.items():                              # the candidate pairs of the attack (results/final_facts.json)
    raw = HOME / "jodie" / data / "raw" / f"{data}.csv"
    seeds = sorted({r["config"]["seed"] for r in lira_runs(data)       # the attacks on the standard TGN of each seed
                    if r["config"]["model"] == f"tgn_{data}_s{r['config']['seed']}"})
    if raw.exists() and seeds:
        share_written, pair_size = audit_pairs(raw, seeds)
        check1(f"PairWritten{n}", 100 * share_written, "{:.0f}")
        check1(f"PairEvents{n}", pair_size, "{:.1f}")
try:
    if load_stream is None:
        raise NameError("the loader of lategraph.data could not be imported")
    sec = load_stream("sec")
    check1("SecSplitTrain", 100 * sec.val0 / sec.num_events, "{:.1f}")
    check1("SecSplitVal", 100 * (sec.test0 - sec.val0) / sec.num_events, "{:.1f}")
    check1("SecSplitTest", 100 * (sec.num_events - sec.test0) / sec.num_events, "{:.1f}")
except (NameError, FileNotFoundError) as e:
    print(f"  (SEC split not checked: {e})")


def stream_runs(data, variant="attn"):
    """Late-event runs of a TGN variant of ``data`` with random delays and steps of 200 events (horizon runs
    excluded)."""
    out = []
    for p in files("stream", r"(?!horizon).*\.json"):
        run = js(p)
        config = run["config"]
        tail = re.sub(rf"^tgn_{re.escape(data)}_s\d+", "", config["model"])
        if config["data"] == data and config["delay"] == "rand" and config["bq"] == 200 and (tail.lstrip("_") or "attn") == variant:
            out.append(run)
    return out


for data, n in (("wikipedia", "Wiki"), ("reddit", "Reddit"), ("mooc", "Mooc")):
    rs = stream_runs(data)
    if rs:
        check1(f"ArrivalTopChange{n}", 100 * (1 - mean(r["methods"]["arrival"]["top1_agree"] for r in rs)), "{:.0f}")
        if data == "wikipedia":
            check1("JournalMBWiki", mean(r["methods"]["exact"]["journal_MB"] for r in rs), "{:.0f}")
            contractive = stream_runs(data, "crnn0.9")
            if contractive:
                a = mean(r["methods"]["oracle"]["mrr"] for r in rs)
                b = mean(r["methods"]["oracle"]["mrr"] for r in contractive)
                check1("MrrLossNineCell", 100 * (round(a, 3) - round(b, 3)), "{:.1f}")
dyrep = runs("dyrep", r"dyrep_wikipedia_s\d\.json")
if dyrep:
    check1("DyrepLiraQStoreWiki", mean(r["deletion"]["methods"]["store"]["lira_logit"] for r in dyrep), "{:.2f}")
review_pairs = runs("lira", r"lira_tgn_tgbl-review_s\d_p\d\.json")
if review_pairs:
    check1("RawResetReview", mean(r["methods"]["reset"]["raw_logit_auc"] for r in review_pairs), "{:.2f}")
k100 = runs("lira_bexact", r"lira_tgn_reddit_s\d_p\d_K100\.json")
if k100:
    aucs = [r["methods"]["exact"]["logit"]["auc"] for r in k100]
    check1("ExactKHundredMin", min(aucs), "{:.2f}")
    check1("ExactKHundredMax", max(aucs), "{:.2f}")
    check1("ExactKHundredBelow", sum(1 for x in aucs if x < 0.5), "{:d}")
    check1("BexactRunsKHundred", len(aucs), "{:d}")
sec_runs = [r for r in runs("stream", r".*\.json") if r["config"]["data"].startswith("sec") and r["config"].get("amend", 1)
            and r["config"]["delay"] == "real" and r["config"]["bq"] == 200]
if sec_runs:                                                       # SEC Form 4: policy MRR relative to exact repair

    def relative(m):
        """Mean change of MRR of policy m relative to exact repair, in %."""
        values = [100 * x["methods"][m]["dmrr_vs_exact_rand"][0] / x["methods"]["exact"]["mrr"] for x in sec_runs if m in x["methods"]]
        return mean(values) if values else None

    spread = [abs(relative(m)) for m in ("arrival", "buffer:24", "buffer:96", "eps:0.05", "khop:1") if relative(m) is not None]
    check1("SecSpreadPct", max(spread), "{:.2f}")
    check("SecSpreadPctFine", max(spread), "{:.3f}")
    check1("SecDropRel", relative("drop"), "{:+.2f}")
    check1("SecSeeds", len(sec_runs), "{:d}")                       # spread: largest |mean change| of the policies
attention_file = R / "influence" / "attention_vs_channels.json"
if attention_file.exists():
    wiki = js(attention_file)["wikipedia"]
    check1("AttTopOneListWiki", 100 * wiki["top1_list"], "{:.0f}")
    check1("AttTopOneTotalWiki", 100 * wiki["top1_total"], "{:.0f}")
    check1("AttTopOneChanceWiki", 100 * wiki["top1_chance"], "{:.0f}")
    check1("AttTopOneTotalSeedMinWiki", 100 * min(wiki["top1_total_per_seed"]), "{:.0f}")
    check1("AttTopOneTotalSeedMaxWiki", 100 * max(wiki["top1_total_per_seed"]), "{:.0f}")

print("== Lr: shadow streams of the attacks, by group of runs (smoke tests left out)")
shadow_groups = {"main": set(), "small": set(), "users": set()}
for family in sorted(x for x in os.listdir(R) if x == "lira" or x.startswith("lira_")):
    for p in files(family, r"(?!.*_smoke\.json$).*\.json"):
        run = js(p)
        shadows = run["shadows"] if "shadows" in run else run.get("config", {}).get("shadows")
        group = "small" if "tgbl-review" in p.name else "users" if re.match(r"lira_users_(reddit|lastfm)_", p.name) else "main"
        shadow_groups[group].add(shadows)
shadow_groups["small"] |= {r["config"]["shadows"] for r in runs("dyrep", r"dyrep_.*\.json")}
for name, group in (("LrShadowsMain", "main"), ("LrShadowsSmall", "small"), ("LrShadowsUsersSmall", "users")):
    values = shadow_groups[group]
    check(name, next(iter(values)) if len(values) == 1 else f"mixed {sorted(values, key=str)}", "{}")

print("== Dyg / Cell / Bt: DyGFormer's training budget, the contractive cell's MRR cost, the MKL run's PyTorch")
dygformer_runs = {}
for f in sorted(os.listdir(R / "dygformer")):
    match = re.fullmatch(r"dygformer_(wikipedia|reddit|mooc|lastfm)_s\d\.json", f)
    if match:
        dygformer_runs.setdefault(match.group(1), []).append(js(R / "dygformer" / f))
for data, rs in dygformer_runs.items():
    epochs = sorted({len(r["history"]) for r in rs})
    check(f"DygEpochs{LAB[data]}", epochs[0] if len(epochs) == 1 else f"mixed {epochs}", "{}")
every_dygformer = [r for rs in dygformer_runs.values() for r in rs]
check("DygRuns", len(every_dygformer), "{}")
check("DygBestLastRuns", sum(max(h["val_ap"] for h in r["history"]) == r["history"][-1]["val_ap"] for r in every_dygformer), "{}")
standard, contractive = stream_runs("wikipedia"), stream_runs("wikipedia", "crnn0.9")
if standard and contractive:
    check("CellMrrLossNineWiki", 100 * (mean(r["methods"]["oracle"]["mrr"] for r in standard)
                                        - mean(r["methods"]["oracle"]["mrr"] for r in contractive)), "{:.1f}")
if standard:
    check1("MrrOracleWiki", mean(r["methods"]["oracle"]["mrr"] for r in standard), "{:.3f}")   # all events on time
builds = {r["env"]["torch"] for r in runs("blockinv_mkl", r"blockinv_\w+_s0\.json")}
check("BtMklTorch", builds.pop() if len(builds) == 1 else "mixed", "{}")

print("== Rf: result files of individual runs, and the compute they recorded")
n_files, seconds = 0, 0.0
for sub in sorted(os.listdir(R)):
    if os.path.isdir(R / sub):
        for f in sorted(os.listdir(R / sub)):
            if f.endswith(".json") and not f.endswith("_smoke.json") and not f.startswith("debug_"):
                n_files += 1
                run = js(R / sub / f)
                wall = run.get("wall_sec") if isinstance(run, dict) else None
                seconds += wall if isinstance(wall, (int, float)) and not isinstance(wall, bool) else 0.0
check("RunFilesAll", n_files, "{:,}")
hours = seconds / 3600
check("ComputeHoursAll", int(hours) - int(hours) % 10, "{}")          # "more than" this many hours
if not hours > int(hours) - int(hours) % 10:
    verdict(False, "  FAIL ComputeHoursAll: the recorded compute is not more than the rounded-down value")

# ---- orderings stated in the blog's text with two numbers ("from X on Reddit to Y on LastFM", "no measurable cost")
print("== orderings stated in the text")
num = lambda k: float({**N1, **N}[k].replace(",", "").replace("+", ""))
FIVE = ("Wiki", "Reddit", "Mooc", "Lastfm", "Review")
smallest_and_largest = lambda names, key, lo, hi: (min(names, key=lambda d: num(key.format(d))) == lo
                                                   and max(names, key=lambda d: num(key.format(d))) == hi)
CLAIMS = [("rebuilding costs TGN from ... on Reddit to ... on LastFM (smallest and largest of the four gaps)",
           smallest_and_largest(LAB.values(), "PtGapGru{}", "Reddit", "Lastfm")),
          ("late events change ...% (Reddit) to ...% (MOOC) of the top-1 predictions (all five datasets of the sentence)",
           smallest_and_largest(FIVE, "ArrivalTopChange{}", "Reddit", "Mooc")),
          ("late events: the same number of seeds on Wikipedia, Reddit and MOOC, and on LastFM and tgbl-review",
           len({num(f"Seeds{d}") for d in ("Wiki", "Reddit", "Mooc")}) == 1 and num("SeedsLastfm") == num("SeedsReview")),
          ("late events on arrival change MRR by ...% (Reddit) to ...% (LastFM): the smallest and largest of the five datasets",
           smallest_and_largest(FIVE, "ArrivalRel{}", "Reddit", "Lastfm")),
          ("Figure 13's caption: the same number of seeds for TGN, and for DyGFormer, on Wikipedia, Reddit and MOOC",
           len({num(f"PtSeedsGru{d}") for d in ("Wiki", "Reddit", "Mooc")}) == 1
           and len({num(f"PtDygSeeds{d}") for d in ("Wiki", "Reddit", "Mooc")}) == 1),
          ("300 users: plain repair recomputes ...% (Wikipedia) to ...% (LastFM) of replay's updates",
           smallest_and_largest(LAB.values(), "UlShareExact{}", "Wiki", "Lastfm")),
          ("padded blocks on Reddit: no measurable cost (a ratio of at most 1)", num("BiStepRatioReddit") <= 1.0),
          ("users leak more: every dataset's user-level AUC is above its interaction-level one",
           all(num(f"UlQStore{d}") > num(f"LiraQStore{d}") for d in LAB.values())),
          ("deleted pairs written into a memory: the share is lowest on MOOC (of the four JODIE datasets)",
           min(LAB.values(), key=lambda d: num(f"PairWritten{d}")) == "Mooc")]
for what, holds in CLAIMS:
    verdict(holds, f"  FAIL {what}")
print(f"  {sum(holds for _, holds in CLAIMS)} of {len(CLAIMS)} hold")

# ---- numbers typed by hand in the blog template (prose only: code blocks, placeholders, links, figure paths removed)
print("== hand-typed numbers in the blog template")
template = BLOG / "LateGraph_blog_v2_template.md"
if not template.exists() and BLOG_SET:
    verdict(False, f"  FAIL no blog template in {BLOG}: the hand-typed-number and coverage checks need it")
elif not template.exists():
    print("  skipped: the blog template is not in the repository (set LATEGRAPH_BLOG_DIR to the blog post's folder)")
if template.exists():
    t = template.read_text()
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"\{\{\w+\}\}", " ", t)
    t = re.sub(r"\]\([^)]*\)", "] ", t)                    # link targets and figure paths
    t = re.sub(r"`[^`]*`", " ", t)                         # inline code (API names like TGNMemory, block=64)
    t = re.sub(r"^\[\d+\].*$", " ", t, flags=re.M)         # the list of references
    t = re.sub(r"\[\d+(?:[,–-]\s*\d+)*\]", " ", t)          # citation markers [3], [3, 5]
    t = re.sub(r"^#+ .*$", " ", t, flags=re.M)              # headings (section numbers)
    t = re.sub(r"Sections? \d+(?:\.\d+)?(?:(?:–|, | and )\d+(?:\.\d+)?)*", " ", t)   # references to sections
    ALLOWED = {"224": "CS224W", "2026": "course term", "200": "events per step; queries per batch", "100": "memory size; negatives",
               "101": "candidates per query (1 + 100 negatives)", "64": "rows per block; shadow streams",
               "10": "neighbours; figure numbers", "50": "users in a batch request", "0.5": "chance", "8": "requests",
               "1": "figure/table numbers, one event", "2": "figure numbers; two clocks", "3": "figure numbers", "4": "Form 4",
               "5": "", "6": "", "7": "", "9": "", "11": "", "12": "", "13": "", "14": "", "15": "",
               "16": "", "17": "figure number", "20": "", "32": "float32", "0.02": "delta", "0.05": "eps", "70": "split", "30": "",
               "2–10": "events in a small request", "1,000": "age group of the scale study (steps)",
               "300": "users per group of the user-level attack (design)", "95": "95% interval (design)"}
    typed = re.findall(r"(?<![\w.])(\d+(?:[.,]\d+)*(?:–\d+)?)(?![\w])", t)
    not_allowed = sorted({x for x in typed if x not in ALLOWED})
    for x in not_allowed:
        verdict(False, f"  FAIL hand-typed number {x} in the template")
    print(f"  {len(typed)} typed numbers, {len(not_allowed)} not design constants")
# ---- coverage: every number placeholder in the template must be recomputed here or by verify_final.py
first = subprocess.run([sys.executable, str(REPO / "scripts" / "verify_final.py")], capture_output=True, text=True)
V1_CHECKED = set(re.findall(r"^  ok   (\w+) = ", first.stdout, flags=re.M))
if first.returncode != 0:
    verdict(False, "  FAIL scripts/verify_final.py does not pass")
if template.exists():
    used = sorted(set(re.findall(r"\{\{(\w+)\}\}", template.read_text())) - {"repo_url", "colab_url"})
    unchecked = [x for x in used if x not in CHECKED and x not in V1_CHECKED]
    for x in unchecked:
        verdict(False, f"  FAIL {{{{{x}}}}} is used in the blog but recomputed by no check")
    print(f"== coverage: {len(used) - len(unchecked)} of {len(used)} placeholders of the blog recomputed")
print(f"\n{tally['ok']} numbers recomputed and equal; {tally['bad']} failed")
if "--list-checked" in sys.argv[1:]:
    print("CHECKED " + json.dumps(sorted(CHECKED | V1_CHECKED)))
sys.exit(1 if tally["bad"] else 0)
