"""Numbers of the final blog post (version 2) that scripts/make_numbers_final.py does not produce.

  python scripts/make_numbers_final2.py   -> report/numbers2.json and report/numbers2.tex
                                             (and $LATEGRAPH_BLOG_DIR/numbers2.json)

Each value is computed from the result files of single runs and never typed by hand. The families of numbers are:
  Pt  the two protocols for evaluating a memory: test AP with the memory carried over from training (as in PyG's
      examples/tgn.py) and rebuilt from the history with the final weights (results/test_ap_carried,
      results/test_ap), plus DyGFormer
  Dq  DyGFormer compared with TGN on the same streaming queries (results/dygformer/same_queries_*)
  Sv  serving cost of scoring a batch of queries (results/serving_v2, else results/serving)
  Bi  block-invariant updates: ordinary repair made bit-exact (results/blockinv; Mk: the same with Intel MKL)
  Lb  likelihood-ratio attack on pairs with block-invariant memories (results/lira_block)
  Ul  deleting users (results/lira_users), Rr repeated requests (results/lira_users_rep)
  Sr, Sb  single deletions at scale on tgbl-coin (results/scale); Ba / Bs the benchmarks of edit age and single edits;
  Ds  dataset sizes; and facts about the runs themselves (Lr shadow streams, Dyg, Rf result files and compute).
scripts/verify_final2.py recomputes each value independently.
"""
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
N, missing = {}, []
DS = {"wikipedia": "Wiki", "reddit": "Reddit", "mooc": "Mooc", "lastfm": "Lastfm"}     # dataset -> macro name suffix
STEP_GROUPS = (("1", "One"), ("10", "Ten"), ("100", "Hundred"), ("1000", "Thousand"), ("10000", "TenThousand"))
METHODS = {"store": "Store", "reset": "Reset", "restart": "Restart", "khop:1": "Khop", "eps:0.05": "Eps",
           "exact": "Exact", "bexact": "Bexact", "cert:0.02": "Cert"}


def put(name, value, fmt="{:.2f}"):
    """Store a number under ``name``, formatted with ``fmt`` (strings are stored unchanged); None or a non-finite
    value becomes '??' and is reported as missing."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        N[name] = "??"
        missing.append(name)
        return
    N[name] = fmt.format(value) if not isinstance(value, str) else value


def load(path):
    """Load a result file."""
    return json.load(open(path))


def runs(folder, pattern):
    """Result files in results/<folder> whose names match the regular expression ``pattern``, loaded in name order."""
    d = R / folder
    return [load(p) for p in sorted(d.glob("*.json")) if re.fullmatch(pattern, p.name)] if d.exists() else []


def lo_hi(name, values, fmt):
    """Store the smallest and the largest of ``values`` as <name>Min and <name>Max."""
    put(f"{name}Min", min(values), fmt)
    put(f"{name}Max", max(values), fmt)


def protocols():
    """Pt: test AP with the memory rebuilt and with the memory carried over, for the seeds that have both protocols;
    plus the test AP of DyGFormer."""
    models = {"gru": ("Gru", ""), "jodie": ("Jodie", "_jodie"), "ssm": ("Ssm", "_ssm0.9c0.8"),
              "nomem": ("Nomem", "_nomem"), "mixer": ("Mixer", "_mixer")}
    for d, n in DS.items():
        for label, suffix in models.values():
            rebuilt, carried = [], []
            for p in sorted(glob.glob(str(R / "test_ap" / f"tgn_{d}_s[0-9]{suffix}.json"))):
                if not re.fullmatch(rf"tgn_{d}_s\d{re.escape(suffix)}", Path(p).stem):
                    continue
                q = R / "test_ap_carried" / Path(p).name
                if q.exists():                              # seeds with both protocols only
                    rebuilt.append(load(p)["test_ap"])
                    carried.append(load(q)["test_ap"])
            if rebuilt:
                put(f"PtRebuilt{label}{n}", float(np.mean(rebuilt)), "{:.3f}")
                put(f"PtCarried{label}{n}", float(np.mean(carried)), "{:.3f}")
                put(f"PtRebuiltMin{label}{n}", min(rebuilt), "{:.3f}")
                put(f"PtRebuiltMax{label}{n}", max(rebuilt), "{:.3f}")
                put(f"PtCarriedMin{label}{n}", min(carried), "{:.3f}")
                put(f"PtCarriedMax{label}{n}", max(carried), "{:.3f}")
                put(f"PtGap{label}{n}", 100 * float(np.mean(carried) - np.mean(rebuilt)), "{:.1f}")
                put(f"PtSeeds{label}{n}", len(rebuilt), "{:d}")
        dyg = [load(p)["test_ap"] for p in sorted(glob.glob(str(R / "dygformer" / f"dygformer_{d}_s[0-9].json")))]
        if dyg:
            put(f"PtDyg{n}", float(np.mean(dyg)), "{:.3f}")
            put(f"PtDygSeeds{n}", len(dyg), "{:d}")
            put(f"PtDygMin{n}", min(dyg), "{:.3f}")
            put(f"PtDygMax{n}", max(dyg), "{:.3f}")
    # models without a memory in Figure 13 (Wikipedia, Reddit, MOOC): the number of seeds behind each test AP
    seeds = [int(N[f"PtSeeds{label}{n}"]) for label in ("Mixer", "Nomem") for n in ("Wiki", "Reddit", "Mooc")
             if f"PtSeeds{label}{n}" in N]
    if seeds:
        lo_hi("MfSeeds", seeds, "{:d}")
    # memory rebuilt in the order of PyG's training mode (results/test_ap_trainorder), and with PyG's two TGN bugs fixed
    for d, n in DS.items():
        train_order = [load(p)["test_ap"] for p in sorted(glob.glob(str(R / "test_ap_trainorder" / f"tgn_{d}_s[0-9].json")))
                       if re.fullmatch(rf"tgn_{d}_s\d", Path(p).stem)]
        if train_order:
            put(f"PtTrainOrderGru{n}", float(np.mean(train_order)), "{:.3f}")
    deltas = []
    for fixed, original in (("test_ap_pygfixed", "test_ap"), ("test_ap_pygfixed_carried", "test_ap_carried")):
        for p in sorted(glob.glob(str(R / fixed / "tgn_*_s[0-9].json"))):
            o = R / original / Path(p).name
            if o.exists():
                deltas.append(abs(load(p)["test_ap"] - load(o)["test_ap"]))
    if deltas:
        put("PfMaxDelta", max(deltas), "{:.3f}")
        put("PfEvals", len(deltas), "{:d}")


def same_queries():
    """Dq: DyGFormer and TGN on identical streaming queries (MRR)."""
    for d, n in DS.items():
        sq = [load(p) for p in sorted(glob.glob(str(R / "dygformer" / f"same_queries_{d}_s[0-9].json")))]
        if sq:
            put(f"DqDyg{n}", float(np.mean([x["dygformer"] for x in sq])), "{:.3f}")
            gru = [x["mrr"].get("gru") for x in sq if x["mrr"].get("gru") is not None]
            put(f"DqGru{n}", float(np.mean(gru)) if gru else None, "{:.3f}")
            put(f"DqSeeds{n}", len(sq), "{:d}")


def serving_file(d):
    """The serving-cost run of ``d``: the re-timed one (results/serving_v2) if present, otherwise the first one."""
    p = R / "serving_v2" / f"latency_{d}.json"
    return p if p.exists() else R / "serving" / f"latency_{d}.json"


def serving():
    """Sv: serving cost of one batch of 200 queries times 101 candidates."""
    ratios = []
    for d, n in DS.items():
        p = serving_file(d)
        if p.exists():
            s = load(p)
            put(f"SvTgnMs{n}", 1e3 * s["tgn_score_batch_sec"], "{:.1f}")
            put(f"SvDygMs{n}", 1e3 * s["dyg_score_batch_sec"], "{:,.0f}")
            put(f"SvMixerMs{n}", 1e3 * s["mixer_score_batch_sec"], "{:.1f}")
            put(f"SvDygRatio{n}", s["dyg_score_batch_sec"] / s["tgn_score_batch_sec"], "{:,.0f}")
            put(f"SvMixerRatio{n}", s["mixer_score_batch_sec"] / s["tgn_score_batch_sec"], "{:.1f}")
            ratios.append(s["dyg_score_batch_sec"] / s["tgn_score_batch_sec"])
    if ratios:
        lo_hi("SvDygRatio", ratios, "{:,.0f}")


BI_KINDS = {"event": "Event", "events": "Events", "user": "User", "users50": "Users"}
BI_VARIANTS = (("normal|exact", "NormalExact"), ("block|exact", "BlockExact"), ("normal|bexact", "NormalBexact"),
               ("normal|replay", "Replay"))


def block_invariance():
    """Bi: per kind of request, how often each repair is bit-identical to never seeing the events, and how long it
    takes."""
    files = {d: load(R / "blockinv" / f"blockinv_{d}_s0.json") for d in DS if (R / "blockinv" / f"blockinv_{d}_s0.json").exists()}
    block_ok, normal_ok, n_trials = [], [], 0
    for d, n in DS.items():
        if d not in files:
            continue
        b = files[d]
        trials = b["trials"]
        n_trials += len(trials)
        for kind, label in BI_KINDS.items():
            sub = [t for t in trials if t["kind"] == kind]
            if not sub:
                continue
            for v, vl in (("normal|exact", "NormalExact"), ("normal|bexact", "NormalBexact"), ("block|exact", "BlockExact")):
                put(f"Bi{vl}Pct{label}{n}", 100 * float(np.mean([t[v]["bit_identical"] for t in sub])), "{:.0f}")
            for v, vl in BI_VARIANTS:
                put(f"BiMs{vl}{label}{n}", float(np.median([t[v]["ms"] for t in sub])), "{:.1f}")
            put(f"BiTrials{label}{n}", len(sub), "{:d}")
        block_ok += [t["block|exact"]["bit_identical"] for t in trials]
        normal_ok += [t["normal|exact"]["bit_identical"] for t in trials]
        put(f"BiNormalExactPct{n}", 100 * float(np.mean([t["normal|exact"]["bit_identical"] for t in trials])), "{:.0f}")
        put(f"BiStepMsNormal{n}", b["step_ms"]["normal"], "{:.2f}")
        put(f"BiStepMsBlock{n}", b["step_ms"]["block"], "{:.2f}")
        put(f"BiStepRatio{n}", b["step_ms"]["block"] / b["step_ms"]["normal"], "{:.2f}")
        put(f"BiScoreDiff{n}", b["agree"]["score_max_abs"], "{:.1e}")
    ratios = [t["block|exact"]["ms"] / max(t["normal|exact"]["ms"], 1e-6) for b in files.values() for t in b["trials"]]
    step_ratios = [b["step_ms"]["block"] / b["step_ms"]["normal"] for b in files.values()]
    ms_of = {}                                             # (kind, variant, dataset) -> times of its trials
    for d, b in files.items():
        for t in b["trials"]:
            for v, _ in BI_VARIANTS:
                ms_of.setdefault((t["kind"], v, d), []).append(t[v]["ms"])
    for kind, label in BI_KINDS.items():
        for v, vl in BI_VARIANTS:                          # Table 3: median across datasets of the median times
            medians = [float(np.median(ms_of[(kind, v, d)])) for d in DS if (kind, v, d) in ms_of]
            if medians:
                put(f"BiMs{vl}{label}All", float(np.median(medians)), "{:,.1f}" if max(medians) < 100 else "{:,.0f}")
    if ratios:
        put("BiBlockOverPlainMed", float(np.median(ratios)), "{:.2f}")
        lo_hi("BiStepRatio", step_ratios, "{:.2f}")
    if block_ok:
        put("BiTrialsAll", n_trials, "{:,}")
        put("BiBlockExactPctAll", 100 * float(np.mean(block_ok)), "{:.0f}")
        put("BiNormalExactPctAll", 100 * float(np.mean(normal_ok)), "{:.0f}")
        put("BiNormalExactCountAll", int(np.sum(normal_ok)), "{:,}")
    score_diffs = [b["agree"]["score_max_abs"] for b in files.values()]
    if score_diffs:                                        # max difference of the two modes' link scores over datasets
        put("BiScoreDiffMax", max(score_diffs), "{:.2e}")
    mkl = [load(p) for p in sorted(glob.glob(str(R / "blockinv_mkl" / "blockinv_*_s0.json")))]   # Intel MKL on x86-64
    if mkl:
        assert all(b["env"]["blas"] == "mkl" for b in mkl), "results/blockinv_mkl must come from an MKL build of PyTorch"
        trials = [t for b in mkl for t in b["trials"]]
        put("MkTrialsAll", len(trials), "{:,}")
        put("MkDatasets", len(mkl), "{:d}")
        for v, vl in (("normal|exact", "NormalExact"), ("normal|bexact", "NormalBexact"), ("block|exact", "BlockExact"),
                      ("normal|replay", "Replay")):
            put(f"Mk{vl}PctAll", 100 * float(np.mean([t[v]["bit_identical"] for t in trials])), "{:.0f}")
            put(f"Mk{vl}CountAll", int(sum(t[v]["bit_identical"] for t in trials)), "{:,}")


def lira_block():
    """Lb: likelihood-ratio attack on pairs with block-invariant memories."""
    block = [load(p) for p in sorted(glob.glob(str(R / "lira_block" / "lira_*_block64.json")))]
    if block:
        lo_hi("LbExactAuc", [r["methods"]["exact"][f]["auc"] for r in block for f in ("logit", "cosine")], "{:.3f}")
        put("LbRuns", len(block), "{:d}")
        store = [r["methods"]["store"]["logit"]["auc"] for r in block
                 if r["config"].get("K", 1000) == 1000 and r["config"]["data"] == "wikipedia"]
        put("LbStoreAucWiki", float(np.mean(store)) if store else None)


def user_family(prefix, folder, suffix, datasets=DS):
    """Ul / Un / Ub: deleting users with a single request in the middle of the test period: the AUCs of the attacks
    per method, the users and their events, and the cost of exact, bit-exact and replay repair."""
    for d, n in datasets.items():
        rs = runs(folder, rf"lira_users_{d}_s\d{suffix}\.json")
        if not rs:
            continue
        put(f"{prefix}Seeds{n}", len(rs), "{:d}")
        for m, label in METHODS.items():
            have = [r for r in rs if m in r["methods"]]
            if not have:
                continue
            put(f"{prefix}Q{label}{n}", float(np.mean([r["methods"][m]["logit"]["auc"] for r in have])))
            put(f"{prefix}W{label}{n}", float(np.mean([r["methods"][m]["cosine"]["auc"] for r in have])))
            put(f"{prefix}Tpr{label}{n}", 100 * float(np.mean([r["methods"][m]["logit"]["tpr1"] for r in have])), "{:.0f}")
            put(f"{prefix}Raw{label}{n}", float(np.mean([r["methods"][m]["raw_logit_auc"] for r in have])))
            if m == "bexact":                              # bit-exact repair: range over the seeds and both attacks
                aucs = [r["methods"][m][f]["auc"] for r in have for f in ("logit", "cosine")]
                put(f"{prefix}BexactMin{n}", min(aucs), "{:.3f}")
                put(f"{prefix}BexactMax{n}", max(aucs), "{:.3f}")
        put(f"{prefix}Users{n}", rs[0]["users_A"], "{:,}")
        put(f"{prefix}EventsMed{n}", float(np.median([r["events_per_user"]["median"] for r in rs])), "{:.0f}")
        put(f"{prefix}Deleted{n}", float(np.mean([r["deleted_events"] for r in rs])), "{:,.0f}")
        for m, label in (("exact", "Exact"), ("bexact", "Bexact"), ("replay", "Replay")):
            costs = [(r["repair_cost"][m], r["repair_cost"]["replay"]) for r in rs
                     if m in r["repair_cost"] and "replay" in r["repair_cost"]]
            if costs:                                      # work as share of replay's updates; wall time (median)
                put(f"{prefix}Share{label}{n}",
                    100 * float(np.mean([x["recomputed"] / max(y["recomputed"], 1) for x, y in costs])), "{:.0f}")
                put(f"{prefix}Ms{label}{n}", 1e3 * float(np.median([x["sec"] for x, _ in costs])), "{:,.0f}")
                if m == "exact":                           # seeds where repair was faster than replay
                    put(f"{prefix}FasterExact{n}", sum(x["sec"] < y["sec"] for x, y in costs), "{:d}")


def users():
    """Ul / Un / Ub, and the ranges of bit-exact repair and block mode over all datasets and seeds."""
    user_family("Ul", "lira_users", "")
    user_family("Un", "lira_users", "_new", {"wikipedia": "Wiki", "mooc": "Mooc"})
    user_family("Ub", "lira_users", "_block64")
    bexact = [r["methods"]["bexact"][f]["auc"] for d in DS for r in runs("lira_users", rf"lira_users_{d}_s\d\.json")
              if "bexact" in r["methods"] for f in ("logit", "cosine")]
    if bexact:                                             # bit-exact repair, all datasets and seeds, both attacks
        lo_hi("UlBexactAuc", bexact, "{:.3f}")
    block_runs = lambda d: (runs("lira_users", rf"lira_users_{d}_s\d_block64\.json")
                            + runs("lira_users_rep", rf"lira_users_{d}_s\d_R8_block64\.json"))
    for d, n in DS.items():                                # block mode: exact repair ties as bit-exact repair does
        rs = block_runs(d)
        if rs:
            aucs = [r["methods"]["exact"][f]["auc"] for r in rs for f in ("logit", "cosine")]
            put(f"UbExactMin{n}", min(aucs), "{:.3f}")
            put(f"UbExactMax{n}", max(aucs), "{:.3f}")
            put(f"UbRuns{n}", len(rs), "{:d}")
    every = [r for d in DS for r in block_runs(d)]
    if every:
        lo_hi("UbExactAuc", [r["methods"]["exact"][f]["auc"] for r in every for f in ("logit", "cosine")], "{:.3f}")
        put("UbRunsAll", len(every), "{:d}")


def repeated():
    """Rr / Rc / Rb: eight deletion requests in a row (plain, contractive cell, block mode): AUCs, plus the work and
    time of each repair compared with replaying at each request and with one batched replay, and the drift of plain
    repair."""
    for d, n in DS.items():
        for suffix, pre in (("_R8", "Rr"), ("_crnn0.9_R8", "Rc"), ("_R8_block64", "Rb")):
            rs = runs("lira_users_rep", rf"lira_users_{d}_s\d{suffix}\.json")
            if not rs:
                continue
            put(f"{pre}Seeds{n}", len(rs), "{:d}")
            for m, label in METHODS.items():
                have = [r for r in rs if m in r["methods"]]
                if have:
                    put(f"{pre}Q{label}{n}", float(np.mean([r["methods"][m]["logit"]["auc"] for r in have])))
                    put(f"{pre}W{label}{n}", float(np.mean([r["methods"][m]["cosine"]["auc"] for r in have])))
            work = lambda r, m: sum(q["methods"][m]["recomputed"] for q in r["requests"] if m in q["methods"])
            replay_work = lambda r: sum(q["replay"]["recomputed"] for q in r["requests"])
            secs = lambda r, m: sum(q["methods"][m]["sec"] for q in r["requests"] if m in q["methods"])
            replay_secs = lambda r: sum(q["replay"]["sec"] for q in r["requests"])
            batched = all(r.get("batched_replay") for r in rs)
            if batched:
                put(f"{pre}ReplayEach{n}", float(np.mean([replay_work(r) for r in rs])), "{:,.0f}")
                put(f"{pre}ReplayBatched{n}", float(np.mean([r["batched_replay"]["recomputed"] for r in rs])), "{:,.0f}")
                put(f"{pre}BatchGain{n}", float(np.mean([replay_work(r) / r["batched_replay"]["recomputed"] for r in rs])),
                    "{:.1f}")
                put(f"{pre}ExactEach{n}", float(np.mean([work(r, "exact") for r in rs])), "{:,.0f}")
                put(f"{pre}ExactShare{n}", 100 * float(np.mean([work(r, "exact") / replay_work(r) for r in rs])), "{:.0f}")
                if all(any("bexact" in q["methods"] for q in r["requests"]) for r in rs):
                    put(f"{pre}BexactShare{n}", 100 * float(np.mean([work(r, "bexact") / replay_work(r) for r in rs])),
                        "{:.0f}")
                put(f"{pre}ExactOverBatched{n}",
                    float(np.mean([work(r, "exact") / r["batched_replay"]["recomputed"] for r in rs])), "{:.1f}")
                # wall clock summed over the eight requests (mean over seeds)
                put(f"{pre}SecExactEach{n}", float(np.mean([secs(r, "exact") for r in rs])))
                put(f"{pre}SecReplayEach{n}", float(np.mean([replay_secs(r) for r in rs])))
                put(f"{pre}SecBatched{n}", float(np.mean([r["batched_replay"]["sec"] for r in rs])))
                put(f"{pre}TimeShareExact{n}", 100 * float(np.mean([secs(r, "exact") / replay_secs(r) for r in rs])),
                    "{:.0f}")
            drift = [max(q.get("maxdiff_exact_bexact", 0.0) for q in r["requests"]) for r in rs]
            put(f"{pre}Drift{n}", max(drift), "{:.1e}")
            put(f"{pre}DriftZero{n}", sum(x == 0 for x in drift), "{:d}")
            if pre == "Rc":                                # delta-certified repair: error compared with its bound
                cert = [q["methods"]["cert:0.02"] for r in rs for q in r["requests"] if "cert:0.02" in q["methods"]]
                err = [x for x in (c.get("maxdiff_exact") for c in cert) if x is not None]
                sup = [x for x in (c.get("cert_sup") for c in cert) if x is not None]
                if err and sup:
                    put(f"RcErrMax{n}", max(err), "{:.3f}")
                    put(f"RcSupMax{n}", max(sup), "{:.3f}")
                    put(f"RcHeld{n}", 100 * float(np.mean([e <= s + 1e-12 for e, s in zip(err, sup)])), "{:.0f}")
    drifts = [float(N[k]) for k in N if re.fullmatch(r"RrDrift(Wiki|Reddit|Mooc|Lastfm)", k) and N[k] != "??"]
    put("RrDriftMax", max(drifts) if drifts else None, "{:.1e}")


def scale():
    """Sr: single deletions on tgbl-coin (22.8M events) by age, timed again; Sb: block-invariant repair on the same
    data."""
    retime = R / "scale" / "retime_tgbl-coin.json"
    if retime.exists():
        rt = load(retime)
        put("CoinJournalGB", rt["journal_GB"], "{:.1f}")              # size of the journal
        put("CoinMemoryGB", rt["memory_GB"])
        for g, label in STEP_GROUPS:
            rows = rt["groups"][g]["rows"]
            for m, ml in (("exact", "Exact"), ("batch_exact", "Bexact"), ("replay", "Replay")):
                put(f"Sr{ml}Med{label}", 1e3 * float(np.median([x[f"sec_{m}"] for x in rows])),
                    "{:,.1f}" if g in ("1", "10") else "{:,.0f}")
            put(f"SrBexactEq{label}", 100 * float(np.mean([x["equal_batch_exact"] for x in rows])), "{:.0f}")
            put(f"SrExactEq{label}", 100 * float(np.mean([x["equal_exact"] for x in rows])), "{:.0f}")
            put(f"SrN{label}", len(rows), "{:d}")
        put("SrWindowSteps", rt["window_steps"], "{:,}")
        for g, label in (("100", "Hundred"), ("1000", "Thousand")):
            rows = rt["groups"][g]["rows"]
            fast = [x for x in rows if x["sec_exact"] < x["sec_replay"]]
            put(f"SrFaster{label}", len(fast), "{:d}")
            put(f"SrFastExactMed{label}", 1e3 * float(np.median([x["sec_exact"] for x in fast])) if fast else None,
                "{:,.0f}")
            put(f"SrExactMean{label}", 1e3 * float(np.mean([x["sec_exact"] for x in rows])), "{:,.0f}")
            put(f"SrReplayMean{label}", 1e3 * float(np.mean([x["sec_replay"] for x in rows])), "{:,.0f}")
        rows = rt["groups"]["1000"]["rows"]            # 1,000 steps back: tiny cones (<1% of later updates) vs the rest
        tiny, big = [x for x in rows if x["share"] < 0.01], [x for x in rows if x["share"] >= 0.01]
        put("SrTinyThousand", len(tiny), "{:d}")
        put("SrBigNThousand", len(big), "{:d}")
        if tiny:
            put("SrTinyRecompMaxThousand", max(x["recomputed_exact"] for x in tiny), "{:,}")
            put("SrTinyExactMedThousand", 1e3 * float(np.median([x["sec_exact"] for x in tiny])), "{:,.0f}")
            put("SrTinyReplayMedThousand", 1e3 * float(np.median([x["sec_replay"] for x in tiny])), "{:,.0f}")
        if big:
            put("SrBigShareMinThousand", 100 * min(x["share"] for x in big), "{:.0f}")
            put("SrBigShareMaxThousand", 100 * max(x["share"] for x in big), "{:.0f}")
            put("SrBigSlowerThousand", sum(x["sec_exact"] > x["sec_replay"] for x in big), "{:d}")
        put("SrFasterTenThousand", sum(x["sec_exact"] < x["sec_replay"] for x in rt["groups"]["10000"]["rows"]), "{:d}")
        if "uniform" in rt["groups"]:                  # deleting uniformly random window events
            rows = rt["groups"]["uniform"]["rows"]
            put("SrNUniform", len(rows), "{:d}")
            put("SrFasterUniform", sum(x["sec_exact"] < x["sec_replay"] for x in rows), "{:d}")
            put("SrExactMedUniformS", float(np.median([x["sec_exact"] for x in rows])), "{:.1f}")
            put("SrReplayMedUniformS", float(np.median([x["sec_replay"] for x in rows])), "{:.1f}")
    block = R / "scale" / "blockinv_tgbl-coin.json"
    if block.exists():
        sb = load(block)
        for g, label in STEP_GROUPS:
            G = sb["groups"].get(g)
            if G and G["rows"]:
                put(f"SbEq{label}", 100 * G["equal"], "{:.0f}")
                put(f"SbN{label}", G["n"], "{:d}")
                put(f"SbExactMed{label}", G["median_ms_exact"], "{:,.1f}" if g in ("1", "10") else "{:,.0f}")
                put(f"SbReplayMed{label}", G["median_ms_replay"], "{:,.1f}" if g in ("1", "10") else "{:,.0f}")
        G = sb["groups"].get("1000")
        if G and G["rows"]:
            put("SbFasterThousand", len([r for r in G["rows"] if r["sec_exact"] < r["sec_replay"]]), "{:d}")
            put("SbExactMeanThousand", 1e3 * float(np.mean([r["sec_exact"] for r in G["rows"]])), "{:,.0f}")
            put("SbReplayMeanThousand", 1e3 * float(np.mean([r["sec_replay"] for r in G["rows"]])), "{:,.0f}")
        rows = [r for G in sb["groups"].values() for r in G["rows"]]
        if rows:
            put("SbEqAll", 100 * float(np.mean([r["equal"] for r in rows])), "{:.0f}")
            put("SbNAll", len(rows), "{:d}")


def benchmarks():
    """Ba: the benchmark of edit age (repair against replay); Ar: late events applied when they arrive, per seed; the
    spread on SEC Form 4; Lk: the last-bit fingerprint of plain repair at the default K; Bs: the single-edit
    benchmark."""
    for d, n in DS.items():
        p = R / "bench_age" / f"bench_age_{d}.json"
        if not p.exists():
            continue
        trials = load(p)["trials"]
        speed = [t["ms_replay"] / max(t["ms_indexed"], 1e-6) for t in trials if t["recomputed"] > 0 and t["age_steps"] <= 100]
        if speed:
            put(f"BaHundredSpeed{n}", float(np.median(speed)), "{:.1f}")
        # Figure 10 (repair_age): edits that recompute at least one update, overall and split into young and old ones
        by_age = [(t["age_steps"], t["ms_replay"] / max(t["ms_indexed"], 1e-6)) for t in trials if t["recomputed"] > 0]
        if by_age:
            put(f"BaAllSpeed{n}", float(np.median([x for _, x in by_age])), "{:.1f}")
            put(f"BaFasterPct{n}", 100 * float(np.mean([x > 1 for _, x in by_age])), "{:.0f}")
            put(f"BaFiftySpeed{n}", float(np.median([x for a, x in by_age if a <= 50])), "{:.1f}")
            put(f"BaOldSpeed{n}", float(np.median([x for a, x in by_age if a > 50])), "{:.1f}")
    for d, n in (("wikipedia", "Wiki"), ("reddit", "Reddit"), ("mooc", "Mooc")):
        rs = [load(p) for p in sorted(glob.glob(str(R / "stream" / f"tgn_{d}_s[0-9]_rand_bq200_d[0-9].json")))]
        if rs:                                         # MRR change relative to exact repair, as % of its MRR
            rel = [100 * r["methods"]["arrival"]["dmrr_vs_exact_rand"][0] / r["methods"]["exact"]["mrr"] for r in rs]
            put(f"ArrivalRelMin{n}", min(rel), "{:+.1f}")
            put(f"ArrivalRelMax{n}", max(rel), "{:+.1f}")
    sec = [r for r in (load(p) for p in sorted(glob.glob(str(R / "stream" / "*.json"))))
           if r["config"]["data"].startswith("sec") and r["config"].get("amend", 1) and r["config"]["delay"] == "real"
           and r["config"]["bq"] == 200]
    if sec:                                            # largest MRR change of the late-event policies, 3 digits

        def sec_rel(m):
            """Mean change of MRR of policy m relative to exact repair, in %."""
            values = [100 * x["methods"][m]["dmrr_vs_exact_rand"][0] / x["methods"]["exact"]["mrr"] for x in sec
                      if m in x["methods"]]
            return float(np.mean(values)) if values else None

        put("SecSpreadPctFine", max(abs(sec_rel(m)) for m in ("arrival", "buffer:24", "buffer:96", "eps:0.05", "khop:1")
                                    if sec_rel(m) is not None), "{:.3f}")
    reddit = [load(p)["methods"]["exact"]["logit"]["auc"]
              for p in sorted(glob.glob(str(R / "lira_bexact" / "lira_tgn_reddit_s[0-9]_p[0-9].json")))]
    if reddit:
        put("LkThousandMinReddit", min(reddit))
        put("LkThousandMaxReddit", max(reddit))
        put("LkThousandRunsReddit", len(reddit), "{:d}")
    threads = {load(serving_file(d))["threads"] for d in DS if serving_file(d).exists()}
    if len(threads) == 1:
        put("SvThreads", threads.pop(), "{:d}")        # CPU threads used by the serving-cost runs
    for d, n in DS.items():                            # edits recomputing at least one update (like Ba)
        p = R / "bench" / f"bench_{d}.json"
        if p.exists():
            trials = [t for t in load(p)["single"]["trials_detail"] if t["recomputed"] > 0]
            if trials:
                put(f"BsSpeed{n}", float(np.median([t["ms_replay"] / max(t["ms_indexed"], 1e-6) for t in trials])), "{:.1f}")


def datasets():
    """Ds: sizes of the datasets and what the data look like, from the loaded streams (and the data record of
    tgbl-coin)."""
    sys.path.insert(0, str(REPO))
    from lategraph.data import load as load_stream
    for d, n in DS.items():
        st = load_stream(d)
        put(f"DsEvents{n}", st.num_events, "{:,}")
        put(f"DsNodes{n}", st.num_nodes, "{:,}")
        put(f"DsTestEvents{n}", st.num_events - st.test0, "{:,}")
        # users and items, event features, time span, and how active users and items are in the test period
        put(f"DsUsers{n}", int(st.src.max()) + 1, "{:,}")
        put(f"DsItems{n}", st.dst_max - st.dst_min + 1, "{:,}")
        put(f"DsFeat{n}", st.msg_dim if float(st.msg.std()) > 0 else 0, "{:d}")
        put(f"DsDays{n}", float(st.t.max() - st.t.min()) / 86400, "{:,.0f}")
        active = np.bincount(st.src[st.test0:].numpy())
        put(f"DsUserMedTest{n}", float(np.median(active[active > 0])), "{:.0f}")
        per_item = np.bincount(st.dst[st.test0:].numpy() - st.dst_min, minlength=st.dst_max - st.dst_min + 1)   # unused too
        put(f"DsItemMedTest{n}", float(np.median(per_item)), "{:.0f}")
        put(f"DsItemMinTest{n}", int(per_item.min()), "{:,}")
    try:
        st = load_stream("sec")
        put("DsEventsSec", st.num_events, "{:,}")
        put("DsNodesSec", st.num_nodes, "{:,}")
    except FileNotFoundError:
        put("DsEventsSec", None)
        put("DsNodesSec", None)
    coin = R / "scale" / "data_tgbl-coin.json"
    if coin.exists():
        record = load(coin)
        events = record.get("rows") or record.get("events")
        put("DsEventsCoinM", events / 1e6 if events else None, "{:.1f}")
        put("DsNodesCoin", record["summary"]["nodes"], "{:,}")         # recounted from the raw file by verify_final2.py


def runs_themselves():
    """Lr: shadow streams of the attacks; Dyg: training budget of DyGFormer; Cell: MRR cost of the contractive cell;
    Bt: the PyTorch build of the MKL runs; Rf: the result files and the compute they recorded."""
    # most runs use 64 shadow streams, fewer where a run would have taken too long on the laptop (tgbl-review and DyRep;
    # the user-level audits on Reddit and LastFM); smoke tests are excluded
    families = ("lira", "lira_bexact", "lira_bexact_pp", "lira_block", "lira_cert", "lira_fading", "lira_know",
                "lira_lazy", "lira_mech", "lira_pp", "lira_users", "lira_users_rep")
    every = [p for f in families for p in sorted(glob.glob(str(R / f / "*.json"))) if not p.endswith("_smoke.json")]
    small = [p for p in every if "tgbl-review" in Path(p).name] + sorted(glob.glob(str(R / "dyrep" / "dyrep_*.json")))
    users_small = [p for p in every if re.match(r"lira_users_(reddit|lastfm)_", Path(p).name)]
    main = [p for p in every if p not in small and p not in users_small]
    for name, paths in (("LrShadowsMain", main), ("LrShadowsSmall", small), ("LrShadowsUsersSmall", users_small)):
        shadows = set()
        for p in paths:
            run = load(p)
            shadows.add(run.get("shadows", run.get("config", {}).get("shadows")))
        put(name, shadows.pop() if len(shadows) == 1 and paths else None, "{:d}")
    dyg = {d: [load(p) for p in sorted(glob.glob(str(R / "dygformer" / f"dygformer_{d}_s[0-9].json")))] for d in DS}
    for d, n in DS.items():
        epochs = {r["config"]["epochs"] for r in dyg[d]}
        if dyg[d]:
            put(f"DygEpochs{n}", epochs.pop() if len(epochs) == 1 else None, "{:d}")   # same budget for all seeds
    all_dyg = [r for d in DS for r in dyg[d]]
    put("DygRuns", len(all_dyg), "{:d}")
    put("DygBestLastRuns", sum(r["best_epoch"] == r["config"]["epochs"] for r in all_dyg), "{:d}")   # best = last epoch

    def oracle_mrr(data, variant):
        """Mean oracle MRR of the late-event runs of one model variant, not rounded."""
        values = []
        for p in sorted(glob.glob(str(R / "stream" / "*.json"))):
            if Path(p).name.startswith("horizon"):
                continue
            run = load(p)
            config = run["config"]
            tail = re.sub(rf"^tgn_{re.escape(data)}_s\d+", "", config["model"]).lstrip("_") or "attn"
            if config["data"] == data and config["delay"] == "rand" and config["bq"] == 200 and tail == variant:
                values.append(run["methods"]["oracle"]["mrr"])
        return float(np.mean(values)) if values else None

    standard, contractive = oracle_mrr("wikipedia", "attn"), oracle_mrr("wikipedia", "crnn0.9")
    put("CellMrrLossNineWiki", 100 * (standard - contractive) if standard is not None and contractive is not None else None,
        "{:.1f}")
    torch_builds = {json.dumps(load(p).get("env", {}).get("torch"))
                    for p in sorted(glob.glob(str(R / "blockinv_mkl" / "blockinv_*_s0.json")))}
    put("BtMklTorch", json.loads(torch_builds.pop()) if len(torch_builds) == 1 else None, "{}")
    # result files of the individual runs (results/<experiment>/*.json, excluding smoke tests and debug runs, which the
    # package also leaves out) and the compute they recorded (wall_sec, where a run stored it)
    files = [p for p in sorted(R.glob("*/*.json")) if not p.name.endswith("_smoke.json") and not p.name.startswith("debug_")]
    put("RunFilesAll", len(files), "{:,}")
    wall = sum(r["wall_sec"] for r in (load(p) for p in files)
               if isinstance(r, dict) and isinstance(r.get("wall_sec"), (int, float)))
    put("ComputeHoursAll", 10 * int(wall / 3600 // 10), "{:d}")        # rounded down to tens of hours ("more than ...")


def write():
    """Write report/numbers2.json (plus the blog's copy) and report/numbers2.tex; a name may also appear in
    report/numbers.json only if the values agree."""
    blog_dir = os.environ.get("LATEGRAPH_BLOG_DIR")               # blog post folder, only if the environment names it
    for out_json in [REPO / "report" / "numbers2.json"] + ([Path(blog_dir) / "numbers2.json"] if blog_dir else []):
        if out_json.parent.exists():
            json.dump(N, open(out_json, "w"), indent=1, sort_keys=True)
    with open(REPO / "report" / "numbers2.tex", "w") as f:
        f.write("% generated by scripts/make_numbers_final2.py -- do not edit\n")
        for k in sorted(N):
            f.write(f"\\newcommand{{\\{k}}}{{{N[k]}}}\n")
    for other in (REPO / "report" / "numbers.json",):
        if other.exists():
            numbers = json.load(open(other))
            clash = [k for k in N if k in numbers and numbers[k] != N[k]]
            assert not clash, f"macro names clash with {other.name}: {clash[:8]}"
    print(f"{len(N)} numbers; {len(missing)} missing" + (f": {missing[:12]}" if missing else ""))


if __name__ == "__main__":
    protocols()
    same_queries()
    serving()
    block_invariance()
    lira_block()
    users()
    repeated()
    scale()
    benchmarks()
    datasets()
    runs_themselves()
    write()
