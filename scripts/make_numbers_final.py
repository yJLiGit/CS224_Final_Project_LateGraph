"""All numbers of the final report and of the blog post (version 1) that come from the results, computed here instead of
typed by hand.

  python scripts/make_numbers_final.py    -> report/numbers.tex and report/numbers.json (also numbers.tex in
                                             $LATEGRAPH_PAPER_DIR and numbers.json in $LATEGRAPH_BLOG_DIR when those are set)

Most numbers come from results/summary.json (scripts/aggregate.py) and a few from the files of single runs. A number
whose results are missing is written as '??' and listed at the end, so that a draft can be built at any time.
"""
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
S = json.load(open(R / "summary.json"))
N, missing = {}, []
DS = dict(Wiki="wikipedia", Reddit="reddit", Mooc="mooc", Lastfm="lastfm", Review="tgbl-review")   # suffix -> dataset
METHODS = (("store", "Store"), ("reset", "Reset"), ("restart", "Restart"), ("khop:1", "Khop"), ("eps:0.05", "Eps"),
           ("exact", "Exact"))                                          # deletion method -> part of the macro name


def get(d, *keys):
    """Look up d[k1][k2]..., returning None as soon as a key is missing."""
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def put(name, value, fmt="{:.2f}"):
    """Store a number under ``name``, formatted with ``fmt`` (strings are stored unchanged); None or a non-finite
    value becomes '??' and is reported as missing."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        N[name] = "??"
        missing.append(name)
        return
    N[name] = fmt.format(value) if not isinstance(value, str) else value


def mean(stat):
    """Mean over the seeds of an aggregated value (None stays None)."""
    return None if stat is None else stat["mean"]


def pct(value):
    """The value times 100 (None stays None)."""
    return None if value is None else 100 * value


def pct_mean(stat):
    """The mean of an aggregated value, times 100 (None stays None)."""
    return None if stat is None else 100 * mean(stat)


def read(path):
    """Load a result file, or {} if it does not exist."""
    return json.load(open(path)) if path.exists() else {}


def lo_hi(name, values, fmt):
    """Store the smallest and the largest of ``values`` as <name>Min and <name>Max."""
    put(f"{name}Min", min(values) if values else None, fmt)
    put(f"{name}Max", max(values) if values else None, fmt)


def lira_best(L, m):
    """The stronger of the two LiRA statistics (link score or memory cosine) for a deletion method, by mean AUC over
    the seeds; an attacker can make this choice using its own shadow runs."""
    stats = [x for x in (get(L, m, "cosine_auc"), get(L, m, "logit_auc")) if x is not None]
    return max(stats, key=lambda x: x["mean"]) if stats else None


FF = read(R / "final_facts.json")                         # from scripts/final_facts.py
SL = read(R / "step_lengths.json")                        # from scripts/step_lengths.py
AV = read(R / "influence" / "attention_vs_channels.json")  # from scripts/analyze_influence.py
SW = read(R / "shadow_weights" / "shadow_weights_wikipedia_s0.json") or None   # from scripts/run_shadow_weights.py
EX, C, St = S.get("exactness", {}), S.get("contraction", {}), S.get("streaming", {})
I, Dy, T = S.get("influence", {}), S.get("dyrep", {}), S.get("train_deletion", {})
main_stream = lambda d: get(St, f"main|{d}|attn|rand|bq200")   # runs of the standard TGN with late events

# ---------------------------------------------------------------------------------------------------- datasets
for n, d in DS.items():
    st = main_stream(d)
    put(f"N{n}TestSteps", st["J"] if st else None, "{:,}")
# ---------------------------------------------------------------------------------------------------- deletion attacks
for n, d in DS.items():
    L = get(S, "lira", f"{d}|attn", "methods")
    put(f"LiraStore{n}", mean(get(L, "store", "cosine_auc")))
    put(f"LiraStoreLogit{n}", mean(get(L, "store", "logit_auc")))
    put(f"RawStore{n}", mean(get(L, "store", "raw_logit_auc")))
    put(f"LiraRestart{n}", mean(get(L, "restart", "cosine_auc")))
    put(f"LiraReset{n}", mean(get(L, "reset", "cosine_auc")))
    put(f"LiraEps{n}", mean(get(L, "eps:0.05", "cosine_auc")))
    put(f"LiraExact{n}", mean(get(L, "exact", "cosine_auc")))
    put(f"RawReset{n}", mean(get(L, "reset", "raw_logit_auc")))
    for m, label in METHODS:
        put(f"LiraBest{label}{n}", mean(lira_best(L, m)))
    put(f"LiraTprStore{n}", pct_mean(get(L, "store", "cosine_tpr1")), "{:.0f}")
    put(f"LiraSeeds{n}", get(S, "lira", f"{d}|attn", "n"), "{:d}")
    Dm = get(S, "deletion", f"main|{d}|attn", "methods")
    put(f"DelExactCost{n}", mean(get(Dm, "exact", "cost_x_normal")))
    put(f"DelReplayCost{n}", mean(get(Dm, "replay", "cost_x_normal")))
    put(f"DelEpsCost{n}", mean(get(Dm, "eps:0.05", "cost_x_normal")))
    put(f"DelKhopCost{n}", mean(get(Dm, "khop:1", "cost_x_normal")))
    put(f"DelProbeStore{n}", mean(get(Dm, "store", "attacks", "probe_0")))
    put(f"DelProbeRestart{n}", mean(get(Dm, "restart", "attacks", "probe_0")))
    put(f"DelProbeExact{n}", mean(get(Dm, "exact", "attacks", "probe_0")))
# ---------------------------------------------------------------------------------------------------- access levels
for n, d in DS.items():
    L = get(S, "lira", f"{d}|attn", "methods")
    Dm = get(S, "deletion", f"main|{d}|attn", "methods")
    for m, label in METHODS:
        put(f"LiraQ{label}{n}", mean(get(L, m, "logit_auc")))            # query access: LiRA using the link score
        put(f"LiraW{label}{n}", mean(get(L, m, "cosine_auc")))           # white-box access: LiRA using the memories
        put(f"LiraQTprFive{label}{n}", pct_mean(get(L, m, "logit_tpr5")), "{:.0f}")
    put(f"DelProbeReset{n}", mean(get(Dm, "reset", "attacks", "probe_0")))
    put(f"LiraPairs{n}", mean(get(S, "lira", f"{d}|attn", "pairs")), "{:,.0f}")
    put(f"DelExactMrrAfter{n}", mean(get(Dm, "exact", "mrr_after")), "{:.3f}")
    put(f"DelNoneMrrAfter{n}", mean(get(Dm, "none", "mrr_after")), "{:.3f}")
    put(f"DelResetMrrAfter{n}", mean(get(Dm, "reset", "mrr_after")), "{:.3f}")
# highest AUC that eps-repair, the 1-hop rebuild or exact repair reaches against any attacker with partial knowledge
partial = [mean(get(S, "lira_know", f"{d}|attn|{tag}", "methods", m, "logit_auc")) for d in DS.values()
           for tag in ("know0.5", "know0.1", "know0") for m in ("eps:0.05", "khop:1", "exact")]   # query, K = 1,000
partial = [x for x in partial if x is not None]
put("PartialApproxMax", max(partial) if partial else None)
# with K = 25 the AUCs are noisy (25 pairs per group); exact repair leaks nothing, so its range shows the noise level
k25 = [mean(get(S, "lira_know", f"{d}|attn|{tag}", "methods", "exact", stat)) for d in DS.values()
       for tag in ("K25", "know0.5|K25", "know0|K25") for stat in ("logit_auc", "cosine_auc")]
lo_hi("ExactKTwentyFive", [x for x in k25 if x is not None], "{:.2f}")
for n, d in DS.items():
    put(f"StepMin{n}", get(SL, d, "minutes_per_step"), "{:.0f}")
put("SecLagMed", get(SL, "sec", "lag_median_days"), "{:.1f}")
put("SecLagNinetyNine", get(SL, "sec", "lag_p99_days"), "{:.0f}")
put("SecLagFour", pct(get(SL, "sec", "lag_over4_frac")), "{:.0f}")
# models trained for 30 epochs instead of 15: is the leak a matter of under-training?
for n, d in DS.items():
    L30 = get(S, "lira", f"{d}|ep30", "methods")
    for m, label in METHODS:
        put(f"LiraQ{label}EpThirty{n}", mean(get(L30, m, "logit_auc")))
        put(f"LiraW{label}EpThirty{n}", mean(get(L30, m, "cosine_auc")))
    put(f"ValApEpThirty{n}", mean(get(S, "training", f"{d}|ep30", "val_ap")), "{:.3f}")
    put(f"ValAp{n}", mean(get(S, "training", f"{d}|attn", "val_ap")), "{:.3f}")
VARIANTS = (("know0.5", "KnowHalf"), ("know0.1", "KnowTenth"), ("know0", "KnowNone"), ("after20", "AfterTwenty"),
            ("after50", "AfterFifty"), ("K100", "KHundred"), ("K25", "KTwentyFive"),
            ("know0.5|K25", "KnowHalfKTwentyFive"), ("know0|K25", "KnowNoneKTwentyFive"))
for tag, variant in VARIANTS:
    for n, d in DS.items():
        Lv = get(S, "lira_know", f"{d}|attn|{tag}", "methods")
        for m, label in METHODS:
            put(f"Lira{variant}Q{label}{n}", mean(get(Lv, m, "logit_auc")))
            put(f"Lira{variant}W{label}{n}", mean(get(Lv, m, "cosine_auc")))
# ---------------------------------------------------------------------------------------------------- weaker attackers
for know, kl in ((0.5, "Half"), (0.1, "Tenth"), (0.0, "None")):
    for n, d in DS.items():
        Lk = get(S.get("lira_know", {}), f"{d}|attn|know{know:g}", "methods")
        for m, label in METHODS:
            put(f"LiraKnow{kl}{label}{n}", mean(lira_best(Lk, m)))
# ---------------------------------------------------------------------------------------------------- exact repair
three = [f"exactness_tgn_{d}_s0" for d in ("wikipedia", "reddit", "mooc")]
five = [f"exactness_tgn_{d}_s0" for d in ("wikipedia", "reddit", "mooc", "lastfm", "tgbl-review")]
put("ExTotal", sum(get(EX, k, "summary", "trials") or 0 for k in three) or None, "{:,}")
largest = [get(EX, k, "summary", "max_abs_diff") for k in three]
put("ExMax", max(largest) if all(x is not None for x in largest) else None, "{:.2e}")   # 3 digits, an upper bound
put("ExTotalAll", sum(get(EX, k, "summary", "trials") or 0 for k in five) or None, "{:,}")
largest = [get(EX, k, "summary", "max_abs_diff") for k in five]
put("ExMaxAll", max(largest) if all(x is not None for x in largest) else None, "{:.2e}")
put("ExMaxJodie", get(EX, "exactness_tgn_wikipedia_s0_jodie", "summary", "max_abs_diff"), "{:.2e}")
put("ExMaxDyrep", get(S, "dyrep", "wikipedia", "max_abs_diff"), "{:.1e}")
dyrep_largest = [v["max_abs_diff"] for v in S.get("dyrep", {}).values() if "max_abs_diff" in v]
put("ExMaxDyrepAll", max(dyrep_largest) if dyrep_largest else None, "{:.2e}")   # vs rollback + replay, all data
for n, d in DS.items():
    e = get(EX, f"exactness_tgn_{d}_s0")
    put(f"ExCone{n}", pct(get(e, "cone_frac_median")), "{:.2f}")
    put(f"ExNoEffect{n}", pct(get(e, "single_no_effect")), "{:.0f}")               # single edits
    put(f"ExConeEff{n}", pct(get(e, "single_cone_median_eff")), "{:.1f}")
    put(f"ExConePNinety{n}", pct(get(e, "single_cone_p90")), "{:.0f}")
nopad = get(EX, "exactness_tgn_wikipedia_s0_nopad", "summary")
put("ExNoPadFail", None if nopad is None else 100 * (1 - nopad["frac_below_1e5"]), "{:.0f}")
f64 = get(EX, "exactness_tgn_wikipedia_s0_f64", "summary")
put("ExDoubleTrials", get(f64, "trials"), "{:,}")
put("ExDoubleMax", get(f64, "max_abs_diff"), "{:.0f}")
# ---------------------------------------------------------------------------------------------------- timings
for n, d in DS.items():
    bench = read(R / "bench" / f"bench_{d}.json")
    put(f"BenchSpeed{n}", get(bench, "single", "speedup_vs_replay"), "{:.0f}")
    put(f"BenchWalkSpeed{n}", get(bench, "single", "walk_speedup_vs_replay"), "{:.1f}")
    put(f"BenchExactMs{n}", get(bench, "single", "median_ms", "indexed"), "{:.1f}")
    put(f"BenchReplayMs{n}", get(bench, "single", "median_ms", "replay"), "{:.1f}")
    put(f"BenchBatchSpeed{n}", get(bench, "batch5", "speedup_vs_replay"), "{:.1f}")
    put(f"BenchSpeedEff{n}", get(bench, "single", "speedup_vs_replay_effective"), "{:.1f}")
    put(f"BenchWalkSpeedEff{n}", get(bench, "single", "walk_speedup_vs_replay_effective"), "{:.1f}")
    for k, label in (("exact", "Exact"), ("exact_walk", "Walk"), ("replay", "Replay"), ("eps:0.05", "Eps"),
                     ("arrival", "Arrival")):
        put(f"BenchStream{label}Ms{n}", get(bench, "stream_ms_per_step", k), "{:.1f}")
AGE_OLD = 200                                    # "old" edit: at least this many steps before the window ends
put("AgeOldSteps", AGE_OLD, "{:d}")
for n, d in DS.items():
    by_age = read(R / "bench_age" / f"bench_age_{d}.json")
    if not by_age:
        for k in ("BenchAgeOldSpeed", "BenchAgeRecentSpeed", "BenchAgeWindow", "HistPassSec"):
            put(f"{k}{n}", None)
        continue
    trials = by_age["trials"]
    age = np.array([t["age_steps"] for t in trials])
    speedup = np.array([t["ms_replay"] / max(t["ms_indexed"], 1e-6) for t in trials])
    median_of = lambda chosen, at_least: float(np.median(speedup[chosen])) if chosen.sum() >= at_least else None
    put(f"BenchAgeOldSpeed{n}", median_of(age >= AGE_OLD, 5), "{:.1f}")
    put(f"BenchAgeRecentSpeed{n}", median_of(age <= 20, 5), "{:.0f}")
    put(f"BenchAgeMidSpeed{n}", median_of((age > 10) & (age <= 50), 5), "{:.0f}")
    effective = np.array([t["recomputed"] > 0 for t in trials])                 # edits that recompute some update
    for label, chosen in (("Recent", effective & (age <= 20)), ("Mid", effective & (age > 10) & (age <= 50)),
                          ("Old", effective & (age >= AGE_OLD)), ("All", effective)):
        put(f"BenchAge{label}SpeedEff{n}", median_of(chosen, 4), "{:.1f}")
    put(f"BenchAgeWindow{n}", by_age["window_steps"], "{:d}")
    put(f"HistPassSec{n}", by_age["history_pass_sec"], "{:.2f}")
# ---------------------------------------------------------------------------------------------------- contraction
put("ConVanillaJown", mean(get(C, "wikipedia|attn", "J_own")))
put("ConVanillaJsum", mean(get(C, "wikipedia|attn", "sum_median")))
put("ConVanillaSumMed", mean(get(C, "wikipedia|attn", "sum_median")))
for variant, n in (("rho0.85_lam10", "EightFive"), ("rho0.75_lam10", "SevenFive"), ("rho0.95_lam10", "NineFive")):
    put(f"Cert{n}", pct_mean(get(C, f"wikipedia|{variant}", "certified")), "{:.1f}")
for variant, n in (("crnn0.9", "NineCell"), ("crnn0.8", "EightCell"), ("crnn0.95", "NineFiveCell")):
    rigorous = get(C, f"wikipedia|{variant}", "rigorous", "0.05")
    put(f"Rho{n}", mean(get(rigorous, "cell_rho")))
    put(f"RigHolds{n}", pct_mean(get(rigorous, "holds")), "{:.0f}")
    put(f"RigRatio{n}", mean(get(rigorous, "ratio")), "{:.1f}")
    certified = get(C, f"wikipedia|{variant}", "certified_repair", "0.02")
    put(f"CertRepairCost{n}", mean(get(certified, "cost")))
    put(f"CertRepairHolds{n}", pct_mean(get(certified, "holds")), "{:.0f}")
oracle_mrr = lambda variant: mean(get(St, f"main|wikipedia|{variant}|rand|bq200", "methods", "oracle", "mrr"))
base_mrr = oracle_mrr("attn")
for variant, n in (("rho0.85_lam10", "EightFive"), ("rho0.75_lam10", "SevenFive"), ("crnn0.9", "NineCell"),
                   ("crnn0.8", "EightCell")):
    other = oracle_mrr(variant)
    put(f"MrrLoss{n}", None if base_mrr is None or other is None else 100 * (round(base_mrr, 3) - round(other, 3)),
        "{:.1f}")
N["CrnnMrrLoss"] = N["MrrLossNineCell"]
# ---------------------------------------------------------------------------------------------------- late arrivals
for n, d in DS.items():
    g = get(main_stream(d), "methods")
    put(f"ExactCost{n}", mean(get(g, "exact", "cost_x_normal")))
    put(f"EpsCost{n}", mean(get(g, "eps:0.05", "cost_x_normal")))
    put(f"ReplayCost{n}", mean(get(g, "replay", "cost_x_normal")), "{:.1f}")
    put(f"ArrivalRel{n}", mean(get(g, "arrival", "dmrr_rel_pct")), "{:+.2f}")
    put(f"ArrivalStd{n}", get(g, "arrival", "dmrr_rel_pct", "std"), "{:.1f}")
    put(f"BufOneRel{n}", mean(get(g, "buffer:1", "dmrr_rel_pct")), "{:+.1f}")
    put(f"EpsRel{n}", mean(get(g, "eps:0.05", "dmrr_rel_pct")), "{:+.2f}")
    put(f"Seeds{n}", get(main_stream(d), "n"), "{:d}")
    put(f"JournalMB{n}", mean(get(g, "exact", "journal_MB")), "{:.0f}")
N["JournalWikiMB"] = N["JournalMBWiki"]
# journal for deleting from the whole history: the measured test-period journal, scaled by the number of events
events_of = {**{d: v["events"] for d, v in FF.get("jodie", {}).items()}, "tgbl-review": get(FF, "tgbl-review", "events")}
for n, d in DS.items():
    st = main_stream(d)
    journal_mb, events = mean(get(st, "methods", "exact", "journal_MB")), events_of.get(d)
    put(f"HistJournalGB{n}", None if journal_mb is None or st is None or events is None else
        journal_mb * (events - st["test_events"]) / st["test_events"] / 1000, "{:.1f}")
# ---------------------------------------------------------------------------------------------------- SEC Form 4
sec = get(St, "main_amend|sec|attn|real|bq200")
put("SecAmend", get(sec, "amendments"), "{:,}")
put("SecLate", pct_mean(get(sec, "late_frac")), "{:.0f}")
put("SecExactCost", mean(get(sec, "methods", "exact", "cost_x_normal")))
put("SecSeeds", get(sec, "n"), "{:d}")
for n, d in DS.items():
    put(f"TrainSingleSec{n}", mean(get(S, "train_deletion", d, "single_sec")))
sec_rel = lambda m: get(sec, "methods", m, "dmrr_rel_pct")
spread = [abs(mean(sec_rel(m))) for m in ("arrival", "buffer:24", "buffer:96", "eps:0.05", "khop:1") if sec_rel(m)]
put("SecSpreadPct", max(spread) if spread else None)
put("SecDropRel", mean(sec_rel("drop")), "{:+.2f}")
put("SecExactMrr", mean(get(sec, "methods", "exact", "mrr")))
put("SecOracleRel", mean(sec_rel("oracle")), "{:+.1f}")
# ---------------------------------------------------------------------------------------------------- event influence
for n, d in DS.items():
    put(f"ShareOutside{n}", pct_mean(get(I, d, "share_outside_list")), "{:.0f}")
    put(f"InflQueries{n}", mean(get(I, d, "queries")), "{:.0f}")
    put(f"SpearmanAtt{n}", mean(get(I, d, "spearman_att_vs_influence_median")), "{:+.2f}")
    put(f"TopOneAtt{n}", pct_mean(get(I, d, "top1_attention_is_top1_influence")), "{:.0f}")
    put(f"MemChannel{n}", pct_mean(get(I, d, "share_memory_channel")), "{:.0f}")
for n, d in DS.items():
    a = AV.get(d)
    put(f"AttTopOneList{n}", pct(get(a, "top1_list")), "{:.0f}")
    put(f"AttTopOneTotal{n}", pct(get(a, "top1_total")), "{:.0f}")
    put(f"AttTopOneTotalLo{n}", None if a is None else 100 * a["top1_total_ci"][0], "{:.0f}")
    put(f"AttTopOneTotalHi{n}", None if a is None else 100 * a["top1_total_ci"][1], "{:.0f}")
    put(f"AttSpearmanList{n}", get(a, "spearman_list_median"), "{:+.2f}")
    per_seed = get(a, "top1_total_per_seed")
    put(f"AttTopOneTotalSeedMin{n}", 100 * min(per_seed) if per_seed else None, "{:.0f}")
    put(f"AttTopOneTotalSeedMax{n}", 100 * max(per_seed) if per_seed else None, "{:.0f}")
# ---------------------------------------------------------------------------------------------------- DyRep memory
for n, d in DS.items():
    put(f"DyrepCone{n}", pct_mean(get(Dy, d, "cone_frac_median")), "{:.1f}")
    put(f"DyrepSeeds{n}", get(Dy, d, "n"), "{:d}")
    put(f"DyrepMrr{n}", mean(get(Dy, d, "mrr")), "{:.3f}")
    put(f"DyrepLiraStore{n}", mean(get(Dy, d, "deletion", "store", "lira_cosine")))
tgn_cone, dyrep_cone = get(EX, "exactness_tgn_wikipedia_s0", "cone_frac_median"), get(Dy, "wikipedia", "cone_frac_median")
put("DyrepConeRatio", None if tgn_cone is None or dyrep_cone is None or tgn_cone == 0 else mean(dyrep_cone) / tgn_cone,
    "{:.0f}")
# ---------------------------------------------------------------------------------------------------- numbers in prose
train_del = lambda d, m, k: mean(get(T, d, "methods", m, k))
for n, d in DS.items():
    for m, label in (("none", "None"), ("store", "Store"), ("memory", "Memory"), ("retrain", "Retrain")):
        put(f"TrainDel{label}{n}", train_del(d, m, "logit") if get(T, d) else None)
if get(T, "wikipedia"):
    have = [(d, label) for d, label in (("wikipedia", "Wikipedia"), ("reddit", "Reddit"), ("mooc", "MOOC")) if get(T, d)]
    per = lambda m, k="logit": " / ".join(f"{train_del(d, m, k):.2f}" for d, _ in have)
    names = " / ".join(label for _, label in have)
    text = (f"Before any deletion the deployed model separates these pairs from never-seen ones only weakly (link-score AUC "
            f"{per('none')} on {names}); log-only deletion leaves {per('store')}, and repairing the memory with unchanged "
            f"weights {per('memory')}, level with retraining ({per('retrain')}); the probe agrees, also for pairs from the last "
            f"20\\% of the training period. These attacks are weak here, so we claim only that no signal remains that they "
            f"detect.")
    if SW is not None:
        lira = lambda m: SW["methods"][m]["lira"]
        text += (f" A shadow-model attack on the weights (Wikipedia, one seed: {SW['shadows']} shadow models, each trained "
                 f"with a random half of the {SW['pairs_A'] + SW['pairs_B']:,} pairs and deployed after their exact deletion; "
                 f"LiRA on the link score) is at chance after memory repair (AUC {lira('memory')['auc']:.2f}, 95\\% interval "
                 f"{lira('memory')['lo']:.2f}--{lira('memory')['hi']:.2f}) as after retraining "
                 f"({lira('retrain')['auc']:.2f}), but it reaches only {lira('none_matched')['auc']:.2f} "
                 f"({lira('none_matched')['lo']:.2f}--{lira('none_matched')['hi']:.2f}) when nothing is deleted, so it "
                 f"has little power.")
    cone = get(T, "wikipedia", "single_cone_frac")
    if cone is not None:
        reddit_sec = T.get("reddit", {}).get("single_sec", {}).get("mean")
        text += (f" The cone of one training-period pair covers {100 * cone['mean']:.0f}\\% of the later history updates on "
                 f"Wikipedia, so recomputing the memory from scratch with fixed weights, one batched pass over the history, "
                 f"is an alternative to repairing it: it takes {N.get('HistPassSecWiki', '??')}\\,s on an idle machine "
                 f"(Reddit: {N.get('HistPassSecReddit', '??')}\\,s), against {T['wikipedia']['single_sec']['mean']:.2f}\\,s and "
                 + (f"{reddit_sec:.2f}" if reddit_sec else "??") + "\\,s for repair, "
                 f"which we timed during busy experiment runs, so we do not rank the two. Both are exact, and far cheaper than "
                 f"retraining ({T['wikipedia']['train_minutes']['retrain']['mean']:.0f} minutes on Wikipedia).")
    N["TrainDelText"] = text
else:
    N["TrainDelText"] = "(results pending)"
    missing.append("TrainDelText")
put("LiraStoreJodieWiki", mean(lira_best(get(S, "lira", "wikipedia|jodie", "methods"), "store")))
put("LiraQStoreJodieWiki", mean(get(S, "lira", "wikipedia|jodie", "methods", "store", "logit_auc")))
put("DyrepLiraQStoreWiki", mean(get(S, "dyrep", "wikipedia", "deletion", "store", "lira_logit")))
put("MrrOracleWiki", mean(get(S, "streaming", "main|wikipedia|attn|rand|bq200", "methods", "oracle", "mrr")), "{:.3f}")
put("MrrOracleNomemWiki", mean(get(S, "streaming", "main|wikipedia|nomem|rand|bq200", "methods", "oracle", "mrr")),
    "{:.3f}")
tgn_q = get(S, "lira", "wikipedia|attn", "methods", "store", "logit_auc")          # link-score LiRA (query access)
jodie_q = get(S, "lira", "wikipedia|jodie", "methods", "store", "logit_auc")
dyrep_q = get(S, "dyrep", "wikipedia", "deletion", "store", "lira_logit")
if tgn_q and jodie_q and dyrep_q:
    N["ArchText"] = (f"Every memory model leaks after a log-only deletion (LiRA AUC on scores {tgn_q['mean']:.2f} for TGN, "
                     f"{jodie_q['mean']:.2f} for JODIE, {dyrep_q['mean']:.2f} for DyRep), while the memory-free control "
                     f"forgets by construction but loses accuracy. DyRep's neighbourhood reads make its cones much larger "
                     f"than TGN's and JODIE's, which read two memories; the contractive cell trades accuracy for a provable "
                     f"error bound.")
else:
    N["ArchText"] = "(results pending)"
    missing.append("ArchText")
# ---------------------------------------------------------------------------------------------------- setup facts
review = FF.get("tgbl-review", {})
put("ReviewEventsM", review["events"] / 1e6 if review else None, "{:.1f}")             # events, in millions
put("ReviewNodesK", review["nodes"] / 1e3 if review else None, "{:.0f}")               # nodes, in thousands
put("ReviewSteps", review.get("steps"), "{:,}")                                        # 200-event grid, day timestamps
put("ReviewNonemptySteps", review.get("nonempty_steps"), "{:,}")
put("ReviewStepEvents", review.get("events_per_nonempty_step_median"), "{:,.0f}")
put("ReviewWindowDays", review.get("window100_days"), "{:d}")
put("ReviewWindowEvents", review.get("window100_events"), "{:,}")
put("ReviewAfterTwentyDays", review.get("after20_days"), "{:d}")
put("ReviewAfterFiftyDays", review.get("after50_days"), "{:d}")
jodie_events = [v["events"] for v in FF.get("jodie", {}).values()]
put("JodieEventsMinK", min(jodie_events) / 1e3 if jodie_events else None, "{:.0f}")
put("JodieEventsMaxM", max(jodie_events) / 1e6 if jodie_events else None, "{:.1f}")
for k, label in (("train_frac", "Train"), ("val_frac", "Val"), ("test_frac", "Test")):
    put(f"SecSplit{label}", pct(FF.get("sec", {}).get(k)), "{:.1f}")
for n, d in DS.items():
    put(f"SharedItem{n}", pct(get(FF, "pairs", d, "never_seen_shares_item")), "{:.0f}")   # never-seen pair shares item
    put(f"PairWritten{n}", pct(get(FF, "pairs", d, "deleted_written")), "{:.0f}")         # deleted pairs in a memory
    put(f"PairEvents{n}", get(FF, "pairs", d, "events_per_pair"), "{:.1f}")               # interactions per pair
    put(f"BenchEff{n}", get(FF, "bench", d, "effective"), "{:d}")
    put(f"BenchEffNoRecompute{n}", get(FF, "bench", d, "effective_no_recompute"), "{:d}")
put("BenchTrials", get(FF, "bench", "wikipedia", "trials"), "{:d}")
# ---------------------------------------------------------------------------------------------------- bit-exact repair
BX = S.get("lira_bexact", {})
default_k = [v for k, v in BX.items() if k.endswith("|attn|K1000")]
k100 = BX.get("reddit|attn|K100")
values_of = lambda runs, m, stats: [x for v in runs for stat in stats for x in (get(v, "methods", m, stat, "values") or [])]
put("BexactRuns", sum(v["n"] for v in default_k) or None, "{:d}")
put("BexactRunsKHundred", get(k100, "n"), "{:d}")
lo_hi("BexactAuc", values_of(BX.values(), "bexact", ("logit_auc", "cosine_auc")), "{:.2f}")
lo_hi("ExactFloat", values_of(default_k, "exact", ("logit_auc", "cosine_auc")), "{:.2f}")
lo_hi("BexactRaw", values_of(default_k, "bexact", ("raw_logit_auc",)), "{:.2f}")        # score alone, default K
k100_exact = get(k100, "methods", "exact", "logit_auc", "values") or []
put("ExactKHundredBelow", sum(x < 0.5 for x in k100_exact) if k100_exact else None, "{:d}")
lo_hi("ExactKHundred", k100_exact, "{:.2f}")
for n, d in DS.items():
    v = BX.get(f"{d}|attn|K1000")
    exact_cost, bexact_cost = mean(get(v, "methods", "exact", "recomputed")), mean(get(v, "methods", "bexact", "recomputed"))
    put(f"BexactCostRatio{n}", None if not exact_cost or bexact_cost is None else bexact_cost / exact_cost, "{:.1f}")
    put(f"BexactSeeds{n}", get(v, "n"), "{:d}")
lo_hi("BexactCostRatio", [float(N[f"BexactCostRatio{n}"]) for n in DS if N.get(f"BexactCostRatio{n}", "??") != "??"],
      "{:.1f}")
# ---------------------------------------------------------------------------------------------------- deployment AP
TA = S.get("test_ap", {})
for n, d in DS.items():
    put(f"TestAp{n}", mean(get(TA, f"{d}|attn", "test_ap")), "{:.3f}")
    put(f"ValApDeploy{n}", mean(get(TA, f"{d}|attn", "val_ap_deploy")), "{:.3f}")
    put(f"ValApTrainTa{n}", mean(get(TA, f"{d}|attn", "val_ap_train")), "{:.3f}")        # seeds as in the two above
for variant, label in (("crnn0.9", "Crnn"), ("nomem", "Nomem"), ("jodie", "Jodie")):
    put(f"TestAp{label}Wiki", mean(get(TA, f"wikipedia|{variant}", "test_ap")), "{:.3f}")
    put(f"ValApDeploy{label}Wiki", mean(get(TA, f"wikipedia|{variant}", "val_ap_deploy")), "{:.3f}")
    put(f"ValApTrainTa{label}Wiki", mean(get(TA, f"wikipedia|{variant}", "val_ap_train")), "{:.3f}")
# ---------------------------------------------------------------------------------------------------- shadow weights
shadow = lambda m, k="auc": None if SW is None or m not in SW["methods"] else SW["methods"][m]["lira"][k]
put("ShadowMemAuc", shadow("memory"))
put("ShadowMemLo", shadow("memory", "lo"))
put("ShadowMemHi", shadow("memory", "hi"))
put("ShadowRetrainAuc", shadow("retrain"))
put("ShadowPosAuc", shadow("none_matched"))
put("ShadowPosLo", shadow("none_matched", "lo"))
put("ShadowPosHi", shadow("none_matched", "hi"))
put("ShadowModels", get(SW, "shadows"), "{:d}")
put("ShadowPairs", get(SW, "pairs_A"), "{:d}")
# ---------------------------------------------------------------------------------------------------- deleting training
main_td = [get(T, d) for d in ("wikipedia", "reddit", "mooc") if get(T, d)]
put("TrainDelPairs", mean(main_td[0]["pairs"]) if main_td else None, "{:,.0f}")
put("TrainDelPairsTotal", 2 * mean(main_td[0]["pairs"]) if main_td else None, "{:,.0f}")
none_auc = [x for x in (mean(get(T, k, "methods", "none", "logit")) for k in T) if x is not None]
put("TrainDelNoneMax", max(none_auc) if none_auc else None)
# ---------------------------------------------------------------------------------------------------- other results
for n, d in DS.items():
    put(f"AttTopOneChance{n}", pct(get(AV.get(d), "top1_chance")), "{:.0f}")
    g = main_stream(d)
    put(f"LateFrac{n}", pct_mean(get(g, "late_frac")), "{:.1f}")
    agree = get(g, "methods", "arrival", "top1_agree")
    put(f"ArrivalTopChange{n}", None if agree is None else 100 * (1 - mean(agree)), "{:.0f}")
    put(f"ArrivalStdTwo{n}", get(g, "methods", "arrival", "dmrr_rel_pct", "std"), "{:.2f}")
    put(f"LiraTestedPct{n}", pct_mean(get(S, "lira", f"{d}|attn", "tested_frac")), "{:.0f}")
    e = get(EX, f"exactness_tgn_{d}_s0")
    put(f"ExBitId{n}", pct(get(e, "summary", "frac_exact_zero")), "{:.0f}")
    put(f"ExCorrAge{n}", get(e, "single_corr_age"), "{:+.2f}")
    put(f"DelSeeds{n}", get(S, "deletion", f"main|{d}|attn", "n"), "{:d}")
corr_age = [get(EX, f"exactness_tgn_{d}_s0", "single_corr_age") for d in ("wikipedia", "reddit", "mooc", "lastfm")]
lo_hi("ExCorrAgeJodie", [x for x in corr_age if x is not None], "{:+.2f}")
review_day = get(St, "main|tgbl-review|attn|rand|bq200", "methods", "buffer:24", "dmrr_rel_pct")
put("BufDayRelReview", mean(review_day), "{:+.1f}")
put("BufDayStdReview", get(review_day, "std"), "{:.1f}")
put("BufDayRelSec", mean(get(sec, "methods", "buffer:24", "dmrr_rel_pct")), "{:+.2f}")
wiki = get(main_stream("wikipedia"), "methods")
for m, label in (("exact", "Exact"), ("arrival", "Arrival"), ("buffer:1", "Buf"), ("oracle", "Oracle")):
    for k, kl in (("in_transit", "Transit"), ("not_in_transit", "NotTransit"), ("hub_items", "Hub"), ("tail_items", "Tail")):
        put(f"Strata{kl}{label}Wiki", mean(get(wiki, m, "strata", k)), "{:.3f}")
put("TransitFracWiki", pct_mean(get(main_stream("wikipedia"), "in_transit_frac")), "{:.0f}")
put("ConVanillaCert", pct_mean(get(C, "wikipedia|attn", "certified")), "{:.1f}")
put("MrrOracleCrnnWiki", oracle_mrr("crnn0.9"), "{:.3f}")
dyrep_seeds = get(Dy, "wikipedia", "cone_frac_median", "values")
put("DyrepConeSeedMin", None if get(Dy, "wikipedia") is None else 100 * min(dyrep_seeds), "{:.1f}")
put("DyrepConeSeedMax", None if get(Dy, "wikipedia") is None else 100 * max(dyrep_seeds), "{:.1f}")
know_none = [mean(get(S, "lira_know", f"{d}|attn|know0", "methods", "reset", "logit_auc")) for d in DS.values()]
lo_hi("LiraKnowNoneQReset", [x for x in know_none if x is not None], "{:.2f}")
tested = [100 * mean(get(S, "lira", f"{d}|attn", "tested_frac")) for d in DS.values()
          if get(S, "lira", f"{d}|attn", "tested_frac")]
put("LiraTestedPctMin", min(tested) if tested else None, "{:.0f}")
put("LiraDefaultK", get(S, "lira", "reddit|attn", "pairs", "mean"), "{:,.0f}")          # default pairs per group (K)
# ablations: journal length and step size
horizon = get(St, "horizon|wikipedia|attn|rand|bq200", "methods")
for m, label in (("exact@20", "Twenty"), ("exact@5", "Five")):
    put(f"Horizon{label}FallbackWiki", mean(get(horizon, m, "fallback")), "{:.0f}")
    put(f"Horizon{label}TopWiki", pct_mean(get(horizon, m, "top1_agree")), "{:.1f}")
step50 = get(St, "main|wikipedia|attn|rand|bq50", "methods")
put("StepFiftyArrivalRelWiki", mean(get(step50, "arrival", "dmrr_rel_pct")), "{:+.2f}")
put("StepFiftyExactCostWiki", mean(get(step50, "exact", "cost_x_normal")))
put("StepFiftyBufOneRelWiki", mean(get(step50, "buffer:1", "dmrr_rel_pct")), "{:+.1f}")

# always the report in the repository; the folders of a paper and of the blog post only when the environment names them
tex_dirs = [REPO / "report"] + [Path(os.environ[v]) for v in ("LATEGRAPH_PAPER_DIR",) if os.environ.get(v)]
json_dirs = [REPO / "report"] + [Path(os.environ[v]) for v in ("LATEGRAPH_BLOG_DIR",) if os.environ.get(v)]
for folder in tex_dirs:
    with open(folder / "numbers.tex", "w") as f:
        f.write("% generated by scripts/make_numbers_final.py -- do not edit\n")
        for k in sorted(N):
            f.write(f"\\newcommand{{\\{k}}}{{{N[k]}}}\n")
for folder in json_dirs:
    json.dump(N, open(folder / "numbers.json", "w"), indent=1, sort_keys=True)
print(f"{len(N)} numbers; {len(missing)} still missing" + (f": {missing[:12]}" if missing else ""))
