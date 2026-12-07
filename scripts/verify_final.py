"""Independent check of the main numbers of the final report and of the blog post (version 1). Each number is recomputed
from the result files of the individual runs, with separate code (not from results/summary.json or
scripts/aggregate.py), and compared with the generated value in report/numbers.json.

  python scripts/verify_final.py          (exit status 1 if any number differs)

When LATEGRAPH_PAPER_DIR names a LaTeX paper, the script also checks that the paper's prose and table captions
contain no number typed by hand: each number has to be a generated macro or one of the permitted notations and
protocol constants (ALLOW).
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
N = json.load(open(REPO / "report" / "numbers.json"))     # the copy in the blog has the same values
tally = {"ok": 0, "bad": 0}
DATASETS = (("wikipedia", "Wiki"), ("reddit", "Reddit"), ("mooc", "Mooc"), ("lastfm", "Lastfm"), ("tgbl-review", "Review"))
METHODS = (("store", "Store"), ("reset", "Reset"), ("restart", "Restart"), ("khop:1", "Khop"), ("eps:0.05", "Eps"),
           ("exact", "Exact"))


def check(name, value, fmt):
    """Compare a recomputed value, formatted with ``fmt``, with the generated value (skipped as long as that is
    missing)."""
    if name not in N or N[name] == "??":
        print(f"  skip {name} (not generated yet)")
        return
    recomputed = fmt.format(value)
    if recomputed == N[name]:
        tally["ok"] += 1
        print(f"  ok   {name} = {recomputed}")
    else:
        tally["bad"] += 1
        print(f"  FAIL {name}: recomputed {recomputed}, report/numbers.json has {N[name]}")


def load(path):
    """Load a result file."""
    return json.load(open(path))


def files(folder, pattern):
    """Result files in results/<folder> that match the glob ``pattern``, loaded and sorted by name."""
    return [load(p) for p in sorted(glob.glob(str(R / folder / pattern)))]


def seed_of(tag):
    """Seed of a model tag such as tgn_wikipedia_s3_jodie."""
    return int(re.search(r"_s(\d+)", tag).group(1))


def lira_runs(d):
    """Interaction-level attacks on the standard TGN of ``d``."""
    return [r for r in files("lira", f"lira_tgn_{d}_s*_p*.json") if re.fullmatch(rf"tgn_{d}_s\d+", r["config"]["model"])]


def variant_tag(config):
    """Attacker variant of a results/lira_know run: know<f>, after<k> and K<n>, separated by '|'."""
    parts = (f"know{config.get('know', 1):g}" if config.get("know", 1) < 1 else "",
             f"after{config['after']}" if config.get("after", 0) else "",
             f"K{config['K']}" if config.get("K", 1000) != 1000 else "")
    return "|".join(p for p in parts if p)


print("== deletion attacks (results/lira, results/deletion)")
for d, n in (("wikipedia", "Wiki"), ("reddit", "Reddit"), ("lastfm", "Lastfm"), ("mooc", "Mooc"), ("tgbl-review", "Review")):
    runs = lira_runs(d)
    if runs:
        check(f"LiraStore{n}", np.mean([r["methods"]["store"]["cosine"]["auc"] for r in runs]), "{:.2f}")
        check(f"RawStore{n}", np.mean([r["methods"]["store"]["raw_logit_auc"] for r in runs]), "{:.2f}")
        check(f"LiraExact{n}", np.mean([r["methods"]["exact"]["cosine"]["auc"] for r in runs]), "{:.2f}")
        if all("restart" in r["methods"] for r in runs):
            check(f"LiraRestart{n}", np.mean([r["methods"]["restart"]["cosine"]["auc"] for r in runs]), "{:.2f}")
        for m, label in METHODS:
            if all(m in r["methods"] for r in runs):      # stronger LiRA statistic of the two (mean AUC over seeds)
                check(f"LiraBest{label}{n}",
                      max(np.mean([r["methods"][m][stat]["auc"] for r in runs]) for stat in ("cosine", "logit")), "{:.2f}")
    deletions = [r for r in files("deletion", f"deletion_tgn_{d}_s*_p*.json")
                 if re.fullmatch(rf"tgn_{d}_s\d+", r["config"]["model"]) and r["config"]["seed"] == seed_of(r["config"]["model"])]
    if deletions:
        check(f"DelExactCost{n}", np.mean([r["methods"]["exact"]["cost_x_normal"] for r in deletions]), "{:.2f}")
        check(f"DelReplayCost{n}", np.mean([r["methods"]["replay"]["cost_x_normal"] for r in deletions]), "{:.2f}")
print("== attackers by access and weaker attackers (results/lira, results/lira_know)")
for d, n in DATASETS:
    runs = lira_runs(d)
    for m, label in (("store", "Store"), ("reset", "Reset"), ("restart", "Restart"), ("exact", "Exact")):
        if runs and all(m in r["methods"] for r in runs):
            check(f"LiraQ{label}{n}", np.mean([r["methods"][m]["logit"]["auc"] for r in runs]), "{:.2f}")
            check(f"LiraW{label}{n}", np.mean([r["methods"][m]["cosine"]["auc"] for r in runs]), "{:.2f}")
    for tag, variant in (("know0.5", "KnowHalf"), ("know0", "KnowNone"), ("after50", "AfterFifty"), ("K25", "KTwentyFive")):
        chosen = [r for r in files("lira_know", f"lira_tgn_{d}_s*_p*.json")
                  if variant_tag(r["config"]) == tag and re.fullmatch(rf"tgn_{d}_s\d+", r["config"]["model"])]
        if chosen:
            check(f"Lira{variant}QStore{n}", np.mean([r["methods"]["store"]["logit"]["auc"] for r in chosen]), "{:.2f}")
print("== exactness (results/exactness)")
exactness = {Path(p).stem: load(p)["summary"] for p in sorted(glob.glob(str(R / "exactness" / "exactness_*.json")))}
three = [exactness.get(f"exactness_tgn_{d}_s0") for d in ("wikipedia", "reddit", "mooc")]
if all(three):
    check("ExTotal", sum(s["trials"] for s in three), "{:,}")
    check("ExMax", max(s["max_abs_diff"] for s in three), "{:.2e}")
five = [exactness.get(f"exactness_tgn_{d}_s0") for d in ("wikipedia", "reddit", "mooc", "lastfm", "tgbl-review")]
if all(five):
    check("ExTotalAll", sum(s["trials"] for s in five), "{:,}")
    check("ExMaxAll", max(s["max_abs_diff"] for s in five), "{:.2e}")
    check("ExMaxJodie", exactness["exactness_tgn_wikipedia_s0_jodie"]["max_abs_diff"], "{:.2e}")
single = [t for t in load(R / "exactness" / "exactness_tgn_wikipedia_s0.json")["trials"] if t["n_edits"] == 1]
check("ExNoEffectWiki", 100 * np.mean([t["changed_nodes"] == 0 for t in single]), "{:.0f}")   # unchanged single edits
if "exactness_tgn_wikipedia_s0_nopad" in exactness:
    check("ExNoPadFail", 100 * (1 - exactness["exactness_tgn_wikipedia_s0_nopad"]["frac_below_1e5"]), "{:.0f}")
print("== contraction (results/contraction)")
for variant, n in (("rho0.85_lam10", "EightFive"), ("rho0.75_lam10", "SevenFive")):
    runs = files("contraction", f"contraction_tgn_wikipedia_s*_{variant}.json")
    if runs:
        check(f"Cert{n}", 100 * np.mean([c["jacobian"]["certified_frac"] for c in runs]), "{:.1f}")
runs = files("contraction", "contraction_tgn_wikipedia_s[0-9].json")
if runs:
    check("ConVanillaJown", np.mean([c["jacobian"]["J_own"]["median"] for c in runs]), "{:.2f}")
print("== late events (results/stream)")
relative = lambda r, m: 100 * r["methods"][m]["dmrr_vs_exact_rand"][0] / r["methods"]["exact"]["mrr"]   # % of exact MRR
for d, n in DATASETS[:4]:
    runs = files("stream", f"tgn_{d}_s[0-9]_rand_bq200_d[0-9].json")
    if runs:
        check(f"ArrivalRel{n}", np.mean([relative(r, "arrival") for r in runs]), "{:+.2f}")
        check(f"BufOneRel{n}", np.mean([relative(r, "buffer:1") for r in runs]), "{:+.1f}")
        check(f"ExactCost{n}", np.mean([r["methods"]["exact"]["cost_x_normal"] for r in runs]), "{:.2f}")
sec = files("stream", "tgn_sec_s[0-9]_real_bq200_d[0-9].json")
if sec:
    check("SecAmend", sec[0]["info"]["amendments"], "{:,}")
    check("SecLate", 100 * np.mean([r["info"]["late_frac"] for r in sec]), "{:.0f}")
    check("SecExactCost", np.mean([r["methods"]["exact"]["cost_x_normal"] for r in sec]), "{:.2f}")
print("== influence, DyRep, training-period deletion")
influence = [r["summary"] for r in files("influence", "influence_tgn_wikipedia_s[0-9].json")]
if influence:
    check("ShareOutsideWiki", 100 * np.mean([s["share_outside_list"] for s in influence]), "{:.0f}")
dyrep = files("dyrep", "dyrep_wikipedia_s*.json")
if dyrep:
    check("DyrepLiraStoreWiki", np.mean([r["deletion"]["methods"]["store"]["lira_cosine"] for r in dyrep]), "{:.2f}")
    check("DyrepConeWiki", 100 * np.mean([r["exactness"]["cone_frac_median"] for r in dyrep]), "{:.1f}")
    check("ExMaxDyrepAll", max(r["exactness"]["max_abs_diff"] for r in files("dyrep", "dyrep_*_s*.json")), "{:.2e}")
records = files("influence", "influence_tgn_wikipedia_s[0-9]_records.json")
if records:
    top = []                                     # per query: top-attention event = top-influence event? (list channel)
    for seed_records in records:
        by_query = {}
        for r in seed_records:
            if r["in_list"] and r["att"] is not None:
                by_query.setdefault(r["q"], []).append(r)
        for rs in by_query.values():
            if len(rs) >= 3:
                top.append(int(np.argmax([r["att"] for r in rs]) == np.argmax(np.abs([r["d_list"] for r in rs]))))
    check("AttTopOneListWiki", 100 * np.mean(top), "{:.0f}")
print("== timing (results/bench)")
for d, n in DATASETS[:3]:
    p = R / "bench" / f"bench_{d}.json"
    if p.exists():
        bench = load(p)
        check(f"BenchSpeed{n}", bench["single"]["speedup_vs_replay"], "{:.0f}")
        check(f"BenchExactMs{n}", float(np.median(bench["single"]["median_ms"]["indexed"])), "{:.1f}")
        if "stream_ms_per_step" in bench:
            check(f"BenchStreamExactMs{n}", bench["stream_ms_per_step"]["exact"], "{:.1f}")
print("== bit-exact repair against the attacks (results/lira_bexact)")
bexact_runs = [r for r in files("lira_bexact", "lira_*.json") if re.fullmatch(r"tgn_[a-z\-]+_s\d+", r["config"]["model"])]
if bexact_runs:
    default_k = [r for r in bexact_runs if r["config"].get("K", 1000) == 1000]
    k100 = [r for r in bexact_runs if r["config"].get("K", 1000) == 100 and r["config"]["data"] == "reddit"]
    check("BexactRuns", len(default_k), "{:d}")
    check("BexactRunsKHundred", len(k100), "{:d}")
    bexact = [r["methods"]["bexact"][stat]["auc"] for r in bexact_runs for stat in ("logit", "cosine")]
    check("BexactAucMin", min(bexact), "{:.2f}")
    check("BexactAucMax", max(bexact), "{:.2f}")
    plain = [r["methods"]["exact"][stat]["auc"] for r in default_k for stat in ("logit", "cosine")]
    check("ExactFloatMin", min(plain), "{:.2f}")
    check("ExactFloatMax", max(plain), "{:.2f}")
    check("ExactKHundredBelow", sum(r["methods"]["exact"]["logit"]["auc"] < 0.5 for r in k100), "{:d}")
    ratios = []
    for d in sorted({r["config"]["data"] for r in default_k}):
        rs = [r for r in default_k if r["config"]["data"] == d]
        ratios.append(np.mean([r["repair_cost"]["bexact"]["recomputed"] for r in rs]) /
                      np.mean([r["repair_cost"]["exact"]["recomputed"] for r in rs]))
    check("BexactCostRatioMin", min(ratios), "{:.1f}")
    check("BexactCostRatioMax", max(ratios), "{:.1f}")
print("== delta-certified repair cost: total recomputed / total of exact repair, per run (results/contraction)")
for variant, n in (("crnn0.9", "NineCell"), ("crnn0.8", "EightCell"), ("crnn0.95", "NineFiveCell")):
    runs = [c for c in files("contraction", f"contraction_tgn_wikipedia_s*_{variant}.json")
            if re.fullmatch(rf"tgn_wikipedia_s\d+_{re.escape(variant)}", c["config"]["model"])
            and "0.02" in c.get("certified_repair", {})]
    if runs:
        check(f"CertRepairCost{n}", np.mean([c["certified_repair"]["0.02"]["cost_vs_exact"] for c in runs]), "{:.2f}")
print("== validation AP logged during training vs with the memory rebuilt from the history (results/test_ap)")
for d, variant, n in (("wikipedia", "", "Wiki"), ("mooc", "", "Mooc"), ("wikipedia", "_jodie", "JodieWiki"),
                      ("wikipedia", "_crnn0.9", "CrnnWiki"), ("wikipedia", "_nomem", "NomemWiki")):
    runs = [x for x in files("test_ap", f"tgn_{d}_s*{variant}.json") if re.fullmatch(rf"tgn_{d}_s\d+{re.escape(variant)}", x["model"])]
    if runs:
        check(f"ValApDeploy{n}", np.mean([x["val_ap_recomputed"] for x in runs]), "{:.3f}")
        check(f"ValApTrainTa{n}", np.mean([x["val_ap"] for x in runs]), "{:.3f}")

# ---------------------------------------------------------------------------------------------------- typed-in numbers
# Each number in a paper's prose and table captions has to come from a generated macro (shown as \N after cleaning)
# or match one of the patterns below: notation, the setup's protocol constants and their definitions. A pattern
# permits only the digits inside its own match (a space matches any whitespace, so line breaks in the source make no
# difference), and a number attached to a letter or a macro is checked like every other number.
ALLOW = [
    # notation
    r'float(?:32|64)', r'Form~?4(?:/A)?', r'\d-(?:hop|head|Lipschitz|ulp)', r'top-1', r'seed-0', r'Apache-2\.0', r'10b5-1',
    r'(?<!\d)(?:19|20)\d\d(?!\d)', r'\d+(?:st|nd|rd|th)\b', r'\\ell_[12]', r'\(\d\)', r'k_0',
    # parameters fixed in the text
    r'\\(?:rho|delta|lambda|sigma|varepsilon|epsilon)\s*(?:=|<|\\le|\\leq)\s*\d[\d.]*',
    r'(?<![A-Za-z])(?:K|c|h|C)\s*(?:=|<)\s*\d[\d.,]*',
    r'the target \$0\.9\$', r'relaxes \$\\rho\$ to \$0\.99\$', r'more than \$0\.02\$', r'learning rate \$10\^\{-4\}\$',
    r'\$1/2\$',
    # protocol constants and the setup's definitions
    r'\d+ test events', r'every \d+th test event', r'\d+ random (?:negatives|deletions)', r'last \d+ neighbours',
    r'\d+ neighbours', r'\d+ dimensions', r'dimension \d+', r'\d+ shadow (?:runs|streams|models)', r'\(\d+ on tgbl-review\)',
    r'\(\d+ for DyRep and tgbl-review, so about \d+ IN and \d+ OUT', r'\d+ shadow streams for tgbl-review, \d+ otherwise',
    r'\d+--\d+ seeds', r'MOOC; \d+ seeds\)', r'\d+ instead of \d+ epochs', r'\(\d+ epochs; SEC \d+; tgbl-review \d+\)',
    r'\d+ or \d+ steps', r'\d+ steps after', r'knows \d+\\%, \d+\\%', r'a \d+-step window', r'\d+-step test window',
    r'up to \d+ steps', r'edits \d+--\d+ steps old', r'a step of \d+ Wikipedia events', r'journal of \d+ steps',
    r'at least \d+ (?:earlier )?events', r'last \d+ events', r'outside the \d+ the attention', r'\(\d+\\% interval',
    r'at \d+\\% FPR', r'\d+ sampled events', r'\d+th percentile', r'\(0\.5: deleted', r'far below 0\.5', r'below 0\.5 in',
    r'the same \d+ requests', r'70/15/15', r'\d+\\% of the test events are delayed', r'median \d+ (?:hours|days)',
    r'the \d+\\% most active', r'\d+ outages of \d+ hours', r'\d+\\% of the users upload', r'every \d+ hours',
    r'\d+\\% of the items', r'features \(\d+\)', r'code \(\d+\)', r'role \(\d+\)', r'plan \(\d+\)', r'batch \d+',
    r'\d+ power iterations', r'last \d+\\% (?:for|of)', r'at \d+\\% of the test period', r'\(up to \d+;', r'\d+-fold',
    r'more than \$10\^\{-5\}\$', r'reaches \$10\^6\$', r'about \d+ days', r'up to about 1\b', r'\$0\.0625\$ apart',
    r'up to \$0\.06\$', r'\\le\s*0\.9\$', r'\d+\\% of the trials edit \d+--\d+ events', r'\d+\\% bootstrap',
    r'\(0\.5 = nothing left\)', r'steps of \d+ events', r'the first \d+ test days with \d+ queries per day',
    r'buffers of \d+ and \d+ days',
    r'k=0,1,', r'at \d+\\% false positives', r'median of \d+ days',
]
ALLOW = [p.replace(" ", r"\s+") for p in ALLOW]


def hand_typed(text, macros):
    """Numbers in a LaTeX text that are neither generated macros nor permitted by ALLOW, as [(number, context)]."""
    t = re.sub(r"(?<!\\)%.*", "", text)                        # strip LaTeX comments
    if "\\begin{document}" in t:
        t = t.split("\\begin{document}", 1)[1]
    t = re.sub(r"\\begin\{(equation|align)\*?\}", "$", t)
    t = re.sub(r"\\end\{(equation|align)\*?\}", "$", t)
    t = re.sub(r"\\(?:citep|citet|cite|ref|Cref|cref|label|input|url|bibliography|bibliographystyle|includegraphics)"
               r"(?:\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", t)
    t = re.sub(r"\\([A-Za-z]+)", lambda m: " \\N " if m.group(1) in macros else m.group(0), t)
    t = t.replace("{,}", ",").replace("{}", "")
    allowed = bytearray(len(t))
    for pattern in ALLOW:
        for m in re.finditer(pattern, t):
            allowed[m.start():m.end()] = b"\x01" * (m.end() - m.start())
    for m in re.finditer(r"\$[^$]*\$", t):                     # in math, the single digits 0-2 are notation
        for digit in re.finditer(r"(?<![\d.])[012](?![\d.,])", m.group()):
            allowed[m.start() + digit.start()] = 1
    return [(m.group(), t[max(0, m.start() - 45):m.end() + 45].replace("\n", " "))
            for m in re.finditer(r"\d+(?:[.,]\d+)*", t) if not all(allowed[m.start():m.end()])]


PAPER = Path(os.environ["LATEGRAPH_PAPER_DIR"]) if os.environ.get("LATEGRAPH_PAPER_DIR") else None   # LaTeX paper path
if PAPER is not None:
    print("== numbers typed by hand in the paper (prose and table captions)")
    macros = set(re.findall(r"\\newcommand\{\\(\w+)\}", (PAPER / "numbers.tex").read_text()))
    texts = [(f, (PAPER / f).read_text()) for f in ("main.tex", "sections_method.tex", "sections_experiments.tex",
                                                    "sections_related.tex", "sections_limitations.tex",
                                                    "sections_appendix.tex", "sections_appendix_alg.tex")]
    texts += [(f"{g.name} (caption)", caption) for g in sorted((PAPER / "generated").glob("*.tex"))
              for caption in re.findall(r"\\caption\{(.*?)\}\s*\\label", g.read_text(), re.S)]
    typed = [(f, number, context) for f, text in texts for number, context in hand_typed(text, macros)]
    for f, number, context in typed:
        tally["bad"] += 1
        print(f"  FAIL {f}: {number} typed by hand | ...{context}...")
    if not typed:
        tally["ok"] += 1
        print(f"  ok   no number typed by hand ({len(texts)} texts)")

print(f"\n{tally['ok']} numbers re-derived and equal, {tally['bad']} different")
sys.exit(1 if tally["bad"] else 0)
