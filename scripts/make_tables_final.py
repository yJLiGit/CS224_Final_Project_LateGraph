"""The LaTeX tables of the report (report/generated/*.tex, plus $LATEGRAPH_PAPER_DIR/generated/*.tex when that is set),
built from results/summary.json (scripts/aggregate.py) and from the benchmark files.

  python scripts/make_tables_final.py [--data]     (--data: also the table of dataset sizes, which loads every dataset)

A missing entry is shown as '--', and a table that cannot be built is skipped with a message.
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
S = json.load(open(R / "summary.json"))
OUTS = [REPO / "report" / "generated"] + [Path(os.environ[v]) / "generated" for v in ("LATEGRAPH_PAPER_DIR",)
                                          if os.environ.get(v)]
for _folder in OUTS:
    _folder.mkdir(parents=True, exist_ok=True)
DS = [("wikipedia", "Wikipedia"), ("reddit", "Reddit"), ("mooc", "MOOC"), ("lastfm", "LastFM")]


def get(d, *keys):
    """Look up d[k1][k2]..., returning None as soon as a key is missing."""
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def cell(x, fmt="{:.3f}", scale=1.0, pm=True):
    """Text of a table cell: '--' for a missing value; for an aggregated value its mean (times ``scale``) and, with
    ``pm`` and more than one seed, its standard deviation in small type."""
    if x is None:
        return "--"
    if isinstance(x, dict) and "mean" in x:
        text = fmt.format(scale * x["mean"])
        if pm and x.get("n", 1) > 1:
            text += r"\,{\scriptsize$\pm$" + fmt.replace("{:+", "{:").format(scale * x["std"]) + "}"
        return text
    return fmt.format(scale * x)


def max_error(x):
    """Format a largest difference: 0 when the repaired memory was bit-identical in all trials."""
    return "0" if x == 0 else f"{x:.1e}"


def bench(d):
    """Single-edit benchmark of ``d`` (scripts/bench_repair.py), or {}."""
    p = R / "bench" / f"bench_{d}.json"
    return json.load(open(p)) if p.exists() else {}


def table(name, caption, label, columns, header, rows, placement="t", size="scriptsize", tabcolsep="3pt", fit=False):
    """Write a booktabs table as <name>.tex into each output folder. ``header`` holds the lines between the top rule
    and the middle rule; with ``fit`` the tabular is scaled to the width of the line."""
    begin, end = ("\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}", "\\end{tabular}}") if fit else \
                 ("\\begin{tabular}", "\\end{tabular}")
    text = (f"\\begin{{table}}[{placement}]\n\\centering\\{size}\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n{begin}{{@{{}}{columns}@{{}}}}\n\\toprule\n{header}\n\\midrule\n"
            + "\n".join(rows) + f"\n\\bottomrule\n{end}\n\\end{{table}}\n")
    for folder in OUTS:
        (folder / f"{name}.tex").write_text(text)
    print("wrote", name)


# ------------------------------------------------------------------------------------------------ exactness, speed-ups
def single_edit_cells(e):
    """Single edits of an exactness run: the share that changes nothing, the median cone, the cone at the 90th
    percentile."""
    if e is None or "single_no_effect" not in e:
        return "-- & -- & --"
    p90 = 100 * e["single_cone_p90"]
    return (f"{100 * e['single_no_effect']:.0f}\\% & {100 * e['single_cone_median_eff']:.2f}\\% & "
            + (f"{p90:.2f}\\%" if p90 < 1 else f"{p90:.1f}\\%"))


def tab_exact():
    """Exact repair compared with sequential recomputation, per dataset and memory model, with the speed-up over
    replay."""
    E = S.get("exactness", {})
    rows = []
    for d, label in DS + [("tgbl-review", "tgbl-review")]:
        e, b = E.get(f"exactness_tgn_{d}_s0"), bench(d)
        if e is None:
            rows.append(f"{label} (TGN) & -- & -- & -- & -- & -- & -- & -- \\\\")
            continue
        s = e["summary"]
        speed = (f"{b['single']['speedup_vs_replay_effective']:.1f}$\\times$ "
                 f"({b['single']['walk_speedup_vs_replay_effective']:.1f}$\\times$)"
                 if b and "speedup_vs_replay_effective" in b["single"] else "--")
        rows.append(f"{label} (TGN) & {s['trials']:,} & {max_error(s['max_abs_diff'])} & "
                    f"{100 * s['frac_exact_zero']:.0f}\\% & {single_edit_cells(e)} & {speed} \\\\")
    for key, label in (("exactness_tgn_wikipedia_s0_jodie", "Wikipedia (JODIE)"),
                       ("exactness_tgn_wikipedia_s0_crnn0.9", "Wikipedia (contractive)")):
        e = E.get(key)
        if e:
            s = e["summary"]
            rows.append(f"{label} & {s['trials']:,} & {max_error(s['max_abs_diff'])} & {100 * s['frac_exact_zero']:.0f}\\% & "
                        f"{single_edit_cells(e)} & -- \\\\")
    dyrep = get(S, "dyrep", "wikipedia")
    if dyrep:                                      # 300 random edits for each DyRep seed (scripts/run_dyrep.py)
        rows.append(f"Wikipedia (DyRep) & {300 * dyrep['n']:,} & {dyrep['max_abs_diff']:.1e} & -- & "
                    f"{cell(dyrep['cone_zero_frac'], '{:.0f}', 100, False)}\\%$^\\ast$ & "
                    f"{cell(dyrep['cone_frac_median'], '{:.2f}', 100, False)}\\%$^\\ast$ & -- & -- \\\\")
    e64 = E.get("exactness_tgn_wikipedia_s0_f64")
    if e64:
        rows.append(f"Wikipedia (TGN, float64) & {e64['summary']['trials']:,} & {max_error(e64['summary']['max_abs_diff'])} & "
                    f"{100 * e64['summary']['frac_exact_zero']:.0f}\\% & -- & -- & -- & -- \\\\")
    table("tab_exact", r"""Exact repair on random edits of a 100-step test window (\ReviewWindowDays{} days on tgbl-review), seed-0 models; 10\%
of the trials edit 2--10 events. Max.\ error: largest $|$repaired $-$ reference$|$ over all memory entries, against a
sequential recomputation of the corrected stream (float32 unless noted; $^\ast$DyRep: against rollback + replay). Single
edits (one insertion or deletion): share that changes no memory, and for the others the cone as a share of the updates since
the edit (median, 90th percentile; $^\ast$DyRep: mean of \DyrepSeedsWiki{} per-seed medians over all trials,
\DyrepConeSeedMin--\DyrepConeSeedMax\%). Speed-up (separate benchmark: \BenchTrials{} single insertions and deletions, idle CPU):
median ratio of rollback + replay time to exact repair time with the step index (in brackets: walking every step) over the
edits that change a memory, including those that only revert an endpoint whose sole event of the step was deleted
(\BenchEffNoRecomputeReview{} of \BenchEffReview{} on tgbl-review).""", "tab:exact", "lrrrrrrr",
          r""" & & & & \multicolumn{3}{c}{single edits} & \\
\cmidrule(lr){5-7}
 & trials & max.\ error & bit-identical & no change & cone & cone p90 & speed-up \\""", rows, size="small",
          tabcolsep="3.5pt")


# ------------------------------------------------------------------------------------------------ training deletions
def tab_train_del():
    """Deleting pairs from the training period: the attacks for each deletion method, and the cost of repair,
    recomputation and retraining."""
    T = S.get("train_deletion", {})
    cols = [("wikipedia", "Wikipedia"), ("reddit", "Reddit"), ("mooc", "MOOC"), ("wikipedia|recent", "Wikipedia, recent")]
    methods = [("none", "no deletion"), ("store", "log-only"), ("memory", "memory repair"),
               ("finetune", "memory repair + fine-tune"), ("retrain", "retrain (reference)")]
    rows = []
    for m, label in methods:
        cells = []
        for k, _ in cols:
            M = get(T, k, "methods", m)
            cells += [cell(get(M, "logit"), "{:.2f}"), cell(get(M, "probe"), "{:.2f}")]
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    cost = []
    for k, _ in cols:
        x = get(T, k)
        by_age = R / "bench_age" / f"bench_age_{k.split('|')[0]}.json"
        history = f"{json.load(open(by_age))['history_pass_sec']:.2f} s" if by_age.exists() else "--"
        cost.append(f"\\multicolumn{{2}}{{c}}{{{cell(x['single_sec'], '{:.2f}', 1, False)} s / {history} / "
                    f"{cell(x['train_minutes']['retrain'], '{:.0f}', 1, False)} min}}" if x else "\\multicolumn{2}{c}{--}")
    rows += ["\\midrule", "cost: repair / recompute / retrain & " + " & ".join(cost) + " \\\\"]
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{label} ({get(T, k, 'n') or 0})}}" for k, label in cols)
    table("tab_train_del", r"""Deleting training-period pairs (membership AUC of the link score / the memory probe at the deployment start; mean
$\pm$ std over seeds, number of seeds in brackets). ``Recent'': pairs from the last 20\% of the training period. Last row:
time of one exact memory repair for a single pair (timed during busy experiment runs) / of recomputing the memory over the
whole history with fixed weights (one batched pass, idle machine) / of retraining one model.""", "tab:traindel",
          "l" + "cc" * len(cols), f" & {head} \\\\\n & " + " & ".join(["score", "probe"] * len(cols)) + " \\\\", rows)


# ------------------------------------------------------------------------------------------------ error bounds
def tab_cert():
    """Contraction and the error bound on Wikipedia for the standard TGN, the penalised one and the contractive cell."""
    C, St, Tr = S.get("contraction", {}), S.get("streaming", {}), S.get("training", {})
    rows = []
    for variant, label in (("attn", "standard TGN (GRU)"), ("rho0.95_lam10", "penalty, $\\rho=0.95$"),
                           ("rho0.85_lam10", "penalty, $\\rho=0.85$"), ("rho0.75_lam10", "penalty, $\\rho=0.75$"),
                           ("rho0.85_lam1", "penalty, $\\rho=0.85$, $\\lambda=1$"),
                           ("rho0.85_lam100", "penalty, $\\rho=0.85$, $\\lambda=100$"),
                           ("crnn0.95", "contractive cell, $\\rho\\le0.95$"), ("crnn0.9", "contractive cell, $\\rho\\le0.9$"),
                           ("crnn0.8", "contractive cell, $\\rho\\le0.8$"),
                           ("crnn0.95c0.7", "contractive cell, $\\rho\\le0.95$, $c=0.7$"),
                           ("crnn0.99c0.9", "contractive cell, $\\rho\\le0.99$, $c=0.9$")):
        c = C.get(f"wikipedia|{variant}")
        mrr = get(St, f"main|wikipedia|{variant}|rand|bq200", "methods", "oracle", "mrr")
        val_ap = get(Tr, f"wikipedia|{variant}", "val_ap")
        if variant.startswith("crnn"):             # contractive by construction, so its bound is proven
            certified = "100" if c else cell(get(c, "certified"), "{:.1f}", 100)
            held = cell(get(c, "rigorous", "0.05", "holds"), "{:.0f}", 100, False) + " (proven)"
            ratio = cell(get(c, "rigorous", "0.05", "ratio"), "{:.1f}", 1, False)
            delta_cost = cell(get(c, "certified_repair", "0.02", "cost"), "{:.2f}", 1, False)
        else:
            certified = cell(get(c, "certified"), "{:.1f}", 100)
            held = cell(get(c, "certificate", "0.05", "holds"), "{:.0f}", 100, False)
            ratio = cell(get(c, "certificate", "0.05", "ratio"), "{:.1f}", 1, False)
            delta_cost = "--"
        rows.append(f"{label} & {cell(val_ap, '{:.3f}')} & {cell(mrr, '{:.3f}')} & {certified} & {held} & {ratio} & "
                    f"{delta_cost} \\\\")
    table("tab_cert", r"""Contraction and the error bound on Wikipedia ($\varepsilon=0.05$; 100 random deletions per model and seed). Certified:
updates with $\|J_{\text{own}}\|+\|J_{\text{partner}}\|<1$ (all updates for the contractive cell, which contracts by
construction). Val.\ AP: as logged during training; test MRR: deployment protocol (memory rebuilt from the history with
the final weights). Bound held: share of trials in which the per-node bound held for every node (first order for the
GRU, proven for the cell). $\delta$-cert.: updates recomputed by $\delta$-certified repair ($\delta=0.02$) in total over the same
requests, relative to exact repair's total.""", "tab:cert", "lrrrrrr",
          r" & val.\ AP & test MRR & certified (\%) & bound held (\%) & bound / error & $\delta$-cert.\ cost \\", rows)


# ------------------------------------------------------------------------------------------------ late arrivals
def tab_late():
    """Policies for late events on each dataset: change of MRR relative to exact repair, compute, and top-1
    agreement."""
    St = S.get("streaming", {})
    columns = DS + [("tgbl-review", "tgbl-review$^\\ddagger$"), ("sec", "SEC$^\\S$")]
    groups = [get(St, "main_amend|sec|attn|real|bq200" if d == "sec" else f"main|{d}|attn|rand|bq200") for d, _ in columns]
    daily = {"buffer:1": "buffer:24", "buffer:4": "buffer:96"}        # steps of one day: buffers of 1 and 4 days
    value = lambda i, m, k: get(groups[i], "methods", daily.get(m, m) if columns[i][0] in ("tgbl-review", "sec") else m, k)
    lines = []

    def row(label, cell_of):
        """A row of the table, with ``cell_of(i)`` in each column i."""
        lines.append(label + " & " + " & ".join(cell_of(i) for i in range(len(columns))) + " \\\\")

    def heading(text):
        """A rule followed by a heading line that has no values."""
        lines.append("\\midrule")
        lines.append(text + " & " + " & " * (len(columns) - 1) + " \\\\")

    row("seeds", lambda i: str(groups[i]["n"]) if groups[i] else "--")
    row("test events that arrive late (\\%)", lambda i: cell(get(groups[i], "late_frac"), "{:.1f}", 100, False))
    row("MRR of exact repair", lambda i: cell(value(i, "exact", "mrr"), "{:.3f}"))
    heading("MRR vs.\\ exact repair (\\%)")
    for m, label in (("oracle", "oracle (all on time)"), ("arrival", "arrival order"), ("drop", "drop late events"),
                     ("buffer:1", "buffer 1 h (1 day$^{\\ddagger\\S}$)"), ("buffer:4", "buffer 4 h (4 days)"),
                     ("eps:0.05", "$\\varepsilon$-repair, $\\varepsilon=0.05$")):
        row(f"\\quad {label}", lambda i, m=m: cell(value(i, m, "dmrr_rel_pct"), "{:+.2f}"))
    heading("compute ($\\times$ normal processing)")
    for m, label in (("replay", "full replay"), ("exact", "exact repair (cone)"), ("khop:1", "1-hop rebuild"),
                     ("eps:0.05", "$\\varepsilon$-repair")):
        row(f"\\quad {label}", lambda i, m=m: cell(value(i, m, "cost_x_normal"), "{:.2f}", 1, False))
    heading("top-1 prediction as exact repair (\\%)")
    for m, label in (("arrival", "arrival order"), ("eps:0.05", "$\\varepsilon$-repair"), ("khop:1", "1-hop rebuild")):
        row(f"\\quad {label}", lambda i, m=m: cell(value(i, m, "top1_agree"), "{:.1f}", 100, False))
    table("tab_late", r"""Late events (random delays), steps of 200 events, mean $\pm$ std over seeds. MRR changes are relative to exact repair
and paired within each seed; compute is in multiples of normal in-order processing. $^\ddagger$Daily steps (the timestamps
are days), delays with a median of 2 days, the first 200 test days with 300 queries per day; buffers of 1 and 4 days.
$^\S$Real arrival times and amendments, daily steps; buffers of 1 and 4 days.""", "tab:late", "l" + "c" * len(columns),
          " & " + " & ".join(label for _, label in columns) + " \\\\", lines)


# ------------------------------------------------------------------------------------------------ memory models
def tab_arch():
    """The memory models on Wikipedia: accuracy, cone, and the leak that remains after log-only deletion."""
    St, Tr, E, L, Dy = (S.get(k, {}) for k in ("streaming", "training", "exactness", "lira", "dyrep"))
    TA = S.get("test_ap", {})
    rows = []
    for variant, label, run in (("attn", "TGN (GRU memory, attention)", "exactness_tgn_wikipedia_s0"),
                                ("id", "memory-only TGN", None),
                                ("jodie", "JODIE (RNN memory, time projection)", "exactness_tgn_wikipedia_s0_jodie"),
                                ("crnn0.9", "TGN with the contractive cell ($\\rho\\le0.9$)", "exactness_tgn_wikipedia_s0_crnn0.9"),
                                ("nomem", "memory-free control (attention only)", None)):
        mrr = get(St, f"main|wikipedia|{variant}|rand|bq200", "methods", "oracle", "mrr")
        cone = cell(get(E, run, "cone_frac_median"), "{:.2f}", 100, False) + "\\%" if run and get(E, run) else "--"
        leak = "exact by design" if variant == "nomem" else \
            cell(get(L, f"wikipedia|{variant}", "methods", "store", "logit_auc"), "{:.2f}")   # link-score LiRA
        rows.append(f"{label} & {cell(get(Tr, f'wikipedia|{variant}', 'val_ap'), '{:.3f}')} & "
                    f"{cell(get(TA, f'wikipedia|{variant}', 'test_ap'), '{:.3f}')} & {cell(mrr, '{:.3f}')} & {cone} & {leak} \\\\")
    dyrep = Dy.get("wikipedia")
    rows.insert(3, f"DyRep (RNN memory, reads neighbourhoods) & {cell(get(dyrep, 'val_ap'), '{:.3f}')} & -- & "
                   f"{cell(get(dyrep, 'mrr'), '{:.3f}')}$^\\dagger$ & {cell(get(dyrep, 'cone_frac_median'), '{:.2f}', 100, False)}\\% & "
                   f"{cell(get(dyrep, 'deletion', 'store', 'lira_logit'), '{:.2f}')} \\\\")
    table("tab_arch", r"""Memory models on Wikipedia (mean $\pm$ std over seeds). Val.\ AP: as logged during training (model selection);
test AP and test MRR: deployment protocol, the memory rebuilt from the history with the final weights (test AP: one random
negative per positive; MRR: oracle policy of the streaming evaluation; $^\dagger$DyRep: in-order test MRR with 100 random
negatives). Cone: median share of the updates since an edit that exact repair recomputes. Leak: LiRA AUC on the link score
(query access) after a log-only deletion (0.5 = nothing left).""", "tab:arch", "lrrrrr",
          r" & val.\ AP & test AP & test MRR & cone & leak (log-only deletion) \\", rows, placement="!htb")


# ------------------------------------------------------------------------------------------------ appendix
def tab_delays():
    """All delay models and step sizes: the change of MRR and the compute of each policy."""
    St = S.get("streaming", {})
    rows = []
    for d, label in DS:
        for delay, delay_label in (("rand", "random"), ("active", "active users"), ("burst", "outages"),
                                   ("offline", "offline users"), ("itemshard", "slow item shard")):
            for bq in (200, 50):
                G = St.get(f"main|{d}|attn|{delay}|bq{bq}")
                if not G:
                    continue
                M = G["methods"]
                cells = [cell(get(M, m, "dmrr_rel_pct"), "{:+.2f}", 1, False)
                         for m in ("arrival", "drop", "buffer:1", "buffer:4", "eps:0.05")]
                cells += [cell(get(M, m, "cost_x_normal"), "{:.2f}", 1, False) for m in ("replay", "exact", "eps:0.05", "khop:1")]
                rows.append(f"{label} & {delay_label} & {bq} & {G['n']} & {cell(G['late_frac'], '{:.1f}', 100, False)} & "
                            + " & ".join(cells) + " \\\\")
    table("tab_delays", r"""Every delay setting: MRR change relative to exact repair (\%) and compute (multiples of normal processing), mean
over seeds.""", "tab:delays", "lllrrrrrrrrrrr",
          r" & delay model & step & seeds & late \% & arrival & drop & buffer 1h & buffer 4h & $\varepsilon$=0.05 & replay & exact & $\varepsilon$=0.05 & 1-hop \\",
          rows, placement="!htb", tabcolsep="2.4pt", fit=True)


def tab_jac():
    """Spectral norms of the Jacobians of the memory update, per dataset and model."""
    C = S.get("contraction", {})
    rows = []
    for key, label in (("wikipedia|attn", "Wikipedia"), ("reddit|attn", "Reddit"), ("mooc|attn", "MOOC"),
                       ("lastfm|attn", "LastFM"), ("sec|attn", "SEC Form 4"), ("wikipedia|id", "Wikipedia, memory-only"),
                       ("wikipedia|jodie", "Wikipedia, JODIE")):
        c = C.get(key)
        if c:
            rows.append(f"{label} & {c['n']} & {cell(c['J_own'], '{:.2f}')} & {cell(c['J_partner'], '{:.2f}')} & "
                        f"{cell(c['sum_median'], '{:.2f}')} & {cell(c['certified'], '{:.1f}', 100)} \\\\")
    table("tab_jac", r"""Spectral norms of the memory update's Jacobians on every test update (median over updates; mean $\pm$ std over
models). Certified: updates with $\|J_{\text{own}}\|+\|J_{\text{partner}}\|<1$.""", "tab:jac", "lrrrrr",
          r" & models & $\|J_{\text{own}}\|$ & $\|J_{\text{partner}}\|$ & sum & certified (\%) \\", rows,
          placement="!htb", tabcolsep="4pt")


def tab_horizon():
    """Shorter journals: memory, late events applied when they arrive, compute, and top-1 agreement."""
    St = S.get("streaming", {})
    rows = []
    for d, label in (("wikipedia", "Wikipedia"), ("mooc", "MOOC")):
        G = St.get(f"horizon|{d}|attn|rand|bq200")
        if not G:
            continue
        M = G["methods"]
        for m, journal in (("exact", "full"), ("exact@50", "50 steps"), ("exact@20", "20 steps"), ("exact@10", "10 steps"),
                           ("exact@5", "5 steps")):
            if m in M:
                rows.append(f"{label} & {journal} & {cell(get(M, m, 'journal_MB'), '{:.1f}', 1, False)} & "
                            f"{cell(get(M, m, 'fallback'), '{:.0f}', 1, False)} & {cell(get(M, m, 'cost_x_normal'), '{:.2f}', 1, False)} & "
                            f"{cell(get(M, m, 'top1_agree'), '{:.1f}', 100, False)} \\\\")
    table("tab_horizon", r"""Journal length (random delays, mean over seeds). Late events older than the journal are applied on arrival.""",
          "tab:horizon", "llrrrr",
          r" & journal & memory (MB) & applied on arrival & compute ($\times$) & top-1 same as exact (\%) \\", rows,
          placement="!htb", tabcolsep="4pt")


def tab_data():
    """Sizes of the datasets (this loads each dataset)."""
    sys.path.insert(0, str(REPO))
    from lategraph.data import load
    rows = []
    for d, label in DS + [("tgbl-review", "tgbl-review"), ("sec", "SEC Form 4")]:
        try:
            s = load(d).summary()
        except Exception:
            rows.append(f"{label} & -- & -- & -- & -- & -- \\\\")
            continue
        rows.append(f"{label} & {s['events']:,} & {s['nodes']:,} & {s['test']:,} & {s['msg_dim']} & {s['span_days']:,.0f} \\\\")
    table("tab_data", r"""Datasets (chronological splits).""", "tab:data", "lrrrrr",
          r" & events & nodes & test events & edge features & days \\", rows, placement="!htb", tabcolsep="4pt")


# ------------------------------------------------------------------------------------------------ all attacks
def tab_del_full():
    """Each deletion method against each attack, per dataset (plus bit-exact repair where it was run)."""
    methods = [("store", "log-only"), ("reset", "reset"), ("restart", "learned restart"), ("khop:1", "1-hop rebuild"),
               ("eps:0.05", "$\\varepsilon$-repair"), ("exact", "exact repair")]
    rows = []
    for d, label in DS + [("tgbl-review", "tgbl-review")]:
        Lm, Dm = get(S, "lira", f"{d}|attn", "methods"), get(S, "deletion", f"main|{d}|attn", "methods")
        if not Lm:
            continue
        n_lira, n_del = get(S, "lira", f"{d}|attn", "n"), get(S, "deletion", f"main|{d}|attn", "n")
        for i, (k, method) in enumerate(methods):
            if k not in Lm and not get(Dm, k):
                continue
            cells = [cell(get(Lm, k, "raw_logit_auc"), "{:.2f}"), cell(get(Dm, k, "attacks", "probe_0"), "{:.2f}"),
                     cell(get(Lm, k, "logit_auc"), "{:.2f}"), cell(get(Lm, k, "cosine_auc"), "{:.2f}"),
                     cell(get(Lm, k, "cosine_tpr1"), "{:.1f}", 100, False), cell(get(Dm, k, "cost_x_normal"), "{:.2f}", 1, False)]
            rows.append((f"{label} ({n_lira}/{n_del or '--'})" if i == 0 else "") + f" & {method} & " + " & ".join(cells) + " \\\\")
        bexact = get(S, "lira_bexact", f"{d}|attn|K1000", "methods", "bexact")      # same bits as replay, float32 too
        if bexact:
            cells = [cell(get(bexact, "raw_logit_auc"), "{:.2f}"), "--", cell(get(bexact, "logit_auc"), "{:.2f}"),
                     cell(get(bexact, "cosine_auc"), "{:.2f}"), cell(get(bexact, "cosine_tpr1"), "{:.1f}", 100, False), "--"]
            rows.append(" & bit-exact repair$^\\dagger$ & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    table("tab_del_full", r"""Every deletion attack (membership AUC, mean $\pm$ std over seeds; number of seeds in brackets: LiRA runs / runs of the
probe and the cost). Score: the model's own link score; probe: logistic regression on features of the two memories and the
link score; LiRA: likelihood-ratio attack on the link score or on the cosine of the two memories, with counterfactual shadow
streams; TPR: true-positive rate of the memory LiRA at 1\% false positives; cost: updates computed by the deletion method, as
a multiple of normal processing up to the request. Exact repair runs in float32, where it agrees with replay to within
\ExMax{} (Table~\ref{tab:exact}); $^\dagger$bit-exact repair recomputes every visited step in one batched call and is
bit-identical to replay (same seeds as LiRA).""", "tab:delfull", "llcccccr",
          r" & method & score & probe & LiRA (score) & LiRA (memory) & TPR@1\% & cost \\", rows[:-1],
          placement="!htb", tabcolsep="4pt")


# ------------------------------------------------------------------------------------------------ attacker variants
VARIANTS = [("", "full knowledge, at the request"), ("know0.5", "knows 50\\% of the other events"), ("know0.1", "knows 10\\%"),
            ("know0", "knows none of them"), ("after20", "20 steps after the request"), ("after50", "50 steps after"),
            ("K100", "$K=100$ candidate pairs"), ("K25", "$K=25$"), ("know0.5|K25", "$K=25$, knows 50\\%"),
            ("know0|K25", "$K=25$, knows none")]


def lira_variant(d, tag):
    """Methods of the attack for one attacker variant ('' means the default attacker)."""
    return get(S, "lira", f"{d}|attn", "methods") if not tag else get(S, "lira_know", f"{d}|attn|{tag}", "methods")


def tab_lira_robust():
    """Leak after log-only deletion and after a reset, for each attacker variant and dataset."""
    datasets = DS + [("tgbl-review", "tgbl-review")]
    rows = []
    for tag, label in VARIANTS:
        cells = []
        for d, _ in datasets:
            cells += [cell(get(lira_variant(d, tag), m, "logit_auc"), "{:.2f}", 1, False) for m in ("store", "reset")]
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{label}}}" for _, label in datasets)
    rule = " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(datasets)))
    table("tab_lira_robust", r"""The leak under other query-access attackers: LiRA AUC on the link score after log-only deletion (del.) and after
resetting the memories (reset), mean over seeds. The attacker's shadow streams leave out the other test-period events it does
not know; or it attacks 20 or 50 steps after the request (\ReviewAfterTwentyDays{} and \ReviewAfterFiftyDays{} days on
tgbl-review); or fewer candidate pairs are unknown at once ($K$; by default at most \LiraDefaultK{} per group, \LiraPairsWiki{}
on Wikipedia). With partial knowledge and the default $K$, $\varepsilon$-repair, the 1-hop rebuild and exact repair stay at or
below \PartialApproxMax{}; with full knowledge $\varepsilon$-repair is exposed everywhere and the 1-hop rebuild on Wikipedia,
Reddit and tgbl-review (on MOOC and LastFM only with $K=25$), exact repair never (Table~\ref{tab:liraknow}). With $K=25$ the
AUCs are noisy: exact repair ranges from \ExactKTwentyFiveMin{} to \ExactKTwentyFiveMax.""", "tab:robust",
          "l" + "cc" * len(datasets),
          f"attacker & {head} \\\\\n{rule}\n & " + " & ".join(["del.", "reset"] * len(datasets)) + " \\\\", rows)


def tab_lira_know():
    """The attack with query access and with white-box access, for each attacker variant and deletion method."""
    methods = [("store", "log-only"), ("reset", "reset"), ("restart", "restart"), ("khop:1", "1-hop"),
               ("eps:0.05", "$\\varepsilon$-repair"), ("exact", "exact")]
    rows = []
    for d, label in DS + [("tgbl-review", "tgbl-review")]:
        first = True
        for tag, variant in VARIANTS:
            M = lira_variant(d, tag)
            if not M:
                continue
            both = lambda m: (f"{get(M, m, 'logit_auc')['mean']:.2f}\\,/\\,{get(M, m, 'cosine_auc')['mean']:.2f}"
                              if get(M, m, "logit_auc") else "--")
            rows.append((label if first else "") + f" & {variant} & " + " & ".join(both(m) for m, _ in methods) + " \\\\")
            first = False
        rows.append("\\midrule")
    table("tab_lira_know", r"""The likelihood-ratio attack for every attacker variant and deletion method: AUC with query access (LiRA on the link
score) / with white-box access (LiRA on the cosine of the two memories), mean over seeds (\LiraSeedsWiki{} for Wikipedia and
Reddit, \LiraSeedsMooc{} otherwise; 16 shadow streams for tgbl-review, 64 otherwise).""", "tab:liraknow",
          "ll" + "c" * len(methods), " & attacker & " + " & ".join(label for _, label in methods) + " \\\\", rows[:-1],
          placement="!htb")


if __name__ == "__main__":
    for make in (tab_exact, tab_train_del, tab_cert, tab_late, tab_arch, tab_delays, tab_jac, tab_horizon, tab_del_full,
                 tab_lira_know, tab_lira_robust) + ((tab_data,) if "--data" in sys.argv else ()):
        try:
            make()
        except Exception as e:
            print(f"skipped {make.__name__}: {type(e).__name__}: {e}")
