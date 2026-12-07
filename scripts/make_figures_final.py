"""Result figures of the final report and of the blog post, drawn from results/summary.json (scripts/aggregate.py) and
from a few files of single runs.

  python scripts/make_figures_final.py        -> report/figures/*.pdf and *.png

When LATEGRAPH_PAPER_DIR or LATEGRAPH_BLOG_DIR is set, the PDFs are also written to that paper's figures/ folder and
the PNGs to the blog's. A figure whose results are missing is skipped (a placeholder PDF lets a draft compile while
experiments are still running).
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt               # noqa: E402
from matplotlib.ticker import FuncFormatter   # noqa: E402
import numpy as np                            # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
S = json.load(open(RES / "summary.json"))
# always report/figures in the repository; a paper's and the blog's folders only when the environment names them
PAPER_DIR, BLOG_DIR = (Path(os.environ[v]) if os.environ.get(v) else None for v in ("LATEGRAPH_PAPER_DIR", "LATEGRAPH_BLOG_DIR"))
OUT_PDF = REPO / "report" / "figures"
OUT_PDFS = [OUT_PDF] + ([PAPER_DIR / "figures"] if PAPER_DIR else [])
OUT_PNG = BLOG_DIR / "figures" if BLOG_DIR else OUT_PDF
for _folder in OUT_PDFS + [OUT_PNG]:
    _folder.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "figure.dpi": 150})
NAMES = {"wikipedia": "Wikipedia", "reddit": "Reddit", "mooc": "MOOC", "lastfm": "LastFM", "sec": "SEC Form 4",
         "tgbl-review": "tgbl-review"}
COLORS = {"wikipedia": "#3182ce", "reddit": "#e53e3e", "mooc": "#38a169", "lastfm": "#805ad5", "tgbl-review": "#dd6b20"}
POLICY_COLORS = dict(exact="#2f855a", eps="#3182ce", khop="#805ad5", replay="#4a5568", arrival="#d53f8c", drop="#975a16",
                     buf="#e53e3e")
DELETION = [("store", "log-only"), ("reset", "reset"), ("restart", "learned\nrestart"), ("khop:1", "1-hop\nrebuild"),
            ("eps:0.05", "ε-repair"), ("exact", "exact\nrepair")]           # names used in the blog
ATTENTION = RES / "influence" / "attention_vs_channels.json"                # from scripts/analyze_influence.py


def save(fig, name):
    """Save a figure as PDF (figures of the report and paper) and as PNG (figures of the blog), then close it."""
    for folder in OUT_PDFS:
        fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_PNG / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", name)


def stat(d, *keys, default=None):
    """Look up d[k1][k2]... (``default`` if a key is missing); an aggregated value is returned as (mean, std)."""
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    if isinstance(d, dict) and "mean" in d:
        return d["mean"], d["std"]
    return d


def lira_datasets():
    """Datasets that have likelihood-ratio attacks on the standard TGN."""
    return [d for d in ("wikipedia", "reddit", "mooc", "lastfm", "tgbl-review") if f"{d}|attn" in S.get("lira", {})]


def attack_runs(d):
    """Aggregated attacks of ``d``: the methods of the likelihood-ratio runs and those of the deletion runs."""
    return S["lira"][f"{d}|attn"]["methods"], S.get("deletion", {}).get(f"main|{d}|attn", {}).get("methods", {})


def deletion_full():
    """Leak after deletion per dataset, for four attacks (link score, memory probe, likelihood-ratio test on the
    scores and on the memories) and five methods (as bars)."""
    ds = lira_datasets()
    if not ds:
        return
    methods = [("store", "log-only"), ("reset", "reset"), ("restart", "restart"), ("eps:0.05", "ε-repair"), ("exact", "exact")]
    attacks = [("link score", "#a0aec0", lambda L, D, k: stat(L, k, "raw_logit_auc")),
               ("memory probe", "#4a5568", lambda L, D, k: stat(D, k, "attacks", "probe_0")),
               ("LiRA (score)", "#c53030", lambda L, D, k: stat(L, k, "logit_auc")),
               ("LiRA (memory)", "#ed8936", lambda L, D, k: stat(L, k, "cosine_auc"))]
    fig, axes = plt.subplots(1, len(ds), figsize=(2.75 * len(ds), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.19
    for ax, d in zip(axes, ds):
        L, D = attack_runs(d)
        for j, (label, color, value) in enumerate(attacks):
            xs, ys, es = [], [], []
            for i, (k, _) in enumerate(methods):
                v = value(L, D, k)
                if v is not None:
                    xs.append(i + (j - 1.5) * width)
                    ys.append(v[0])
                    es.append(v[1])
            ax.bar(xs, ys, width, yerr=es, capsize=1.5, label=label, color=color)
        ax.axhline(0.5, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([label for _, label in methods], rotation=30, ha="right")
        for i, (k, _) in enumerate(methods):
            if stat(L, k, "cosine_auc") is None:
                ax.text(i, 0.52, "not run", ha="center", va="bottom", fontsize=7, color="#718096", rotation=90)
        n = S["lira"][f"{d}|attn"]["n"]
        ax.set_title(f"{NAMES[d]} ({n} seed{'s' if n > 1 else ''})", fontsize=9)
        ax.set_ylim(0.0, 1.0)
    axes[0].set_ylabel("membership AUC (0.5 = forgotten)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.08))
    save(fig, "deletion_full")


def deletion():
    """Leak after deletion for two classes of attacker. (a) Query access: the model's link score of the pair, on its
    own (hollow) and inside the likelihood-ratio test (filled). (b) White-box access: a probe on the two memories
    (hollow) and the likelihood-ratio test on their cosine (filled). Mean +- std over the seeds, for every dataset."""
    ds = lira_datasets()
    if not ds:
        return
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.6), sharex=True)        # <= 7.4 inches wide, readable on Medium
    offsets = np.linspace(-0.3, 0.3, len(ds))
    panels = [("(a) query access: link scores\nfilled: likelihood-ratio test; hollow: the score alone",
               lambda L, D, k: stat(L, k, "raw_logit_auc"), lambda L, D, k: stat(L, k, "logit_auc")),
              ("(b) white-box access: memories\nfilled: likelihood-ratio test; hollow: a probe alone",
               lambda L, D, k: stat(D, k, "attacks", "probe_0"), lambda L, D, k: stat(L, k, "cosine_auc"))]
    for ax, (title, weak, strong) in zip(axes, panels):
        for j, d in enumerate(ds):
            L, D = attack_runs(d)
            for i, (k, _) in enumerate(DELETION):
                x, filled, hollow = i + offsets[j], strong(L, D, k), weak(L, D, k)
                if filled is not None:
                    ax.errorbar(x, filled[0], yerr=filled[1], fmt="o", ms=4, color=COLORS[d], ecolor=COLORS[d],
                                elinewidth=0.8, capsize=1.2, label=NAMES[d] if i == 0 else None, zorder=3)
                if hollow is not None:
                    ax.plot(x, hollow[0], "o", ms=4, mfc="white", mec=COLORS[d], mew=0.9, zorder=2)
        ax.axhline(0.5, color="k", lw=0.8, ls="--", zorder=1)
        for i in range(1, len(DELETION)):
            ax.axvline(i - 0.5, color="#e2e8f0", lw=0.8, zorder=0)
        ax.set_xticks(range(len(DELETION)))
        ax.set_xticklabels([label for _, label in DELETION], fontsize=10)
        ax.set_xlim(-0.5, len(DELETION) - 0.5)
        ax.set_ylim(0.0, 1.03)
        ax.set_title(title, fontsize=10.5)
        ax.tick_params(axis="y", labelsize=10)
        ax.set_ylabel("membership AUC", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0), fontsize=10,
               handletextpad=0.3, columnspacing=1.2)                # datasets; the panel titles explain the markers
    save(fig, "deletion")


def deletion_lira():
    """Figure 5 of the blog, drawn in the style of its Figure 6 (deleting users): the likelihood-ratio test on (a)
    the model's link scores (query access) and (b) the cosine of the two memories (white-box access), with one dot
    per dataset (the mean, with the std over seeds as a bar). The attacks that use a single statistic, from
    deletion(), are left out; the post quotes their numbers."""
    ds = lira_datasets()
    if not ds:
        return
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True)
    offsets = np.linspace(-0.3, 0.3, len(ds))
    for ax, (key, title) in zip(axes, (("logit_auc", "(a) from the model's scores (query access)"),
                                       ("cosine_auc", "(b) from the memories (white-box access)"))):
        for j, d in enumerate(ds):
            L = S["lira"][f"{d}|attn"]["methods"]
            for i, (k, _) in enumerate(DELETION):
                v = stat(L, k, key)
                if v is not None:
                    ax.errorbar(i + offsets[j], v[0], yerr=v[1], fmt="o", color=COLORS[d], ms=5.5, lw=1, capsize=0,
                                label=NAMES[d] if i == 0 else None)
        ax.axhline(0.5, color="#1a202c", lw=0.8, ls="--")
        for i in range(1, len(DELETION)):
            ax.axvline(i - 0.5, color="#e2e8f0", lw=0.8)
        ax.set_xticks(range(len(DELETION)))
        ax.set_xlim(-0.5, len(DELETION) - 0.5)
        ax.set_ylim(0.3, 1.02)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("membership AUC")
    axes[1].set_xticklabels([label for _, label in DELETION], fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(h_pad=1.2)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 0.0), handletextpad=0.3,
               columnspacing=1.2)
    save(fig, "deletion_lira")


def train_deletion():
    """Deleting events of the training period: membership AUC of the link score and of the memory probe after each
    method, per dataset (as bars)."""
    T = S.get("train_deletion", {})
    ds = [d for d in ("wikipedia", "reddit", "mooc") if d in T]
    if not ds:
        return
    methods = [("none", "no deletion"), ("store", "log-only"), ("memory", "memory repair"), ("finetune", "+ fine-tune"),
               ("retrain", "retrain")]
    fig, axes = plt.subplots(1, len(ds), figsize=(3.2 * len(ds), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, ds):
        M = T[d]["methods"]
        for j, (attack, color, label) in enumerate((("logit", "#a0aec0", "link score"), ("probe", "#4a5568", "memory probe"))):
            ax.bar(np.arange(len(methods)) + (j - 0.5) * 0.36, [M[k][attack]["mean"] for k, _ in methods], 0.36,
                   yerr=[M[k][attack]["std"] for k, _ in methods], capsize=1.5, color=color, label=label)
        ax.axhline(0.5, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([label for _, label in methods], rotation=30, ha="right")
        ax.set_title(f"{NAMES[d]} ({T[d]['n']} seeds)")
        ax.set_ylim(0.4, 0.8)
    axes[0].set_ylabel("membership AUC")
    axes[-1].legend(fontsize=8)
    save(fig, "train_deletion")


def certificate():
    """Contractive memories on Wikipedia: share of certified updates against MRR, for the penalised TGNs and the
    contractive cells (small dots for seeds, large dots for their mean)."""
    contraction, streams = S.get("contraction", {}), S.get("streaming", {})
    points = []
    for variant, label, color, marker in (
            ("attn", "standard TGN", "#1a202c", "o"), ("rho0.95_lam10", "penalty ρ=0.95 (λ=10)", "#90cdf4", "s"),
            ("rho0.85_lam10", "penalty ρ=0.85 (λ=10)", "#3182ce", "s"), ("rho0.75_lam10", "penalty ρ=0.75 (λ=10)", "#1a365d", "s"),
            ("rho0.85_lam1", "penalty ρ=0.85, λ=1", "#3182ce", "^"), ("rho0.85_lam100", "penalty ρ=0.85, λ=100", "#3182ce", "v"),
            ("crnn0.95", "contractive cell ρ≤0.95 (c=0.5)", "#9ae6b4", "D"),
            ("crnn0.9", "contractive cell ρ≤0.9 (c=0.5)", "#48bb78", "D"),
            ("crnn0.8", "contractive cell ρ≤0.8 (c=0.5)", "#22543d", "D"),
            ("crnn0.95c0.7", "contractive cell ρ≤0.95, c=0.7", "#f6ad55", "D"),
            ("crnn0.99c0.9", "contractive cell ρ≤0.99, c=0.9", "#dd6b20", "D")):
        c, s = contraction.get(f"wikipedia|{variant}"), streams.get(f"main|wikipedia|{variant}|rand|bq200")
        if not c or not s:
            continue
        certified = np.full(c["n"], 100.0) if "crnn" in variant else 100 * np.array(c["certified"]["values"])
        mrr = np.array(s["methods"]["oracle"]["mrr"]["values"])
        k = min(len(certified), len(mrr))
        points.append((label, color, marker, certified[:k], mrr[:k]))
    if not points:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    for label, color, marker, x, y in points:
        ax.scatter(x, y, s=12, color=color, marker=marker, alpha=0.35)
        ax.scatter([x.mean()], [y.mean()], s=64, color=color, marker=marker, edgecolor="k", lw=0.6, label=label)
    ax.set_xlabel("updates that contract (%; contractive cell: all, by construction)")
    ax.set_ylabel("test MRR (Wikipedia)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5, scatterpoints=1)
    ax.set_xlim(-5, 105)
    save(fig, "certificate")


def main_streams(ds):
    """Late-event runs of the standard TGN (random delays, steps of 200 events) for the datasets that have them."""
    streams = S.get("streaming", {})
    return [d for d in ds if f"main|{d}|attn|rand|bq200" in streams], streams


def late_events():
    """Policies for late events: disagreement in the top-1 prediction with exact repair against compute, one panel
    per dataset (the blog uses late_policies instead)."""
    ds, streams = main_streams(("wikipedia", "reddit", "mooc"))
    if not ds:
        return
    policies = [("replay", "full replay", POLICY_COLORS["replay"], "s"), ("exact", "exact repair", POLICY_COLORS["exact"], "o"),
                ("eps:0.05", "ε-repair", POLICY_COLORS["eps"], "^"), ("khop:1", "1-hop rebuild", POLICY_COLORS["khop"], "v"),
                ("arrival", "apply on arrival", POLICY_COLORS["arrival"], "D"), ("drop", "drop late", POLICY_COLORS["drop"], "X"),
                ("buffer:1", "buffer 1 h", POLICY_COLORS["buf"], "P")]       # marker per policy; points near 0 overlap
    fig, axes = plt.subplots(1, len(ds), figsize=(7.4, 2.9))              # <= 7.4 inches wide, readable on Medium
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, ds):
        runs = streams[f"main|{d}|attn|rand|bq200"]
        for k, label, color, marker in policies:
            if k not in runs["methods"]:
                continue
            cost = np.array(runs["methods"][k]["cost_x_normal"]["values"])
            differ = 100 * (1 - np.array(runs["methods"][k]["top1_agree"]["values"]))
            ax.errorbar(cost.mean(), differ.mean(), xerr=cost.std(), yerr=differ.std(), fmt=marker, color=color, ms=6.5,
                        capsize=2, label=label, mfc="none" if k in ("replay", "exact") else color, mew=1.4)   # hollow: refs
        ax.set_xscale("log")
        ax.set_title(f"{NAMES[d]} ({runs['n']} seeds)", fontsize=9.5)
        ax.tick_params(labelsize=8.5)
    axes[len(axes) // 2].set_xlabel("compute (× normal processing, log scale)")
    axes[0].set_ylabel("top-1 predictions that differ\nfrom exact repair (%)")
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=10)
    save(fig, "late_events")


def late_policies():
    """Figure 15 of the blog: the policies for late events, one per row (ordered by compute on Reddit and MOOC; on
    Wikipedia, eps-repair costs slightly less than buffering), showing (a) the share of top-1 predictions that differ
    from exact repair and (b) the compute relative to normal processing (log scale), with one dot per dataset (the
    mean, with the std over seeds as a bar). It shows the numbers of late_events(), where the points near 0 overlap."""
    ds, streams = main_streams(("wikipedia", "reddit", "mooc"))
    if not ds:
        return
    policies = [("drop", "drop late"), ("arrival", "apply on arrival"), ("buffer:1", "buffer 1 h"), ("eps:0.05", "ε-repair"),
                ("khop:1", "1-hop rebuild"), ("exact", "exact repair"), ("replay", "full replay")]
    offsets = np.linspace(-0.22, 0.22, len(ds))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True)
    for j, d in enumerate(ds):
        runs = streams[f"main|{d}|attn|rand|bq200"]
        for i, (k, _) in enumerate(policies):
            if k not in runs["methods"]:
                continue
            cost = np.array(runs["methods"][k]["cost_x_normal"]["values"])
            differ = 100 * (1 - np.array(runs["methods"][k]["top1_agree"]["values"]))
            for ax, v in zip(axes, (differ, cost)):
                ax.errorbar(v.mean(), i + offsets[j], xerr=v.std(), fmt="o", color=COLORS[d], ms=5, lw=1, capsize=0,
                            label=f"{NAMES[d]} ({runs['n']} seeds)" if i == 0 and ax is axes[0] else None)
    for ax in axes:
        for i in range(1, len(policies)):
            ax.axhline(i - 0.5, color="#e2e8f0", lw=0.8)
        ax.tick_params(labelsize=9.5)
    axes[0].set_yticks(range(len(policies)))
    axes[0].set_yticklabels([label for _, label in policies], fontsize=10)
    axes[0].set_ylim(len(policies) - 0.5, -0.5)                         # first policy at the top
    axes[0].set_xlim(left=-2)
    axes[0].set_xlabel("top-1 predictions that differ\nfrom exact repair (%)", fontsize=10)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("compute (× normal processing,\nlog scale)", fontsize=10)
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))   # 1×, 10×
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.0)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 0.0), handletextpad=0.3,
               columnspacing=1.2)
    save(fig, "late_policies")


def influence():
    """Exact influence of leaving one event out: by recency and by channel (left), and what attention sees and
    follows (right). Both panels use one colour per dataset; on the right, shares with 95% bootstrap intervals over
    the queries of all seeds."""
    I = S.get("influence", {})
    ds = [d for d in ("wikipedia", "reddit", "mooc") if d in I]
    if not ds:
        return
    channels = json.load(open(ATTENTION)) if ATTENTION.exists() else {}
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6), gridspec_kw=dict(width_ratios=[1.2, 1]))
    for d in ds:
        rank = np.arange(1, len(I[d]["by_rank"]) + 1)
        axes[0].plot(rank, I[d]["mem_by_rank"], "-o", ms=2.5, color=COLORS[d], lw=1.2)
        axes[0].plot(rank, I[d]["list_by_rank"], "--", color=COLORS[d], lw=1)
    axes[0].axvline(10.5, color="k", lw=0.8, ls=":")
    axes[0].text(10.8, 0.92 * axes[0].get_ylim()[1], "attention sees only\nthe 10 newest", fontsize=6.5, ha="left", va="top",
                 color="#4a5568")
    axes[0].set_xlabel("how recent the deleted event is (1 = newest)", fontsize=8)
    axes[0].set_ylabel("mean |change of the score|", fontsize=8)
    axes[0].tick_params(labelsize=7.5)
    axes[0].set_xticks([1, 5, 10, 15, 20])
    key = [plt.Line2D([], [], color="#4a5568", marker="o", ms=2.5, lw=1.2), plt.Line2D([], [], color="#4a5568", ls="--", lw=1)]
    axes[0].legend(key, ["through the memory", "through the neighbour list"], fontsize=6.5, loc="upper right",
                   bbox_to_anchor=(1.0, 0.72))
    bars = [("outside", "influence that\nattention\nnever sees"), ("top1_list", "top-attended\n= top event\n(list channel)"),
            ("top1_total", "top-attended\n= top event\n(total)")]
    x, width = np.arange(len(bars)), 0.8 / len(ds)
    for i, d in enumerate(ds):
        a = channels.get(d, {})
        outside = I[d]["share_outside_list"]
        values = [100 * outside["mean"], 100 * a.get("top1_list", np.nan), 100 * a.get("top1_total", np.nan)]
        below = [100 * outside["std"], 100 * (a.get("top1_list", 0) - a.get("top1_list_ci", [0, 0])[0]),
                 100 * (a.get("top1_total", 0) - a.get("top1_total_ci", [0, 0])[0])]
        above = [100 * outside["std"], 100 * (a.get("top1_list_ci", [0, 0])[1] - a.get("top1_list", 0)),
                 100 * (a.get("top1_total_ci", [0, 0])[1] - a.get("top1_total", 0))]
        axes[1].bar(x + (i - (len(ds) - 1) / 2) * width, values, width, yerr=[below, above], capsize=2, color=COLORS[d],
                    label=NAMES[d])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([label for _, label in bars], fontsize=6.5)
    axes[1].set_ylabel("% of influence / of predictions", fontsize=8)
    axes[1].tick_params(axis="y", labelsize=7.5)
    chance = 100 * np.mean([channels[d]["top1_chance"] for d in ds if "top1_chance" in channels.get(d, {})] or [np.nan])
    axes[1].plot([0.55, 2.45], [chance, chance], color="k", ls="--", lw=0.8)    # picking at random from the list
    axes[1].text(2.47, chance, "chance", fontsize=6.5, va="center")
    axes[1].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    save(fig, "influence")


def attention():
    """Explainability for the blog: how often the neighbour with the most attention is the most influential event (an
    exact counterfactual), counting either all of an event's influence or only its effect through the neighbour list,
    per dataset. Dots show the share over the predictions of all seeds, lines the 95% bootstrap intervals, and the
    dashed line a random pick from the list."""
    channels = json.load(open(ATTENTION)) if ATTENTION.exists() else {}
    ds = [d for d in ("wikipedia", "reddit", "mooc") if d in channels]
    if not ds:
        return
    groups = [("top1_total", "all of the event's influence\n(memory and neighbour list)"),
              ("top1_list", "its influence through the\nneighbour list only")]
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    for i, d in enumerate(ds):
        for k, (key, _) in enumerate(groups):
            share, (lo, hi) = 100 * channels[d][key], channels[d][f"{key}_ci"]
            x = k + (i - (len(ds) - 1) / 2) * 0.18
            ax.plot([x, x], [100 * lo, 100 * hi], color=COLORS[d], lw=1.6)
            ax.plot(x, share, "o", ms=7, color=COLORS[d], label=NAMES[d] if k == 0 else None)
    chance = 100 * np.mean([channels[d]["top1_chance"] for d in ds])
    ax.axhline(chance, color="#1a202c", lw=0.8, ls="--")
    ax.text(1.42, chance + 1.0, "a random pick", fontsize=9, ha="right", va="bottom")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([label for _, label in groups], fontsize=10)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(0, 60)
    ax.set_ylabel("% of predictions where the\nmost-attended event is the most\ninfluential one", fontsize=9.5)
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(fontsize=9.5, loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, "attention")


def repair_age():
    """Speed-up of exact repair over replay as a function of the edit's age (scripts/bench_age.py), one panel per
    dataset: edits that recompute at least one update (blue, with a median line per age bin) and edits that recompute
    nothing (grey)."""
    ds = [d for d in ("wikipedia", "reddit", "mooc", "lastfm") if (RES / "bench_age" / f"bench_age_{d}.json").exists()]
    if not ds:
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), sharey=True)          # <= 7.4 inches wide, readable on Medium
    axes = np.atleast_1d(axes).ravel()
    for ax, d in zip(axes, ds):
        bench = json.load(open(RES / "bench_age" / f"bench_age_{d}.json"))
        trials = bench["trials"]
        age = np.array([t["age_steps"] for t in trials])
        speedup = np.array([t["ms_replay"] / max(t["ms_indexed"], 1e-6) for t in trials])
        effective = np.array([t["recomputed"] > 0 for t in trials])
        ax.scatter(age[~effective], speedup[~effective], s=5, alpha=0.4, color="#a0aec0", lw=0, label="recomputes nothing")
        ax.scatter(age[effective], speedup[effective], s=5, alpha=0.5, color="#3182ce", lw=0, label="recomputes an update")
        if effective.sum() >= 8:                                          # median per age bin (bins = age quintiles)
            edges = np.unique(np.quantile(age[effective], np.linspace(0, 1, 6)).astype(int))
            middles, medians = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                chosen = effective & (age >= lo) & (age <= hi)
                if chosen.sum() >= 3:
                    middles.append((lo + hi) / 2)
                    medians.append(np.median(speedup[chosen]))
            ax.plot(middles, medians, color="#1a365d", lw=1.5, marker="o", ms=3)
        ax.axhline(1, color="#c53030", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_title(f"{NAMES[d]} (benchmark window: {bench['window_steps']} steps)", fontsize=10)
        ax.tick_params(labelsize=8.5)
    for ax in axes[2:]:
        ax.set_xlabel("age of the edit (steps)", fontsize=9)
    for ax in axes[::2]:
        ax.set_ylabel("replay time / repair time", fontsize=9)
    axes[0].legend(fontsize=8.5, loc="upper left", markerscale=2, handletextpad=0.2)
    axes[0].text(0.97, 0.03, "below the dashed line,\nreplay is faster", transform=axes[0].transAxes, ha="right", va="bottom",
                 fontsize=8.5, color="#c53030")
    for ax in axes:
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, 0.2), hi)
    fig.tight_layout()
    save(fig, "repair_age")


if __name__ == "__main__":
    for figure in (deletion, deletion_lira, deletion_full, train_deletion, certificate, late_events, late_policies, influence,
                   attention, repair_age):
        try:
            figure()
        except Exception as e:                                    # continue while some results are missing
            print(f"skipped {figure.__name__}: {type(e).__name__}: {e}", file=sys.stderr)
        if not (OUT_PDF / f"{figure.__name__}.pdf").exists():     # placeholder, so that drafts still compile
            fig, ax = plt.subplots(figsize=(6, 1.2))
            ax.axis("off")
            ax.text(0.5, 0.5, f"{figure.__name__}: results pending", ha="center", va="center", color="#c53030")
            for folder in OUT_PDFS:
                fig.savefig(folder / f"{figure.__name__}.pdf")
            plt.close(fig)
