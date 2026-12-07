"""Figures of the final blog post (version 2), drawn from the results of the individual runs.

  python scripts/make_figures_final2.py     -> report/figures/*.pdf and *.png
                                               (the PNGs go to $LATEGRAPH_BLOG_DIR/figures when that is set)

protocols       test AP per model, with the memory carried over from training or rebuilt with the final weights
memfree         accuracy against serving cost: TGN compared with models without a memory (GraphMixer-style, DyGFormer)
blockinv        block-invariant updates: how often repair matches never having seen the events bit for bit, and the cost
user_level      the leak after deleting users, per method                   (results/lira_users)
repeated        eight deletion requests: cost per request, drift of plain repair, the final leak
                                                                            (results/lira_users_rep)
data_activity   the four JODIE streams in their test periods: activity of users, events per item (from the data loaders)

Results that are missing are skipped. No figure is wider than 7.4 inches, so its text stays readable in Medium's
680-pixel column (a 9-point label is then about 11 pixels tall); panels that used to sit side by side are stacked.
"""
import glob
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
OUT_PDF = REPO / "report" / "figures"
OUT_PNG = Path(os.environ["LATEGRAPH_BLOG_DIR"]) / "figures" if os.environ.get("LATEGRAPH_BLOG_DIR") else OUT_PDF   # blog
for _folder in (OUT_PDF, OUT_PNG):
    _folder.mkdir(parents=True, exist_ok=True)
C = dict(store="#c53030", exact="#9ae6b4", bexact="#276749", block="#2b6cb0", replay="#718096", carried="#a0aec0",
         rebuilt="#2c5282", dyg="#b7791f", mixer="#975a16", nomem="#718096")
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "figure.dpi": 150})
DS = [("wikipedia", "Wikipedia"), ("reddit", "Reddit"), ("mooc", "MOOC"), ("lastfm", "LastFM")]
W = 7.4                                                   # width of all figures, in inches
DOT = dict(wikipedia=("#3182ce", -0.27), reddit=("#e53e3e", -0.09), mooc=("#38a169", 0.09), lastfm=("#805ad5", 0.27))


def save(fig, name):
    """Save a figure as PDF (for the report) and as PNG (for the blog), then close it."""
    fig.savefig(OUT_PDF / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_PNG / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", name)


def load(path):
    """Load a result file."""
    return json.load(open(path))


def runs(folder, pattern):
    """Result files in results/<folder> whose names match the regular expression ``pattern``, loaded."""
    d = R / folder
    return [load(q) for q in sorted(d.glob("*.json")) if re.fullmatch(pattern, q.name)] if d.exists() else []


def test_ap(data, suffix):
    """Test AP (rebuilt, carried) of a model variant over the seeds that have results for both protocols."""
    rebuilt, carried = [], []
    for p in sorted(glob.glob(str(R / "test_ap" / f"tgn_{data}_s[0-9]{suffix}.json"))):
        other = R / "test_ap_carried" / Path(p).name
        if re.fullmatch(rf"tgn_{data}_s\d{re.escape(suffix)}", Path(p).stem) and other.exists():
            rebuilt.append(load(p)["test_ap"])
            carried.append(load(other)["test_ap"])
    return np.array(rebuilt), np.array(carried)


def dygformer_ap(data):
    """Test AP of DyGFormer for each seed."""
    return [load(p)["test_ap"] for p in sorted(glob.glob(str(R / "dygformer" / f"dygformer_{data}_s[0-9].json")))]


def serving_file(data):
    """The serving-cost run: the re-timed one (results/serving_v2) if it exists, otherwise the first one."""
    p = R / "serving_v2" / f"latency_{data}.json"
    return p if p.exists() else R / "serving" / f"latency_{data}.json"


def protocols():
    """Figure 12 of the blog: test AP with the memory carried over and with the memory rebuilt, per model and
    dataset, with the range over the seeds."""
    models = [("", "TGN (GRU memory)"), ("_jodie", "JODIE (RNN memory)"), ("_ssm0.9c0.8", "TGN, contractive SSM memory"),
              ("_mixer", "GraphMixer-style (no memory)"), ("_nomem", "memory-free control"), ("dyg", "DyGFormer (no memory)")]
    fig, axes = plt.subplots(2, 2, figsize=(W, 5.6), sharey=True)
    for ax, (d, label) in zip(axes.flat, DS):
        for i, (suffix, _) in enumerate(models):
            y = len(models) - 1 - i
            if suffix == "dyg":
                ap = dygformer_ap(d)
                if ap:
                    ax.plot([min(ap), max(ap)], [y, y], color=C["dyg"], lw=1.5)
                    ax.plot(np.mean(ap), y, "D", color=C["dyg"], ms=6)
                continue
            rebuilt, carried = test_ap(d, suffix)
            if not rebuilt.size:
                continue
            if suffix in ("_mixer", "_nomem"):                 # without a memory both protocols agree: a single marker
                ax.plot([rebuilt.min(), rebuilt.max()], [y, y], color=C["dyg"], lw=1.5)
                ax.plot(rebuilt.mean(), y, "D", color=C["dyg"], ms=6)
                continue
            ax.plot([rebuilt.min(), rebuilt.max()], [y - 0.14, y - 0.14], color=C["rebuilt"], lw=1.2, alpha=0.6)
            ax.plot([carried.mean(), rebuilt.mean()], [y, y], color="#cbd5e0", lw=2.5, zorder=1)
            ax.plot(carried.mean(), y, "o", mfc="white", mec=C["carried"], mew=1.8, ms=7, zorder=2)
            ax.plot(rebuilt.mean(), y, "o", color=C["rebuilt"], ms=6.5, zorder=3)
        ax.set_title(label)
        ax.grid(axis="x", alpha=0.25)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([name for _, name in models][::-1])
    for ax in axes[1]:
        ax.set_xlabel("test AP")
    key = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=C["carried"], mew=1.8, ms=7,
                      label="memory carried over from training (PyG's example)"),
           plt.Line2D([], [], marker="o", ls="", color=C["rebuilt"], ms=6.5,
                      label="memory rebuilt with the final weights (as a replay must)"),
           plt.Line2D([], [], marker="D", ls="", color=C["dyg"], ms=6, label="memory-free: one protocol")]
    fig.tight_layout(h_pad=1.6)
    fig.legend(handles=key, loc="upper center", ncol=1, bbox_to_anchor=(0.5, 0.0))
    save(fig, "protocols")


def memfree():
    """Figure 13 of the blog: test AP against the time needed to score one batch, for TGN, the models without a
    memory and DyGFormer (the hollow circle with the arrow marks TGN's AP with the memory carried over)."""
    models = [("", "TGN", C["rebuilt"], "o"), ("_mixer", "GraphMixer-style", C["mixer"], "s"),
              ("_nomem", "memory-free control", C["nomem"], "^"), ("dyg", "DyGFormer", C["dyg"], "D")]
    have = [(d, label) for d, label in DS if serving_file(d).exists()]
    if not have:
        return
    fig, axes = plt.subplots(1, len(have), figsize=(W, 2.9))
    axes = np.atleast_1d(axes)
    for ax, (d, label) in zip(axes, have):
        serving = load(serving_file(d))
        seconds = {"": serving["tgn_score_batch_sec"], "_mixer": serving["mixer_score_batch_sec"],
                   "_nomem": serving["nomem_score_batch_sec"], "dyg": serving["dyg_score_batch_sec"]}
        for suffix, name, color, marker in models:
            ms = 1e3 * seconds[suffix]
            if suffix == "dyg":
                ap = dygformer_ap(d)
                ap = np.mean(ap) if ap else None
            else:
                rebuilt, carried = test_ap(d, suffix)
                ap = rebuilt.mean() if rebuilt.size else None
                if suffix == "" and carried.size:
                    ax.plot(ms, carried.mean(), marker, mfc="white", mec=color, mew=1.6, ms=7)
                    ax.annotate("", xy=(ms, rebuilt.mean()), xytext=(ms, carried.mean()),
                                arrowprops=dict(arrowstyle="->", color=color, lw=1))
            if ap is not None:
                ax.plot(ms, ap, marker, color=color, ms=7, label=name)
        ax.set_xscale("log")
        ax.set_title(label)
        ax.set_xticks([10, 100, 1000])
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("test AP")
    axes[1 if len(have) > 1 else 0].set_xlabel("ms to score one batch (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec=C["rebuilt"], ms=7))
    labels.append("TGN, memory carried over")
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    save(fig, "memfree")


def blockinv():
    """Figure 9 of the blog: the share of deletions that come out bit-identical to never having seen the events (with
    the laptop's default BLAS and with Intel's MKL), and the median time per request."""
    have = [(d, label, load(R / "blockinv" / f"blockinv_{d}_s0.json")) for d, label in DS
            if (R / "blockinv" / f"blockinv_{d}_s0.json").exists()]
    if not have:
        return
    mkl = {d: load(R / "blockinv_mkl" / f"blockinv_{d}_s0.json") for d, _ in DS
           if (R / "blockinv_mkl" / f"blockinv_{d}_s0.json").exists()}
    fig = plt.figure(figsize=(W, 5.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.5, wspace=0.12)
    top_left = fig.add_subplot(grid[0, 0])
    top_right = fig.add_subplot(grid[0, 1], sharey=top_left) if mkl else None
    bottom = fig.add_subplot(grid[1, :])
    variants = [("normal|exact", "plain exact repair (cone only)", C["exact"]),
                ("normal|bexact", "bit-exact repair (whole steps)", C["bexact"]),
                ("block|exact", "block-invariant exact repair (cone only)", C["block"]), ("normal|replay", "replay", C["replay"])]
    panels = [(top_left, have, "the laptop's default BLAS")]
    if mkl:
        panels.append((top_right, [(d, label, mkl[d]) for d, label, _ in have if d in mkl], "Intel MKL (x86-64)"))
    for ax, panel_runs, title in panels:
        x, width = np.arange(len(panel_runs)), 0.26
        for i, (v, _, color) in enumerate(variants[:3]):
            ax.bar(x + (i - 1) * width, [100 * np.mean([t[v]["bit_identical"] for t in b["trials"]]) for _, _, b in panel_runs],
                   width, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label, _ in panel_runs], fontsize=10)
        ax.set_ylim(0, 105)
        ax.set_title(title, fontsize=11)
    top_left.set_ylabel("% of deletions bit-identical\nto never having seen them")
    if mkl:
        plt.setp(top_right.get_yticklabels(), visible=False)
    kinds = [("event", "1 event"), ("events", "2–10 events"), ("user", "1 user"), ("users50", "50 users")]
    xk, width = np.arange(len(kinds)), 0.22
    for i, (v, _, color) in enumerate(variants):          # dot = median over datasets, line = their range
        medians = [[np.median([t[v]["ms"] for t in b["trials"] if t["kind"] == k]) for _, _, b in have] for k, _ in kinds]
        xs = xk + (i - 1.5) * width
        bottom.vlines(xs, [min(m) for m in medians], [max(m) for m in medians], color=color, lw=1.6)
        bottom.plot(xs, [np.median(m) for m in medians], "o", color=color, ms=7)
    for i in range(1, len(kinds)):
        bottom.axvline(i - 0.5, color="#e2e8f0", lw=0.8)
    bottom.set_yscale("log")
    bottom.set_xticks(xk)
    bottom.set_xticklabels([label for _, label in kinds])
    bottom.set_xlim(-0.5, len(kinds) - 0.5)
    bottom.set_ylabel("ms per deletion request")
    bottom.grid(axis="y", which="major", color="#edf2f7", lw=0.8)
    bottom.set_title("time per request, laptop CPU (default BLAS); dot: median, line: range over the datasets", fontsize=10)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in variants],
               labels=[name for _, name, _ in variants], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.03))
    save(fig, "blockinv")


def dots(ax, groups, series, ylim=(0.3, 1.02)):
    """A dot plot with ``groups`` on the x axis, one dot per dataset (the mean, with the standard deviation over
    seeds as a bar) and a dashed line at chance (0.5). ``series`` maps each dataset to the values of every group,
    each a list over seeds."""
    for d, values in series.items():
        color, dx = DOT[d]
        for i, v in enumerate(values):
            if v:
                ax.errorbar(i + dx, np.mean(v), yerr=np.std(v), fmt="o", color=color, ms=5.5, lw=1, capsize=0)
    ax.axhline(0.5, color="#1a202c", lw=0.8, ls="--")
    for i in range(1, len(groups)):
        ax.axvline(i - 0.5, color="#e2e8f0", lw=0.8)
    ax.set_xticks(range(len(groups)))
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(*ylim)


def user_level():
    """Figure 6 of the blog: the AUC of the user-level audits per method and dataset, from the scores and from the
    memories (for block-invariant exact repair, the runs with --block 64)."""
    methods = [("store", "log-only"), ("reset", "reset"), ("restart", "learned\nrestart"), ("khop:1", "1-hop\nrebuild"),
               ("eps:0.05", "ε-repair"), ("exact", "exact\nrepair"), ("bexact", "bit-exact\nrepair"),
               ("block", "block-inv.\nexact repair")]
    have = [(d, label, runs("lira_users", rf"lira_users_{d}_s\d\.json"), runs("lira_users", rf"lira_users_{d}_s\d_block64\.json"))
            for d, label in DS]
    have = [h for h in have if h[2]]
    if not have:
        return
    fig, axes = plt.subplots(2, 1, figsize=(W, 5.4), sharex=True)
    for ax, (key, title) in zip(axes, (("logit", "(a) from the model's scores (query access)"),
                                       ("cosine", "(b) from the memories (white-box access)"))):
        series = {d: [[r["methods"]["exact"][key]["auc"] for r in block] if m == "block" else
                      [r["methods"][m][key]["auc"] for r in plain if m in r["methods"]] for m, _ in methods]
                  for d, _, plain, block in have}
        dots(ax, methods, series)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("membership AUC")
    axes[1].set_xticklabels([label for _, label in methods], fontsize=10)
    handles = [plt.Line2D([], [], marker="o", ls="", color=DOT[d][0], ms=5.5) for d, _, _, _ in have]
    fig.tight_layout(h_pad=1.2)
    fig.legend(handles, [label for _, label, _, _ in have], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    save(fig, "user_level")


def repeated():
    """Figure 11 of the blog: eight repeated requests, with updates and time as a share of replaying at every
    request, and the attack after the last request."""
    have = [(d, label, runs("lira_users_rep", rf"lira_users_{d}_s\d_R8\.json")) for d, label in DS]
    have = [h for h in have if h[2] and all(r.get("batched_replay") for r in h[2])]
    block = {d: runs("lira_users_rep", rf"lira_users_{d}_s\d_R8_block64\.json") for d, _, _ in have}
    if not have:
        return
    fig = plt.figure(figsize=(W, 6.0))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.55, wspace=0.42)
    work_ax, time_ax, attack_ax = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    x, width = np.arange(len(have)), 0.17
    labels = [label for _, label, _ in have]
    replay_work = lambda r: sum(q["replay"]["recomputed"] for q in r["requests"])
    work = lambda r, m: sum(q["methods"][m]["recomputed"] for q in r["requests"] if m in q["methods"])
    replay_sec = lambda r: sum(q["replay"]["sec"] for q in r["requests"])
    secs = lambda r, m: sum(q["methods"][m]["sec"] for q in r["requests"] if m in q["methods"])
    # a bar per way of serving the requests: (its colour, and its work and time as shares of replaying at each request);
    # the block mode is compared with its own runs and its own replay
    bars = [(C["replay"], lambda r: 1.0, lambda r: 1.0, "replay each request"),
            ("#a0aec0", lambda r: r["batched_replay"]["recomputed"] / replay_work(r),
             lambda r: r["batched_replay"]["sec"] / replay_sec(r), "one batched replay at the end"),
            (C["bexact"], lambda r: work(r, "bexact") / replay_work(r), lambda r: secs(r, "bexact") / replay_sec(r),
             "bit-exact repair, each request"),
            (C["exact"], lambda r: work(r, "exact") / replay_work(r), lambda r: secs(r, "exact") / replay_sec(r),
             "exact repair, each request"),
            (C["block"], None, None, "block-invariant exact repair, each request")]
    for ax, part, block_share in ((work_ax, 1, lambda r: work(r, "exact") / replay_work(r)),
                                  (time_ax, 2, lambda r: secs(r, "exact") / replay_sec(r))):
        for i, bar in enumerate(bars):
            share = bar[part]
            if share is None:
                values = [100 * np.mean([block_share(r) for r in block[d]]) if block[d] else np.nan for d, _, _ in have]
            else:
                values = [100 * np.mean([share(r) for r in rs]) for _, _, rs in have]
            ax.bar(x + (i - 2) * width, values, width, color=bar[0], **({"label": bar[3]} if ax is work_ax else {}))
        if ax is time_ax:
            ax.axhline(100, color="#1a202c", lw=0.8, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel("% of replaying at each request")
        if ax is work_ax:
            ax.set_title("work: node updates", fontsize=11)
        else:
            ax.set_title("wall-clock time (laptop CPU)", fontsize=10)
    methods = [("store", C["store"]), ("exact", C["exact"]), ("bexact", C["bexact"]), ("block", C["block"])]
    for i, (m, color) in enumerate(methods):              # dots show the attack after the last request (a bar would
        for k, (d, _, rs) in enumerate(have):             # begin at an arbitrary AUC)
            v = [r["methods"]["exact"]["logit"]["auc"] for r in block[d]] if m == "block" else \
                [r["methods"][m]["logit"]["auc"] for r in rs]
            if v:
                attack_ax.errorbar(k + (i - 1.5) * 0.16, np.mean(v), yerr=np.std(v), fmt="o", color=color, ms=6, lw=1, capsize=0)
    attack_ax.axhline(0.5, color="#1a202c", lw=0.8, ls="--")
    attack_ax.set_ylim(0.3, 1.02)
    attack_ax.set_xlim(-0.5, len(have) - 0.5)
    attack_ax.set_xticks(x)
    attack_ax.set_xticklabels(labels)
    attack_ax.set_ylabel("membership AUC (scores)")
    attack_ax.set_title("the attack after the eighth request (dashed: chance)", fontsize=10)
    # a single legend for both rows: each colour is one way to serve the requests (bars: its cost, dots: its attack AUC)
    keys = [("replay at each request", C["replay"]), ("one batched replay at the end", "#a0aec0"),
            ("log-only deletion (attack only)", C["store"]), ("exact repair at each request", C["exact"]),
            ("bit-exact repair at each request", C["bexact"]), ("block-invariant exact repair at each request", C["block"])]
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=color) for _, color in keys], labels=[key for key, _ in keys],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.03), fontsize=10)
    save(fig, "repeated")


def data_activity(from_data: bool = False):
    """How the four JODIE streams look in their test periods: the activity of users and how events are spread over
    items. The curves are computed from the data (``from_data``, as when the blog is built) and stored in
    report/data_activity.json, so that the notebook can redraw the figure without downloading every dataset."""
    out = REPO / "report" / "data_activity.json"              # derived from data, not a run, so not in results/
    if from_data or not out.exists():
        sys.path.insert(0, str(REPO))
        from lategraph.data import load as load_stream
        curves = {}
        for d, _ in DS:
            st = load_stream(d)
            src, dst = st.src[st.test0:].numpy(), st.dst[st.test0:].numpy()
            per_user = np.bincount(src)
            per_user = np.sort(per_user[per_user > 0])
            events = np.unique(per_user)
            share = 1 - np.searchsorted(per_user, events, side="left") / len(per_user)   # share with >= x events
            per_item = np.sort(np.bincount(dst - st.dst_min, minlength=st.dst_max - st.dst_min + 1))[::-1]
            curves[d] = dict(events=events.tolist(), share=share.tolist(), per_item=per_item.tolist())
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(curves, open(out, "w"))
    curves = load(out)
    fig, (users_ax, items_ax) = plt.subplots(1, 2, figsize=(W, 2.9))
    for d, label in DS:
        c = curves[d]
        users_ax.step(c["events"], 100 * np.array(c["share"]), where="post", color=DOT[d][0], lw=1.6, label=label)
        items_ax.plot(np.arange(1, len(c["per_item"]) + 1), np.maximum(c["per_item"], 0.8), color=DOT[d][0], lw=1.6,
                      label=label)
    users_ax.set_xscale("log")
    users_ax.set_yscale("log")
    users_ax.set_xlabel("events of a user in the test period")
    users_ax.set_ylabel("% of users with at least\nthis many events")
    users_ax.set_title("(a) users' activity", fontsize=11)
    items_ax.set_xscale("log")
    items_ax.set_yscale("log")
    items_ax.set_xlabel("items, from the busiest")
    items_ax.set_ylabel("events of the item\nin the test period")
    items_ax.set_title("(b) events per item", fontsize=11)
    for ax in (users_ax, items_ax):
        ax.grid(alpha=0.25, which="major")
    fig.tight_layout()
    handles, labels = users_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    save(fig, "data_activity")


if __name__ == "__main__":
    for figure in (protocols, memfree, blockinv, user_level, repeated, lambda: data_activity(from_data=True)):
        figure()
