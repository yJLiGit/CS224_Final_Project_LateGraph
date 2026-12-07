"""Gather the result files of all runs into results/summary.json, the input of make_numbers_final.py,
make_figures_final.py and make_tables_final.py.

  python scripts/aggregate.py

Runs are grouped by dataset and model variant (and also by setting when an experiment has several). A value over the
seeds of a group is stored as its mean, sample standard deviation, count and the values of the individual seeds.
"""
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                     # noqa: E402

R = paths.RESULTS


def ms(values):
    """Mean, sample standard deviation, count and the values themselves, skipping None (None if nothing remains)."""
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return None
    return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if v.size > 1 else 0.0, n=int(v.size),
                values=[float(x) for x in v])


def load(path):
    """Load a result file."""
    with open(path) as f:
        return json.load(f)


def runs_in(folder, pattern="*.json", skip_debug=False):
    """Result files in results/<folder> that match ``pattern``, loaded in name order (without debug runs if
    requested)."""
    for path in sorted(glob.glob(str(R / folder / pattern))):
        if skip_debug and "debug" in Path(path).name:
            continue
        yield path, load(path)


def parse_model(tag):
    """Split a model tag into (dataset, seed, variant), for example 'tgn_wikipedia_s0_rho0.75_lam10' -> ('wikipedia',
    0, 'rho0.75_lam10') and 'dyrep_mooc_s1' -> ('mooc', 1, 'dyrep')."""
    m = re.match(r"(tgn|dyrep)_(tgbl-\w+|\w+?)_s(\d+)(.*)", tag)
    kind, data, seed, rest = m.group(1), m.group(2), int(m.group(3)), m.group(4)
    return data, seed, rest.strip("_") or ("attn" if kind == "tgn" else kind)


def training():
    """Validation AP, best epoch and training time of each trained model, by dataset and variant."""
    groups = defaultdict(list)
    for _, run in runs_in("training"):
        data, _, variant = parse_model(run["tag"])
        groups[f"{data}|{variant}"].append(run)
    return {key: dict(val_ap=ms([r["best_val_ap"] for r in runs]), best_epoch=[r["best_epoch"] for r in runs],
                      minutes=ms([r.get("wall_sec", 0) / 60 for r in runs]), seeds=[r["seed"] for r in runs])
            for key, runs in groups.items()}


STREAM_FIELDS = ("mrr", "mrr_hist", "cost_x_normal", "top1_agree", "mem_div", "dlogit", "sec", "fallback", "journal_MB")
STRATA = ("in_transit", "not_in_transit", "hub_items", "tail_items")


def streaming():
    """Policies for late events (scripts/run_stream.py), by kind of run, dataset, variant, delay model and step size."""
    groups = defaultdict(list)
    for path, run in runs_in("stream", skip_debug=True):
        config = run["config"]
        data, _, variant = parse_model(config["model"])
        kind = "horizon" if Path(path).stem.startswith("horizon") else "main"
        if config["data"].startswith("sec"):
            kind += "_amend" if config.get("amend", 1) else "_noamend"
        groups[f"{kind}|{data}|{variant}|{config['delay']}|bq{config['bq']}"].append(run)
    out = {}
    for key, runs in groups.items():
        methods = {}
        for m in runs[0]["methods"]:
            rs = [r["methods"][m] for r in runs if m in r["methods"]]
            agg = {field: ms([r.get(field) for r in rs]) for field in STREAM_FIELDS}
            agg["dmrr_vs_exact"] = ms([r["dmrr_vs_exact_rand"][0] for r in rs if "dmrr_vs_exact_rand" in r])
            agg["dmrr_vs_exact_hist"] = ms([r["dmrr_vs_exact_hist"][0] for r in rs if "dmrr_vs_exact_hist" in r])
            agg["dmrr_rel_pct"] = ms([100 * run["methods"][m]["dmrr_vs_exact_rand"][0] / max(run["methods"]["exact"]["mrr"], 1e-9)
                                      for run in runs if m in run["methods"] and "dmrr_vs_exact_rand" in run["methods"][m]
                                      and "exact" in run["methods"]])
            strata = [r["strata"]["methods"][m] for r in runs if "strata" in r and m in r["strata"]["methods"]]
            if strata:
                agg["strata"] = {s: ms([x[s] for x in strata]) for s in STRATA}
            methods[m] = agg
        info = runs[0]["info"]
        out[key] = dict(methods=methods, seeds=[r["config"]["seed"] for r in runs], n=len(runs),
                        late_frac=ms([r["info"]["late_frac"] for r in runs]),
                        in_transit_frac=ms([r["strata"]["in_transit_frac"] for r in runs if "strata" in r]),
                        J=info["J"], test_events=info["test_events"], queries=info.get("queries"),
                        late_steps_median=ms([r["info"]["late_steps_median"] for r in runs]),
                        late_steps_p90=ms([r["info"]["late_steps_p90"] for r in runs]),
                        amendments=info.get("amendments"), wall_min=ms([r.get("wall_sec", 0) / 60 for r in runs]))
    return out


def exactness():
    """Cone sizes and speed-ups of exact repair (scripts/run_exactness.py), with one entry per result file."""
    out = {}
    for path, run in runs_in("exactness", "exactness_*.json", skip_debug=True):
        trials = run["trials"]
        share = np.array([t["recomputed"] / max(t["window_updates"], 1) for t in trials])
        cone = np.array([t["recomputed"] for t in trials])
        back = np.array([t["steps_back"] for t in trials])
        degree = np.array([t["endpoint_max_degree"] for t in trials])
        exact_sec = np.array([t["exact_sec"] for t in trials])
        replay_sec = np.array([t["replay_sec"] for t in trials])
        hub = degree >= np.quantile(degree, 0.9)
        out[Path(path).stem] = dict(summary=run["summary"], cone_frac_median=float(np.median(share)),
                                    cone_frac_p90=float(np.quantile(share, .9)), cone_zero_frac=float((cone == 0).mean()),
                                    speedup_median=float(np.median(replay_sec / np.maximum(exact_sec, 1e-9))),
                                    cone_frac_hub=float(np.median(share[hub])),
                                    cone_frac_tail=float(np.median(share[~hub])),
                                    corr_cone_back=float(np.corrcoef(cone, back)[0, 1]),
                                    corr_cone_deg=float(np.corrcoef(cone, degree)[0, 1]),
                                    **single_edit_cones(trials))
    return out


def single_edit_cones(trials):
    """Cone sizes of the single edits alone: the share that has no effect, the median and the 90th percentile among
    the edits that do, the mean, and the correlation with the age of the edit."""
    single = [t for t in trials if t.get("n_edits", 1) == 1]
    if not single:
        return {}
    share = np.array([t["recomputed"] / max(t["window_updates"], 1) for t in single])
    effective = np.array([t["changed_nodes"] > 0 for t in single])          # edits that change some memory
    back = np.array([t["steps_back"] for t in single])
    return dict(single_n=len(single), single_no_effect=float((~effective).mean()),
                single_cone_median_eff=float(np.median(share[effective])) if effective.any() else 0.0,
                single_cone_p90=float(np.quantile(share[effective], 0.9)) if effective.any() else 0.0,
                single_cone_mean=float(share.mean()),
                single_corr_age=float(np.corrcoef(back, share)[0, 1]) if share.std() > 0 else 0.0)


def deletion():
    """Deleting interactions of the test period, and the attacks on that deletion (scripts/run_deletion.py), by
    dataset and variant ('pairs' for runs whose pair seed is not the model's seed)."""
    groups = defaultdict(list)
    for _, run in runs_in("deletion", "deletion_*.json", skip_debug=True):
        data, seed, variant = parse_model(run["config"]["model"])
        groups[f"{'pairs' if run['config']['seed'] != seed else 'main'}|{data}|{variant}"].append(run)
    out = {}
    for key, runs in groups.items():
        methods = {}
        for m in runs[0]["methods"]:
            rs = [r["methods"][m] for r in runs]
            attacks = {}
            for attack in ("logit", "probe", "rank"):
                for after in ("0", "5", "20", "50"):
                    values = [r["attacks"].get(after, {}).get(attack) for r in rs]
                    if any(v is not None for v in values):
                        attacks[f"{attack}_{after}"] = ms(values)
            methods[m] = dict(attacks=attacks, cost_x_normal=ms([r["cost_x_normal"] for r in rs]),
                              mrr_after=ms([r["mrr_after"] for r in rs]), resid_cone=ms([r["resid_cone"] for r in rs]),
                              sec=ms([r["sec"] for r in rs]), logit_gap=ms([r["logit_gap_vs_exact"][0] for r in rs]),
                              logit_gap_ci=[r["logit_gap_vs_exact"] for r in rs])
        out[key] = dict(methods=methods, n=len(runs), pairs_A=[r["pairs_A"] for r in runs],
                        pairs_B=[r["pairs_B"] for r in runs], deleted_events=[r["deleted_events"] for r in runs],
                        cone_nodes=ms([r["cone_nodes"] for r in runs]), endpoints=ms([r["endpoints"] for r in runs]),
                        candidates=[r["candidates"] for r in runs])
    return out


def contraction():
    """Contraction of the memory update and the certificates of eps-repair (scripts/run_contraction.py)."""
    groups = defaultdict(list)
    for _, run in runs_in("contraction", "contraction_*.json"):
        data, _, variant = parse_model(run["config"]["model"])
        groups[f"{data}|{variant}"].append(run)
    out = {}
    for key, runs in groups.items():
        jacobians = [r["jacobian"] for r in runs]
        certificate, rigorous, certified_repair = {}, {}, {}
        for eps in ("0.01", "0.05", "0.2"):
            cs = [r["certificate"][eps] for r in runs if eps in r["certificate"]]
            certificate[eps] = dict(holds=ms([c["frac_bound_holds"] for c in cs]),
                                    ratio=ms([c["median_bound_over_err"] for c in cs]),
                                    ratio_p90=ms([c.get("p90_bound_over_err") for c in cs]),
                                    max_err=ms([c["max_err"] for c in cs]))
        for eps in ("0.01", "0.05", "0.2"):
            rr = [x for x in (r["certificate"][eps].get("rigorous") for r in runs if eps in r["certificate"]) if x]
            if rr:
                rigorous[eps] = dict(holds=ms([x["frac_holds"] for x in rr]),
                                     global_holds=ms([x["frac_global_holds"] for x in rr]),
                                     ratio=ms([x["median_bound_over_err"] for x in rr]),
                                     global_ratio=ms([x["median_global_over_err"] for x in rr]),
                                     cell_rho=ms([x["cell_rho"] for x in rr]))
        for delta in ("0.005", "0.02", "0.05"):
            xs = [x for x in (r.get("certified_repair", {}).get(delta) for r in runs) if x]
            if xs:
                certified_repair[delta] = dict(holds=ms([x["frac_holds"] for x in xs]),
                                               max_err=max(x["max_err"] for x in xs),
                                               cost=ms([x["cost_vs_exact"] for x in xs]),
                                               eps_cost=ms([x["eps_cost_vs_exact"] for x in xs]))
        out[key] = dict(certified_repair=certified_repair, rigorous=rigorous, n=len(runs),
                        updates=[j["updates"] for j in jacobians], certified=ms([j["certified_frac"] for j in jacobians]),
                        J_own=ms([j["J_own"]["median"] for j in jacobians]),
                        J_partner=ms([j["J_partner"]["median"] for j in jacobians]),
                        sum_median=ms([j["sum"]["median"] for j in jacobians]),
                        sum_max=ms([j["sum"]["max"] for j in jacobians]),
                        sum_p99=ms([j["sum"]["p99"] for j in jacobians]),
                        val_ap=ms([r["model_meta"]["val_ap"] for r in runs]), certificate=certificate)
    return out


def attack_table(runs, methods, fields, keys):
    """Runs of the likelihood-ratio attack as {method: {'<field>_<key>': ms over the runs, 'raw_logit_auc': ms}}."""
    out = {}
    for m in methods:
        rs = [r["methods"][m] for r in runs if m in r["methods"]]
        out[m] = {f"{f}_{k}": ms([r[f][k] for r in rs]) for f in fields for k in keys}
        out[m]["raw_logit_auc"] = ms([r["raw_logit_auc"] for r in rs])
    return out


def lira():
    """Likelihood-ratio membership attacks (scripts/run_lira.py), by dataset and model variant."""
    groups = defaultdict(list)
    for _, run in runs_in("lira", "lira_*.json"):
        data, _, variant = parse_model(run["config"]["model"])
        groups[f"{data}|{variant}"].append(run)
    out = {}
    for key, runs in groups.items():
        out[key] = dict(n=len(runs), seeds=[r["config"]["seed"] for r in runs], shadows=runs[0]["config"]["shadows"],
                        pairs=ms([r["pairs_A"] for r in runs]),
                        methods=attack_table(runs, runs[0]["methods"], ("logit", "cosine"),
                                             ("auc", "tpr1", "tpr5", "auc_offline")),
                        tested_frac=ms([r["tested"] / max(r["pairs_A"] + r["pairs_B"], 1) for r in runs if "tested" in r]))
    return out


def lira_bexact():
    """The attack rows of exact repair once more, with plain exact repair and with bit-exact (batch_exact) repair,
    which matches never having seen the events bit for bit even in float32 (scripts/jobs/ext_jobs17.txt), by dataset
    and K."""
    groups = defaultdict(list)
    for _, run in runs_in("lira_bexact", "lira_*.json"):
        data, _, variant = parse_model(run["config"]["model"])
        groups[f"{data}|{variant}|K{run['config'].get('K', 1000)}"].append(run)
    out = {}
    for key, runs in groups.items():
        methods = attack_table(runs, ("exact", "bexact"), ("logit", "cosine"), ("auc", "tpr1"))
        for m in ("exact", "bexact"):
            methods[m]["recomputed"] = ms([r["repair_cost"][m]["recomputed"] for r in runs if m in r.get("repair_cost", {})])
        out[key] = dict(n=len(runs), seeds=[r["config"]["seed"] for r in runs], shadows=runs[0]["config"]["shadows"],
                        K=runs[0]["config"].get("K", 1000), methods=methods)
    return out


def test_ap():
    """Test AP under the deployment protocol (scripts/eval_test_ap.py: the memory rebuilt from the history with the
    final weights, no updates of the weights, one random negative per positive), by dataset and model variant,
    together with the validation AP recomputed in the same way and the one logged during training."""
    groups = defaultdict(list)
    for _, run in runs_in("test_ap"):
        if re.match(r"(tgn|dyrep)_", run["model"]):
            data, _, variant = parse_model(run["model"])
            groups[f"{data}|{variant}"].append(run)
    return {key: dict(n=len(runs), seeds=[parse_model(r["model"])[1] for r in runs], test_ap=ms([r["test_ap"] for r in runs]),
                      val_ap_deploy=ms([r["val_ap_recomputed"] for r in runs]),
                      val_ap_train=ms([r.get("val_ap") for r in runs]))
            for key, runs in groups.items()}


def know_tag(config):
    """Variant tag of a run of run_lira.py: a weaker attacker (know), a later attack (after) or fewer pairs (K)."""
    parts = (f"know{config.get('know', 1):g}" if config.get("know", 1) < 1 else "",
             f"after{config['after']}" if config.get("after", 0) else "",
             f"K{config['K']}" if config.get("K", 1000) != 1000 else "")
    return "|".join(p for p in parts if p)


def lira_know():
    """Variants of run_lira.py (--know f for a weaker attacker, --after k for an attack k steps after the request,
    --K for fewer candidate pairs), by dataset, model variant and variant tag."""
    groups = defaultdict(list)
    for _, run in runs_in("lira_know", "lira_*.json"):
        data, _, variant = parse_model(run["config"]["model"])
        groups[f"{data}|{variant}|{know_tag(run['config'])}"].append(run)
    out = {}
    for key, runs in groups.items():
        config = runs[0]["config"]
        out[key] = dict(n=len(runs), seeds=[r["config"]["seed"] for r in runs], know=config.get("know", 1),
                        after=config.get("after", 0), K=config.get("K", 1000),
                        methods=attack_table(runs, runs[0]["methods"], ("logit", "cosine"), ("auc", "tpr1", "auc_offline")))
    return out


def train_deletion():
    """Deleting events of the training period (scripts/run_train_deletion.py), by dataset; variants are kept
    separate."""
    groups = defaultdict(list)
    for _, run in runs_in("train_deletion"):
        config = run["config"]
        groups[config["data"] + ("|recent" if config.get("recent") else "") + ("|nemb" if config.get("node_emb") else "")
               ].append(run)
    out = {}
    for data, runs in groups.items():
        methods = {m: {k: ms([r["methods"][m][k] for r in runs]) for k in ("logit", "rank", "probe", "mrr")}
                   for m in runs[0]["methods"]}
        repairs = [r["memory_repair"] for r in runs]
        out[data] = dict(n=len(runs), seeds=[r["config"]["seed"] for r in runs], pairs=ms([r["pairs_A"] for r in runs]),
                         events=ms([r["events_A"] for r in runs]), methods=methods,
                         train_minutes={k: ms([r["train_minutes"][k] for r in runs]) for k in runs[0]["train_minutes"]},
                         repair_frac=ms([x["recomputed"] / max(x["history_updates"], 1) for x in repairs]),
                         repair_sec=ms([x["sec"] for x in repairs]),
                         max_abs_vs_rebuild=max(x["max_abs_vs_rebuild"] for x in repairs),
                         single_cone_frac=ms([x["single_pair"]["cone_frac_median"] for x in repairs]),
                         single_sec=ms([x["single_pair"]["sec_median"] for x in repairs]))
    return out


INFLUENCE_KEYS = ("share_outside_list", "share_memory_channel", "spearman_att_vs_influence_median",
                  "top1_attention_is_top1_influence", "top1_influence_inside_list", "same_item_mean_abs",
                  "other_item_mean_abs")


def influence():
    """Exact counterfactual influence compared with attention (scripts/run_influence.py), by dataset."""
    groups = defaultdict(list)
    for path in sorted(glob.glob(str(R / "influence" / "influence_*.json"))):
        if not path.endswith("_records.json"):                      # analyze_influence.py handles the per-event records
            run = load(path)
            groups[parse_model(run["config"]["model"])[0]].append(run["summary"])
    return {data: dict(n=len(rs), **{k: ms([r[k] for r in rs]) for k in INFLUENCE_KEYS},
                       queries=ms([r["queries"] for r in rs]),
                       by_rank=np.mean([r["mean_abs_influence_by_rank"] for r in rs], 0).tolist(),
                       mem_by_rank=np.mean([r["mean_abs_mem_by_rank"] for r in rs], 0).tolist(),
                       list_by_rank=np.mean([r["mean_abs_list_by_rank"] for r in rs], 0).tolist())
            for data, rs in groups.items()}


def dyrep():
    """The memory in the style of DyRep (scripts/run_dyrep.py), by dataset."""
    groups = defaultdict(list)
    for _, run in runs_in("dyrep", "dyrep_*.json"):
        groups[run["config"]["data"]].append(run)
    out = {}
    for data, runs in groups.items():
        first = runs[0]["deletion"]["methods"]
        deletion_methods = {m: {k: ms([r["deletion"]["methods"][m].get(k) for r in runs]) for k in first[m]} for m in first}
        exact = [r["exactness"] for r in runs]
        out[data] = dict(n=len(runs), val_ap=ms([r["val_ap"] for r in runs]), mrr=ms([r["mrr"] for r in runs]),
                         cone_frac_median=ms([x["cone_frac_median"] for x in exact]),
                         cone_frac_mean=ms([x["cone_frac_mean"] for x in exact]),
                         cone_zero_frac=ms([x["cone_zero_frac"] for x in exact]),
                         speedup=ms([x["speedup_median"] for x in exact]),
                         max_abs_diff=max(x["max_abs_diff"] for x in exact), deletion=deletion_methods)
    return out


def main():
    """Write results/summary.json and print how many groups each experiment has."""
    summary = dict(training=training(), streaming=streaming(), exactness=exactness(), deletion=deletion(),
                   contraction=contraction(), lira=lira(), lira_know=lira_know(), lira_bexact=lira_bexact(),
                   test_ap=test_ap(), train_deletion=train_deletion(), influence=influence(), dyrep=dyrep())
    with open(R / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(" | ".join(f"{k}: {len(v)}" for k, v in summary.items()))


if __name__ == "__main__":
    main()
