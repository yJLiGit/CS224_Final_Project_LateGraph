"""How strongly the memory update contracts, and the error bound of eps-repair.

For the update F(s_n, s_o) = GRU([s_n || s_o || x_e || phi(t_e - tau_n)], s_n) the script computes the exact Jacobians
J_own = dF/ds_n and J_partner = dF/ds_o (torch.func.jacrev with vmap) for EVERY update of the test stream processed in
order, together with their spectral norms. An update counts as "certified" when a = ||J_own||_2 + ||J_partner||_2 < 1,
that is, when it contracts locally.

It then tests the bound itself: for random deletions repaired with eps-repair, the worst memory error E = max_n ||s_eps
- s_exact|| should satisfy E <= r / (1 - rho), where r is the largest change that eps-repair skipped and rho the largest
a measured on the repaired updates (local norms of the Jacobian, so a first-order bound). For a cell that contracts by
construction (a constant rho) the propagated bound is rigorous, and delta-certified repair keeps every memory within
delta.

  python scripts/run_contraction.py --data wikipedia --model tgn_wikipedia_s0_rho0.75_lam10

Writes results/contraction/contraction_<model>.json and the norms of each update (_norms.npz).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import jacrev, vmap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                                       # noqa: E402
from lategraph.data import BatchGrid, load                        # noqa: E402
from lategraph.memory import EventTable, RetroactiveTGNMemory     # noqa: E402
from lategraph.model import load_checkpoint                       # noqa: E402


def jac_norms(mem: RetroactiveTGNMemory, nodes, other, eid):
    """Spectral norms of dF/ds_own and dF/ds_partner for every (node, partner, event), at the current memory."""
    events = mem.events
    s, p = mem.memory[nodes], mem.memory[other]
    dt = (events.t[eid] - mem.last_update[nodes]).clamp(min=0)
    phi, x = mem.time_enc(dt.to(s.dtype)), events.msg[eid].to(s.dtype)
    gru = mem.gru

    def update(s_i, p_i, x_i, phi_i):
        """F of a single update."""
        return gru(torch.cat([s_i, p_i, x_i, phi_i]).view(1, -1), s_i.view(1, -1)).view(-1)

    J_own, J_partner = vmap(jacrev(update, argnums=(0, 1)))(s, p, x, phi)
    return torch.linalg.matrix_norm(J_own, ord=2), torch.linalg.matrix_norm(J_partner, ord=2)


class FirstOrderBound:
    """Online first-order error bound of eps-repair: a value b_n per node, propagated through each update of the
    window as b_n <- ||J_own|| b_n + ||J_partner|| b_o + (the skipped change, wherever eps-repair kept the old
    value). It is a repair hook, and the Jacobians are evaluated at the memory of ``work`` during the repair."""

    def __init__(self, work, num_nodes):
        self.work, self.b, self.local_rho = work, torch.zeros(num_nodes), 0.0

    def __call__(self, k, nodes, other, eid, skipped, skip_diff, mem_, lu_):
        reached = (self.b[nodes] > 0) | (self.b[other] > 0)
        new_b = skip_diff.clone()
        if bool(reached.any()):
            index = reached.nonzero().view(-1)
            own, partner = (n.detach() for n in jac_norms(self.work, nodes[index], other[index], eid[index]))
            self.local_rho = max(self.local_rho, float((own + partner).max()))
            new_b[index] += own * self.b[nodes[index]] + partner * self.b[other[index]]
        self.b[nodes] = new_b


class RigorousBound:
    """For a memory update that contracts by construction (a constant rho in the cell's norm), the bound evolves as
    b_n <- rho * max(b_n, b_o) + (the change skipped at n) over EVERY update of the window, copied ones included. By
    induction, ||s_eps,n - s_exact,n|| <= b_n holds at all times in the norm the cell contracts in (the inf-norm, or
    the largest L2 norm of a head), whatever the input. (The skipped change is measured in L2, which bounds both
    norms.)"""

    def __init__(self, rho, num_nodes):
        self.rho, self.b = rho, torch.zeros(num_nodes)

    def __call__(self, k, nodes, other, eid, skipped, skip_diff, mem_, lu_):
        self.b[nodes] = self.rho * torch.maximum(self.b[nodes], self.b[other]) + skip_diff


def parse_args():
    """Parse the command line."""
    p = argparse.ArgumentParser(description="Contraction of the memory update and the error bound of eps-repair.")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--bq", type=int, default=200)
    p.add_argument("--trials", type=int, default=200)
    p.add_argument("--steps", type=int, default=60, help="window for the certificate experiment")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=3)
    return p.parse_args()


def quantiles(v):
    """Median, 90th and 99th percentiles, and maximum."""
    return dict(median=float(np.median(v)), p90=float(np.quantile(v, .9)), p99=float(np.quantile(v, .99)), max=float(v.max()))


def jacobians(model, table, S, test, step, J):
    """(a) Jacobian norms of every update of the test stream processed in order."""
    memory = RetroactiveTGNMemory.from_trained(model.memory, table)
    memory.warmup(0, S.test0)
    own_all, partner_all = [], []
    for k in range(J):
        events = test[step[test] == k]
        if events.numel():
            own, partner = jac_norms(memory, *memory.choose(events))
            own_all.append(own.detach())
            partner_all.append(partner.detach())
        memory.advance(events, journal=False)
    return torch.cat(own_all).numpy(), torch.cat(partner_all).numpy()


def eps_bounds(work, base, window, trials, rng, a_max, cell_rho, cell_norm, num_nodes):
    """(b) Random deletions repaired with eps-repair, compared with exact repair: does the bound hold, and how tight
    is it?"""
    certificate = {}
    for eps in (0.01, 0.05, 0.2):
        rows = []
        for _ in range(trials):
            deleted = torch.from_numpy(rng.choice(window, size=int(rng.integers(1, 6)), replace=False)).long()
            work.copy_state_from(base)
            work.edit(delete=deleted)
            work.repair("exact")
            exact = work.memory.clone()
            first_order = FirstOrderBound(work, num_nodes)
            rigorous = RigorousBound(cell_rho, num_nodes) if cell_rho is not None else None
            work.copy_state_from(base)
            work.edit(delete=deleted)
            hooks = [first_order] + ([rigorous] if rigorous else [])
            stats = work.repair("eps", eps=eps, hook=(lambda *a: [h(*a) for h in hooks]) if rigorous else first_order)
            error = (work.memory - exact).norm(dim=1)
            row = dict(err=float(error.max()), bound=float(first_order.b.max()), r=stats.max_skipped_change,
                       local_rho=first_order.local_rho, holds=bool((error <= first_order.b + 1e-4).all()),
                       skipped=stats.skipped, recomputed=stats.recomputed)
            if rigorous is not None:
                error_cell = cell_norm(work.memory - exact)
                row.update(err_inf=float(error_cell.max()), bound_rig=float(rigorous.b.max()),
                           holds_rig=bool((error_cell <= rigorous.b + 1e-5).all()),
                           holds_global=bool(float(error_cell.max()) <= stats.max_skipped_change / (1 - cell_rho) + 1e-5),
                           global_bound=stats.max_skipped_change / (1 - cell_rho))
            rows.append(row)
        errors, bounds = np.array([x["err"] for x in rows]), np.array([x["bound"] for x in rows])
        nonzero = errors > 1e-7
        certificate[str(eps)] = c = dict(
            trials=len(rows), max_err=float(errors.max()), median_err=float(np.median(errors)),
            frac_bound_holds=float(np.mean([x["holds"] for x in rows])),
            median_bound_over_err=float(np.median(bounds[nonzero] / errors[nonzero])) if nonzero.any() else None,
            p90_bound_over_err=float(np.quantile(bounds[nonzero] / errors[nonzero], 0.9)) if nonzero.any() else None,
            max_local_rho=float(max(x["local_rho"] for x in rows)), global_bound_valid=bool(a_max < 1),
            rho_max_all_updates=a_max, skipped_frac=float(np.mean([x["skipped"] / max(x["recomputed"], 1) for x in rows])))
        if cell_rho is not None:
            error_cell, bound_rig = np.array([x["err_inf"] for x in rows]), np.array([x["bound_rig"] for x in rows])
            global_bound, nonzero_cell = np.array([x["global_bound"] for x in rows]), error_cell > 1e-7
            c["rigorous"] = rg = dict(
                cell_rho=cell_rho, frac_holds=float(np.mean([x["holds_rig"] for x in rows])),
                frac_global_holds=float(np.mean([x["holds_global"] for x in rows])),
                median_bound_over_err=float(np.median(bound_rig[nonzero_cell] / error_cell[nonzero_cell])) if nonzero_cell.any() else None,
                median_global_over_err=float(np.median(global_bound[nonzero_cell] / error_cell[nonzero_cell])) if nonzero_cell.any() else None,
                max_err_inf=float(error_cell.max()))
            print(f"  eps {eps}: rigorous bound (rho {cell_rho:.3f}) holds in {rg['frac_holds'] * 100:.0f}% of trials, global "
                  f"r/(1-rho) in {rg['frac_global_holds'] * 100:.0f}%; median bound/error {rg['median_bound_over_err'] or float('nan'):.1f}x "
                  f"(global {rg['median_global_over_err'] or float('nan'):.1f}x)", flush=True)
        print(f"  eps {eps}: max err {c['max_err']:.4f}; first-order bound holds in {c['frac_bound_holds'] * 100:.0f}% of trials, "
              f"median bound/error {c['median_bound_over_err'] or float('nan'):.1f}x; global r/(1-rho) "
              + ("valid" if a_max < 1 else f"vacuous (rho_max {a_max:.2f})"), flush=True)
    return certificate


def certified_repair(work, base, window, trials, rng, cell_rho, cell_norm):
    """(c) Delta-certified repair (contractive memories only), which skips a change only as long as the proven bound
    stays below delta: its error, and its work relative to exact repair and to eps-repair."""
    certified = {}
    for delta in (0.005, 0.02, 0.05):
        rows = []
        for _ in range(trials):
            deleted = torch.from_numpy(rng.choice(window, size=int(rng.integers(1, 6)), replace=False)).long()
            work.copy_state_from(base)
            work.edit(delete=deleted)
            exact_stats = work.repair("exact")
            exact = work.memory.clone()
            work.copy_state_from(base)
            work.edit(delete=deleted)
            eps_stats = work.repair("eps", eps=0.2)
            work.copy_state_from(base)
            work.edit(delete=deleted)
            stats = work.repair("cert", eps=0.2, delta=delta, rho=cell_rho)
            error = float(cell_norm(work.memory - exact).max())
            rows.append(dict(err=error, bound=stats.extra["max_bound"], rec=stats.recomputed, rec_eps=eps_stats.recomputed,
                             rec_exact=exact_stats.recomputed, skipped=stats.skipped, holds=error <= delta + 1e-6))
        exact_total = max(sum(x["rec_exact"] for x in rows), 1)       # total work as a fraction of exact repair's
        certified[str(delta)] = c = dict(trials=len(rows), frac_holds=float(np.mean([x["holds"] for x in rows])),
                                         max_err=float(max(x["err"] for x in rows)),
                                         cost_vs_exact=sum(x["rec"] for x in rows) / exact_total,
                                         eps_cost_vs_exact=sum(x["rec_eps"] for x in rows) / exact_total,
                                         empty_cone_trials=int(sum(x["rec_exact"] == 0 for x in rows)),
                                         max_bound=float(max(x["bound"] for x in rows)))
        print(f"  delta {delta}: error <= delta in {c['frac_holds'] * 100:.0f}% (max {c['max_err']:.4f}); cost "
              f"{c['cost_vs_exact']:.2f}x of exact repair (plain eps-repair {c['eps_cost_vs_exact']:.2f}x)", flush=True)
    return certified


def main():
    """Run all three parts and write the record."""
    args = parse_args()
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    started = time.time()
    S = load(args.data)
    model = load_checkpoint(paths.CKPT / f"{args.model}.pt")
    grid = BatchGrid(S.t, S.test0, args.bq)
    step = torch.full((S.num_events,), -1, dtype=torch.long)
    test = torch.arange(S.test0, S.num_events)
    step[test] = grid.step_of_time(S.t[test])
    table = EventTable(S.src, S.dst, S.t, S.msg, step)
    own, partner = jacobians(model, table, S, test, step, grid.J)
    a = own + partner
    jac = dict(updates=int(len(a)), J_own=quantiles(own), J_partner=quantiles(partner), sum=quantiles(a),
               certified_frac=float((a < 1).mean()))
    print(f"[{time.time() - started:.0f}s] {args.model}: {len(a)} updates; median ||J_own|| {jac['J_own']['median']:.3f}, "
          f"||J_p|| {jac['J_partner']['median']:.3f}; certified (sum < 1): {jac['certified_frac'] * 100:.1f}%", flush=True)
    W = min(args.steps, grid.J)
    base = RetroactiveTGNMemory.from_trained(model.memory, table)
    base.warmup(0, S.test0)
    for k in range(W):
        base.advance(test[step[test] == k])
    window = test[step[test] < W].numpy()
    work = RetroactiveTGNMemory.from_trained(model.memory, table)
    cell_rho = model.memory.gru.rho() if hasattr(model.memory.gru, "rho") else None
    cell_norm = getattr(model.memory.gru, "norm", lambda x: x.abs().amax(-1))   # norm in which the cell contracts
    certificate = eps_bounds(work, base, window, args.trials, rng, float(a.max()), cell_rho, cell_norm, S.num_nodes)
    certified = certified_repair(work, base, window, args.trials, rng, cell_rho, cell_norm) if cell_rho is not None else {}
    out = dict(config=vars(args), jacobian=jac, certificate=certificate, certified_repair=certified,
               wall_sec=time.time() - started,
               model_meta=dict(val_ap=model.meta.get("best_val_ap"), lam=model.meta.get("lam"), rho=model.meta.get("rho"),
                               cell_rho=cell_rho, updater=model.cfg.updater))
    folder = paths.RESULTS / "contraction"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"contraction_{args.model}.json", "w") as f:
        json.dump(out, f, indent=1)
    np.savez_compressed(folder / f"contraction_{args.model}_norms.npz", J_own=own.astype(np.float32),
                        J_partner=partner.astype(np.float32))
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
