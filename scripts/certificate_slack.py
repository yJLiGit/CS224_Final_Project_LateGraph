"""How loose is the lazy-deletion certificate? The sensitivity it actually reaches in a trained noisy memory.

  python scripts/certificate_slack.py --model tgn_wikipedia_s0_ssm0.9c0.8n0.2 --deletions 30

Takes random deletions of certify_wait.py for which lazy deletion is not exact at the request (gap 10) and simulates
the two streams of the certificate's coupling with coupled noise (one draw per node and step, shared wherever the
update exists in both), starting from the memory before the step of the deleted event (the trained model with its
cell and time encoding; the noise is drawn outside the cell). At the request, after lazy deletion has recomputed the
idle endpoints, the actual L2 distance Delta between all memories is what the shift of the coupling has to cover, and
the certificate bounds it by 2 sqrt(d W). The script reports Delta / (2 sqrt(d W)) and the realised mu = Delta /
sigma against the target, writing results/certify_wait/slack_<model>.json. The noise of the history comes from
torch's global generator, which PyTorch seeds anew in every process, so without --seed the realised distances change
slightly between runs (the certified bound does not).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lategraph import paths                                                   # noqa: E402
from lategraph.certify import affected_by_deletion, gdp_mu_for, last_choice, lazy_deletion_bounds  # noqa: E402
from lategraph.data import load                                               # noqa: E402
from lategraph.model import load_checkpoint                                   # noqa: E402
from cone_sweep import steps_of                                               # noqa: E402


@torch.no_grad()
def step(model, m, lu, S, events, noise):
    """One step of last-message updates applied in place to (m, lu); noise(n) supplies the draws for the updated
    nodes n."""
    if not events.size:
        return
    nodes, other, chosen = map(torch.from_numpy, last_choice(S.src.numpy(), S.dst.numpy(), S.t.numpy(), events))
    time_features = model.memory.time_enc((S.t[chosen] - lu[nodes]).to(m.dtype))
    inputs = torch.cat([m[nodes], m[other], S.msg[chosen].to(m.dtype), time_features], 1)
    m[nodes] = model.memory.gru(inputs, m[nodes]) + model.memory.gru.noise * noise(nodes)
    lu[nodes] = S.t[chosen].to(lu.dtype)


@torch.no_grad()
def history_memory(model, S):
    """Memory after the history, built with the cell's own noise in batches of 200."""
    cell, memory = model.memory.gru, model.memory
    memory.reset_state()
    for lo in range(0, S.test0, 200):
        cell.noise_on = True
        events = torch.arange(lo, min(lo + 200, S.test0))
        memory.update_state(S.src[events], S.dst[events], S.t[events], S.msg[events])
    cell.noise_on = False
    return memory.memory.clone().double(), memory.last_update.clone()


@torch.no_grad()
def realised(model, S, steps, m0, lu0, d, k0, e, gap, affected):
    """Actual distance between all memories at the request, lazy against exact deletion, under the coupling."""
    m, lu = m0.clone(), lu0.clone()
    shared = torch.Generator().manual_seed(1)
    for k in range(k0):                                                 # common prefix (any noise works)
        step(model, m, lu, S, steps[k], lambda n: torch.randn(n.numel(), d, generator=shared, dtype=m.dtype))
    worlds = {"L": (m.clone(), lu.clone()), "E": (m.clone(), lu.clone())}
    updated = set()
    for k in range(k0, k0 + gap + 1):
        Z = torch.randn(S.num_nodes, d, generator=torch.Generator().manual_seed(10_000 + k), dtype=m.dtype)
        for world, (mw, lw) in worlds.items():
            events = steps[k] if (world == "L" or k != k0) else steps[k][steps[k] != e]
            step(model, mw, lw, S, events, lambda n: Z[n])
        if k > k0:
            updated |= set(S.src[steps[k]].tolist()) | set(S.dst[steps[k]].tolist())
    (m_lazy, lu_lazy), (m_exact, lu_exact) = worlds["L"], worlds["E"]
    for x in affected.tolist():                                         # lazy deletion: redo idle endpoints exactly
        if x not in updated:
            m_lazy[x], lu_lazy[x] = m_exact[x], lu_exact[x]
    return float((m_lazy - m_exact).norm())


@torch.no_grad()
def main():
    """Run the coupled simulation for the chosen deletions and save the record."""
    parser = argparse.ArgumentParser(description="The realised sensitivity of lazy deletion against its certificate.")
    parser.add_argument("--model", default="tgn_wikipedia_s0_ssm0.9c0.8n0.2")
    parser.add_argument("--deletions", type=int, default=30)
    parser.add_argument("--gap", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=None, help="seed torch's global generator (reproducible runs)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    data = args.model.split("_")[1]
    S = load(data)
    model = load_checkpoint(paths.CKPT / f"{args.model}.pt")
    model.eval()
    cell = model.memory.gru
    sigma, rho, d = cell.noise, float(cell.rho()), model.cfg.memory_dim
    cell.noise_on = False
    m0, lu0 = history_memory(model, S)
    model = model.double()
    S.msg = S.msg.double()
    steps = steps_of(S, 200, 100000)
    record = json.load(open(paths.RESULTS / "certify_wait" / f"certify_{data}.json"))
    choice = [last_choice(S.src.numpy(), S.dst.numpy(), S.t.numpy(), events) if events.size else (np.empty(0, int),) * 3
              for events in steps]
    w_star = (gdp_mu_for(1.0, 1e-5) * sigma) ** 2 / (4 * d)
    rows, rng = [], np.random.default_rng(0)
    candidates = [r for r in record["rows"] if not r["endpoint_idle_at_gap"][str(args.gap)] and r["affected0"] > 0]
    for r in [candidates[i] for i in rng.permutation(len(candidates))[:args.deletions]]:
        k0, e = r["step"], r["event"]
        affected = affected_by_deletion(S.src.numpy(), S.dst.numpy(), S.t.numpy(), steps[k0], e)
        W = lazy_deletion_bounds(choice, k0, affected, S.num_nodes, rho, args.gap, 0)[0]
        delta = realised(model, S, steps, m0, lu0, d, k0, e, args.gap, affected)
        certified = 2 * math.sqrt(d * W)
        rows.append(dict(step=k0, event=e, W=W, delta=delta, certified=certified,
                         ratio=delta / certified if certified > 0 else None, mu_realised=delta / sigma,
                         mu_certified=certified / sigma))
        print(f"k0 {k0}: Delta {delta:.4f}, certified {certified:.4f} (ratio "
              f"{delta / certified if certified else float('nan'):.3f}), realised mu {delta / sigma:.2f}", flush=True)
    ratios = [x["ratio"] for x in rows if x["ratio"] is not None]
    out = dict(model=args.model, rho=rho, sigma=sigma, d=d, gap=args.gap, mu_star=gdp_mu_for(1.0, 1e-5), w_star=w_star,
               rows=rows, ratio_median=float(np.median(ratios)), ratio_max=float(np.max(ratios)),
               mu_realised_median=float(np.median([x["mu_realised"] for x in rows])),
               mu_realised_min=float(np.min([x["mu_realised"] for x in rows])))
    json.dump(out, open(paths.RESULTS / "certify_wait" / f"slack_{args.model}.json", "w"), indent=1)
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
