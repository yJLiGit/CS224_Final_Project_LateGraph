"""TGN training as in PyG's ``examples/tgn.py``: batches of 200 events, Adam with a learning rate of 1e-4, and one
random negative destination for every positive event.

An optional "repairable memory" penalty from our proposal can be added,

    L = L_link + lam * E_e[(||dF/ds_u||_2 + ||dF/ds_v||_2 - rho)_+^2],

with ``F(s_u, s_v) = GRU([s_u || s_v || x_e || phi(t_e - tau_u)], s_u)`` the memory update. Both spectral norms are
estimated by power iteration, using finite-difference Jacobian-vector products on 64 events sampled per batch.
"""
import json
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch_geometric.nn.models.tgn import LastNeighborLoader

from .data import EventStream
from .model import TGN, TGNConfig, save_checkpoint

VALIDATION_SEED = 12345                      # one fixed set of validation negatives for all epochs


def time_gap_stats(E, hi: int):
    """Mean and standard deviation, in seconds, of the gap between consecutive events of a node, over the events
    ``[0, hi)``."""
    node = torch.cat([E.src[:hi], E.dst[:hi]]).numpy()
    t = torch.cat([E.t[:hi], E.t[:hi]]).numpy().astype(np.float64)
    order = np.lexsort((t, node))
    node, t = node[order], t[order]
    gaps = np.diff(t)[node[1:] == node[:-1]]
    return float(gaps.mean()), float(gaps.std())


def fixed_batches(lo: int, hi: int, size: int):
    """``(start, end)`` of consecutive batches of ``size`` events that cover ``[lo, hi)``, like PyG's TGN training
    loop."""
    return [(begin, min(begin + size, hi)) for begin in range(lo, hi, size)]


def contraction_penalty(memory, src, dst, t, msg, rho: float, n_sample=64, iters=3, h=1e-2):
    """Repairable-memory penalty of one batch. Returns ``(penalty before multiplying by lam, median of a)``, where
    ``a = ||J_own|| + ||J_partner||`` over ``n_sample`` sampled updates, and each norm comes from ``iters`` power
    iterations using finite differences with step ``h``."""
    pick = torch.randperm(src.numel())[:n_sample]
    nodes, partners = torch.cat([src[pick], dst[pick]]), torch.cat([dst[pick], src[pick]])
    features, times = torch.cat([msg[pick], msg[pick]]), torch.cat([t[pick], t[pick]])
    s0, p0 = memory.memory[nodes].detach(), memory.memory[partners].detach()
    phi = memory.time_enc((times - memory.last_update[nodes]).clamp(min=0).to(s0.dtype))

    def update(s, p):
        """The memory update seen as a function of the node's memory and the partner's memory, with the event inputs
        fixed."""
        return memory.gru(torch.cat([s, p, features, phi], -1), s)

    base = update(s0, p0)
    norms = []
    for wrt in (0, 1):                                         # index 0: the node's own memory; 1: the partner's
        v = torch.randn_like(s0)
        v = v / v.norm(dim=1, keepdim=True)
        nudged = (lambda d: update(s0 + h * d, p0)) if wrt == 0 else (lambda d: update(s0, p0 + h * d))
        for _ in range(iters):                                 # power iteration on J^T J, without a graph through v
            with torch.no_grad():
                jv = (nudged(v) - base.detach()) / h
            s, p = s0.clone().requires_grad_(True), p0.clone().requires_grad_(True)
            v = torch.autograd.grad((update(s, p) * jv).sum(), (s, p))[wrt].detach()
            v = v / (v.norm(dim=1, keepdim=True) + 1e-12)
        norms.append(((nudged(v) - base) / h).norm(dim=1))     # gradients reach the updater's weights
    a = norms[0] + norms[1]
    return torch.relu(a - rho).pow(2).mean(), float(a.detach().median())


def train_tgn(stream: EventStream, cfg: TGNConfig = TGNConfig(), epochs=15, seed=0, lam=0.0, rho=0.9,
              batch_size=200, train_batches=None, val_batches=None, lr=1e-4, threads=4, ckpt_path=None, log=print,
              meta=None, init_state=None, freeze_memory=False, time_budget=None, patience=None, select_rebuilt=False):
    """Train on the events ``[0, val0)`` and keep the epoch whose validation AP on ``[val0, test0)`` is best.

    - ``init_state``: start from these weights (fine-tuning) rather than from a fresh initialisation.
    - ``time_budget`` (seconds; None for no limit): run up to ``epochs`` epochs, but begin another one only if it should
      finish within the budget, assuming it takes as long as the previous one; at least one epoch always runs.
    - ``patience`` (None for no early stopping): stop after this many epochs without a better validation AP.
    - ``select_rebuilt``: pick the epoch by the validation AP of the memory rebuilt from the history with that epoch's
      weights (what a deployment that rebuilds its memory would see) instead of the memory carried over from training;
      both numbers are logged.
    - ``freeze_memory``: train only the embedding and the link predictor, on memories as they are actually used. PyG's
      ``TGNMemory`` then stays in eval mode, so each batch updates the memory at once (as in validation, testing and
      rebuilding), instead of train mode's lazy updates (a node's message is applied when the node next appears).

    If ``ckpt_path`` is given, the checkpoint and a JSON copy of its record are written there. Returns ``(model,
    info)``."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    E = stream
    if cfg.emb == "proj" and cfg.proj_std == 1.0:              # JODIE: the time since the last update, standardised
        cfg.proj_mean, cfg.proj_std = time_gap_stats(E, E.val0)
    model = TGN(E.num_nodes, E.msg_dim, cfg)
    if init_state is not None:
        model.load_state_dict(init_state)
    memory, link_pred = model.memory, model.link_pred
    neighbor_loader = LastNeighborLoader(E.num_nodes, size=cfg.n_neighbors)
    # with freeze_memory the memory updater and its messages keep their weights, so each epoch's memory trajectory
    # is the one these weights rebuild from the history
    trainable = [p for name, p in model.named_parameters() if not (freeze_memory and name.startswith("memory."))]
    optimizer = torch.optim.Adam(trainable, lr=lr)
    bce = torch.nn.BCEWithLogitsLoss()
    local = torch.empty(E.num_nodes, dtype=torch.long)
    train_batches = train_batches or fixed_batches(0, E.val0, batch_size)
    val_batches = val_batches or fixed_batches(E.val0, E.test0, batch_size)
    negatives = torch.Generator().manual_seed(seed)
    penalty_medians = []

    def step(lo, hi, train: bool, neg_gen):
        """One batch of the events ``lo .. hi-1``, as in PyG's example: score each event against a random negative
        destination using the memory and neighbours from before the batch, then let the batch update the memory and
        the neighbour lists. Returns the positive and negative logits and, during training, the loss."""
        src, dst, t, msg = E.src[lo:hi], E.dst[lo:hi], E.t[lo:hi], E.msg[lo:hi]
        neg = torch.randint(E.dst_min, E.dst_max + 1, (hi - lo,), generator=neg_gen)
        n_id = torch.cat([src, dst, neg]).unique()                         # all nodes the batch needs to score ...
        n_id, edge_index, e_id = neighbor_loader(n_id)                     # ... plus their latest temporal neighbours
        local[n_id] = torch.arange(n_id.size(0))
        mem, last_update = memory(n_id)                                    # memories as they were before the batch
        z = model.embed(mem, last_update, edge_index, E.t[e_id], E.msg[e_id], now=int(t.max()), n_id=n_id)
        pos = link_pred(z[local[src]], z[local[dst]])
        negs = link_pred(z[local[src]], z[local[neg]])
        loss = None
        if train:
            loss = bce(pos, torch.ones_like(pos)) + bce(negs, torch.zeros_like(negs))
            if lam > 0 and cfg.emb != "nomem":
                penalty, median_a = contraction_penalty(memory, src, dst, t, msg, rho)
                loss = loss + lam * penalty
                penalty_medians.append(median_a)
        memory.update_state(src, dst, t, msg)                              # now the batch updates the memory ...
        neighbor_loader.insert(src, dst)                                   # ... and the neighbour lists as well
        return pos, negs, loss

    def validation_ap() -> float:
        """Mean AP over the validation batches, using the same negatives on every call (run it under no_grad)."""
        gen = torch.Generator().manual_seed(VALIDATION_SEED)
        aps = []
        for lo, hi in val_batches:
            pos, negs, _ = step(lo, hi, False, gen)
            labels = torch.cat([torch.ones(pos.size(0)), torch.zeros(negs.size(0))])
            aps.append(average_precision_score(labels.numpy(), torch.cat([pos, negs]).sigmoid().squeeze(-1).numpy()))
        return float(np.mean(aps))

    def weights():
        """A detached copy of the model's state: the weights and the memory held in its buffers."""
        return {name: value.detach().clone() for name, value in model.state_dict().items()}

    best, history, best_state, best_epoch = -1.0, [], None, None
    started = time.time()
    for epoch in range(1, epochs + 1):
        if time_budget is not None and history and time.time() - started + history[-1]["sec"] > time_budget:
            log(f"time budget {time_budget / 3600:g} h: stop after {len(history)} epochs "
                f"({(time.time() - started) / 60:.1f} min)")
            break
        epoch_start = time.time()
        model.train()
        memory.reset_state()
        neighbor_loader.reset_state()
        if freeze_memory:                       # plain torch train(False), so PyG's message store is not flushed
            torch.nn.Module.train(memory, False)
        total, seen = 0.0, 0
        for lo, hi in train_batches:
            optimizer.zero_grad()
            _, _, loss = step(lo, hi, True, negatives)
            loss.backward()
            optimizer.step()
            memory.detach()
            total += loss.detach().item() * (hi - lo)
            seen += hi - lo
        model.eval()
        with torch.no_grad():
            val_ap = validation_ap()
        record = dict(epoch=epoch, loss=total / max(seen, 1), val_ap=val_ap, sec=time.time() - epoch_start)
        score, snapshot = val_ap, None
        if select_rebuilt:                      # validation AP of the memory rebuilt with this epoch's weights
            snapshot = weights()                # (the carried memory is kept aside)
            memory.reset_state()
            neighbor_loader.reset_state()
            with torch.no_grad():
                for lo, hi in train_batches:
                    memory.update_state(E.src[lo:hi], E.dst[lo:hi], E.t[lo:hi], E.msg[lo:hi])
                    neighbor_loader.insert(E.src[lo:hi], E.dst[lo:hi])
                score = validation_ap()
            record["val_ap_rebuilt"] = score
            with torch.no_grad():               # restore the carried memory (the weights are unchanged)
                memory.memory.copy_(snapshot["memory.memory"])
                memory.last_update.copy_(snapshot["memory.last_update"])
        if penalty_medians:
            record["median_a"] = float(np.median(penalty_medians[-500:]))
        history.append(record)
        log(f"{E.name} seed {seed} ep {epoch:02d} loss {record['loss']:.4f} val AP {val_ap:.4f}"
            + (f" (rebuilt {record['val_ap_rebuilt']:.4f})" if select_rebuilt else "")
            + (f" median |Jo|+|Jp| {record['median_a']:.3f}" if penalty_medians else "") + f" ({record['sec']:.0f}s)")
        if score > best:
            best, best_epoch = score, epoch
            best_state = snapshot if snapshot is not None else weights()
        if patience is not None and epoch - best_epoch >= patience:
            log(f"no better validation AP for {patience} epochs: stop after {epoch} epochs")
            break
    model.load_state_dict(best_state)
    model.eval()
    info = dict(dataset=E.name, seed=seed, epochs=epochs, best_epoch=best_epoch, best_val_ap=best, lam=lam, rho=rho,
                cfg=cfg.__dict__, history=history, **(meta or {}))
    if patience is not None:
        info.update(patience=patience, epochs_run=len(history))
    if freeze_memory:
        info.update(recal_memory="eval")
    if select_rebuilt:
        info.update(selected_by="val_ap_rebuilt")
    if time_budget is not None:
        info.update(time_budget_sec=time_budget, epochs_run=len(history))
    if ckpt_path is not None:
        save_checkpoint(ckpt_path, model, info)
        with open(str(ckpt_path).replace(".pt", ".json"), "w") as f:
            json.dump(info, f, indent=1)
    return model, info
