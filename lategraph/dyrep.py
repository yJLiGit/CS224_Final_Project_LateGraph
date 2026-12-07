"""A memory in the style of DyRep (Trivedi et al., ICLR 2019, as implemented in DyGLib): updating a node reads its
partner's *neighbourhood*, not just the partner's memory.

    h_o  = Attn( s_o ; { (s_w, phi(dt), x_e') : (w, e') in N_K(o) before the step } )      (TransformerConv, 2 heads)
    s_n <- RNN( [ s_n || h_o || x_e || phi(t_e - tau_n) ], s_n )

So an update of n depends on s_n, s_o, the memories of o's K latest neighbours and o's neighbour list itself. The
dependency cone therefore also spreads through neighbour reads, and an edit changes later updates whose partner's
neighbour list holds (or would hold) the edited event. ``RetroactiveDyRepMemory`` journals, for every update, the
neighbour events it read, and repairs exactly that cone: it walks all steps of the window while the neighbour store is
rebuilt to its state before the earliest edited step and replayed with the corrected events.

Training uses PyG's lazy TGN schedule: the memory update of batch b-1 is computed, with gradients, at the start of
batch b, from the memories and neighbour lists as they stood before batch b-1.
"""
import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch_geometric.nn.models.tgn import TimeEncoder

from .memory import EventTable, RepairStats
from .model import GraphAttentionEmbedding, LinkPredictor
from .neighbors import TimeOrderedNeighborStore


class DyRep(torch.nn.Module):
    """The model described in the module docstring: an RNN memory whose update reads the partner's neighbourhood
    through attention (``msg_attn``), a ``TransformerConv`` embedding for predictions (``gnn``) and a link decoder."""

    def __init__(self, num_nodes: int, msg_dim: int, memory_dim=100, time_dim=100, emb_dim=100, n_neighbors=10):
        """Creates the shared time encoder, the attention over the partner's neighbours (``msg_attn``), the RNN
        updater, the embedding used for prediction (``gnn``) and the link decoder, for ``num_nodes`` nodes with
        ``msg_dim`` features."""
        super().__init__()
        self.num_nodes, self.msg_dim, self.d, self.K = num_nodes, msg_dim, memory_dim, n_neighbors
        self.time_enc = TimeEncoder(time_dim)
        self.msg_attn = GraphAttentionEmbedding(memory_dim, memory_dim, msg_dim, self.time_enc)   # h_o, for messages
        self.updater = torch.nn.RNNCell(2 * memory_dim + msg_dim + time_dim, memory_dim)
        self.gnn = GraphAttentionEmbedding(memory_dim, emb_dim, msg_dim, self.time_enc)          # z, for predicting
        self.link_pred = LinkPredictor(emb_dim)

    # ------------------------------------------------------------------------------------------- components
    def attend(self, centers, nb_eid, mem, lu, E):
        """``h`` for each node in ``centers``, computed from its neighbour events ``nb_eid`` of shape ``[m, K]`` (-1
        marks an empty slot). Rows that share a centre are identical, so every centre is computed only once."""
        centres, row = torch.unique(centers, return_inverse=True)
        first = torch.zeros(centres.numel(), dtype=torch.long)
        first[row] = torch.arange(centers.numel())
        nb = nb_eid[first]
        filled = nb >= 0
        centre = centres.view(-1, 1).expand_as(nb)[filled]
        events = nb[filled]
        neighbour = torch.where(E.src[events] == centre, E.dst[events], E.src[events])
        local = torch.unique(torch.cat([centres, neighbour]))
        to_local = lambda x: torch.searchsorted(local, x)
        edge_index = torch.stack([to_local(neighbour), to_local(centre)])
        rel_t = (lu[local][edge_index[0]] - E.t[events]).to(mem.dtype)
        if rel_t.numel() == 1:                     # keeps cos(w dt + b) batch-invariant, like compute_update
            enc = self.time_enc(rel_t.repeat(2))[:1]
        else:
            enc = self.time_enc(rel_t)
        z = self.msg_attn.conv(mem[local], edge_index, torch.cat([enc, E.msg[events].to(mem.dtype)], -1))
        return z[to_local(centres)][row]

    def update(self, nodes, other, eid, nb_eid, mem, lu, E):
        """New memory and last-update time for ``nodes`` (rows aligned with ``other``, ``eid`` and ``nb_eid``),
        computed from ``mem`` and ``lu``, the state before the step."""
        h = self.attend(other, nb_eid, mem, lu, E)
        when = E.t[eid]
        dt = (when - lu[nodes]).clamp(min=0)
        message = torch.cat([mem[nodes], h, E.msg[eid].to(mem.dtype), self.time_enc(dt.to(mem.dtype))], -1)
        return self.updater(message, mem[nodes]), torch.maximum(when, lu[nodes])

    def embed(self, mem, lu, edge_index, t_e, msg_e):
        """Embeddings of the nodes of a local subgraph, computed from their memories (the prediction embedding, as in
        TGN)."""
        return self.gnn(mem, lu, edge_index, t_e, msg_e)

    def score(self, z_src, z_dst):
        """Link logits for the embedding pairs ``z_src[i]`` and ``z_dst[i]``."""
        return self.link_pred(z_src, z_dst).squeeze(-1)


def choose(E: EventTable, ev: torch.Tensor):
    """``LastAggregator`` logic: each node of a step is updated once, with its latest event (on ties, the larger
    event id)."""
    node = torch.cat([E.src[ev], E.dst[ev]])
    other = torch.cat([E.dst[ev], E.src[ev]])
    eid = torch.cat([ev, ev])
    newest_first = torch.argsort(E.key[eid], descending=True)
    _, first = np.unique(node[newest_first].numpy(), return_index=True)
    chosen = newest_first[torch.from_numpy(first)]
    return node[chosen], other[chosen], eid[chosen]


def _single_row_pad(nodes, other, eid, nb):
    """Batch invariance, as in ``RetroactiveTGNMemory.compute_update``: a lone row is never computed by itself."""
    if nodes.numel() == 1:
        return nodes.repeat(2), other.repeat(2), eid.repeat(2), nb.repeat(2, 1), True
    return nodes, other, eid, nb, False


# ----------------------------------------------------------------------------------------------- model training
def train_dyrep(S, epochs=15, seed=0, lr=1e-4, batch_size=200, threads=3, log=print, ckpt_path=None, meta=None):
    """Train DyRep on the stream ``S``: the training period in batches of ``batch_size``, Adam, one random negative
    per positive and the lazy schedule described in the module docstring. Keeps the epoch with the best validation
    AP, writes the checkpoint to ``ckpt_path`` when given, and returns ``(model, info)``."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    model = DyRep(S.num_nodes, S.msg_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bce = torch.nn.BCEWithLogitsLoss()
    E = EventTable(S.src, S.dst, S.t, S.msg, torch.full((S.num_events,), -1, dtype=torch.long))
    negatives = torch.Generator().manual_seed(seed)

    def run(batches, train: bool, neg_gen, state=None):
        """One pass over ``batches`` (with training if ``train``; ``neg_gen`` draws the negatives), starting from an
        empty state or from ``state``. Returns the summed loss, the APs and the final state."""
        if state is None:
            mem, lu = torch.zeros(S.num_nodes, model.d), torch.zeros(S.num_nodes, dtype=torch.long)
            store, pending = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, model.K), None
        else:
            mem, lu, store, pending = state
        aps, total = [], 0.0
        for lo, hi in batches:
            cur, cur_lu = mem, lu
            if pending is not None:                          # batch b-1's updates, applied now (lazy)
                nodes, other, eid, nb = pending
                nodes, other, eid, nb, single = _single_row_pad(nodes, other, eid, nb)
                new, new_lu = model.update(nodes, other, eid, nb, mem, lu, E)
                if single:
                    nodes, new, new_lu = nodes[:1], new[:1], new_lu[:1]
                cur = mem.clone()
                cur[nodes] = new
                cur_lu = lu.clone()
                cur_lu[nodes] = new_lu
            ev = torch.arange(lo, hi)
            src, dst = S.src[ev], S.dst[ev]
            neg = torch.randint(S.dst_min, S.dst_max + 1, (hi - lo,), generator=neg_gen)
            n_id = torch.cat([src, dst, neg]).unique()
            all_id, edge_index, e_id = store(n_id)
            local = torch.empty(S.num_nodes, dtype=torch.long)
            local[all_id] = torch.arange(all_id.numel())
            z = model.embed(cur[all_id], cur_lu[all_id], edge_index, S.t[e_id], S.msg[e_id])
            pos, negs = model.score(z[local[src]], z[local[dst]]), model.score(z[local[src]], z[local[neg]])
            if train:
                loss = bce(pos, torch.ones_like(pos)) + bce(negs, torch.zeros_like(negs))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss) * (hi - lo)
            else:
                labels = torch.cat([torch.ones(pos.numel()), torch.zeros(negs.numel())])
                aps.append(average_precision_score(labels.numpy(), torch.cat([pos, negs]).sigmoid().detach().numpy()))
            mem, lu = cur.detach(), cur_lu.detach()
            nodes, other, eid = choose(E, ev)
            pending = (nodes, other, eid, store.e_id[other].clone())   # partners' neighbour lists pre-batch
            store.insert(ev)
        return total, aps, (mem, lu, store, pending)

    train_batches = [(b, min(b + batch_size, S.val0)) for b in range(0, S.val0, batch_size)]
    val_batches = [(b, min(b + batch_size, S.test0)) for b in range(S.val0, S.test0, batch_size)]
    best, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        total, _, state = run(train_batches, True, negatives)
        model.eval()
        with torch.no_grad():                                # validation picks up from the memory training ended with
            _, aps, _ = run(val_batches, False, torch.Generator().manual_seed(12345), state)
        val_ap = float(np.mean(aps))
        history.append(dict(epoch=epoch, loss=total / S.val0, val_ap=val_ap, sec=time.time() - started))
        log(f"{S.name} DyRep seed {seed} ep {epoch:02d} loss {total / S.val0:.4f} val AP {val_ap:.4f} "
            f"({time.time() - started:.0f}s)")
        if val_ap > best:
            best, best_state, best_epoch = val_ap, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_state)
    model.eval()
    info = dict(dataset=S.name, seed=seed, epochs=epochs, best_epoch=best_epoch, best_val_ap=best, history=history,
                **(meta or {}))
    if ckpt_path is not None:
        torch.save(dict(state=model.state_dict(), num_nodes=S.num_nodes, msg_dim=S.msg_dim, meta=info), ckpt_path)
    return model, info


def load_dyrep(path):
    """Load a DyRep saved by ``train_dyrep`` in eval mode, attaching its ``meta`` as ``model.meta``."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = DyRep(saved["num_nodes"], saved["msg_dim"])
    model.load_state_dict(saved["state"])
    model.eval()
    model.meta = saved["meta"]
    return model


# ----------------------------------------------------------------------------------------------- inference and repair
@dataclass
class DyRepRecord:
    """Journal entry for one DyRep step: the updated nodes, their partners and events, the neighbour events of the
    partners that each update read, and the memories and times before and after the step."""
    nodes: torch.Tensor
    other: torch.Tensor
    eid: torch.Tensor
    nb: torch.Tensor             # [n, K] neighbour events of the partners
    pre_mem: torch.Tensor
    pre_lu: torch.Tensor
    post_mem: torch.Tensor
    post_lu: torch.Tensor


class RetroactiveDyRepMemory:
    """A journaled DyRep memory with exact repair of the dependency cone (an update reads its own memory, its
    partner's memory and the memories of the partner's neighbours)."""

    def __init__(self, model: DyRep, events: EventTable, history_end: int, batch_size=200):
        """A memory using the weights of ``model`` over ``events``. The history up to ``history_end`` is processed in
        batches of ``batch_size`` without a journal, like ``RetroactiveTGNMemory.warmup``."""
        self.model, self.E, self.N, self.K = model, events, model.num_nodes, model.K
        self.memory = torch.zeros(self.N, model.d)
        self.last_update = torch.zeros(self.N, dtype=torch.long)
        self.store = TimeOrderedNeighborStore(events.src, events.dst, events.t, self.N, model.K)
        self.journal, self.batch_events, self.pending, self.step = {}, {}, {}, 0
        self.history_end, self.normal_updates = history_end, 0
        with torch.no_grad():
            for begin in range(0, history_end, batch_size):
                self._apply(torch.arange(begin, min(begin + batch_size, history_end)), journal=False)
        self.base_store = self.store.clone()                 # neighbour lists once the history is processed

    def clone(self) -> "RetroactiveDyRepMemory":
        """A copy of this memory that can change independently."""
        copy_ = RetroactiveDyRepMemory.__new__(RetroactiveDyRepMemory)
        copy_.__dict__.update(self.__dict__)
        return copy_.copy_state_from(self)

    def copy_state_from(self, o):
        """Turn this memory into a copy of ``o``: memory, neighbour store, journal and step."""
        self.memory, self.last_update = o.memory.clone(), o.last_update.clone()
        self.store, self.base_store = o.store.clone(), o.base_store
        self.journal, self.batch_events, self.pending = dict(o.journal), dict(o.batch_events), dict(o.pending)
        self.step, self.normal_updates = o.step, o.normal_updates
        return self

    @torch.no_grad()
    def _compute(self, nodes, other, eid, nb, mem, lu):
        """DyRep's update for (node, partner, event) triples, given the partners' neighbour events ``nb`` and reading
        ``mem`` and ``lu``. A single row is padded to two rows, as in ``RetroactiveTGNMemory.compute_update``."""
        nodes, other, eid, nb, single = _single_row_pad(nodes, other, eid, nb)
        new, new_lu = self.model.update(nodes, other, eid, nb, mem, lu, self.E)
        return (new[:1], new_lu[:1]) if single else (new, new_lu)

    @torch.no_grad()
    def _apply(self, ev, journal=True):
        """Process the events ``ev`` of one step, each node using its latest event. With ``journal``, the step is
        recorded for repair and the step counter advances."""
        if ev.numel():
            nodes, other, eid = choose(self.E, ev)
            nb = self.store.e_id[other].clone()
            pre_m, pre_l = self.memory[nodes].clone(), self.last_update[nodes].clone()
            new, new_lu = self._compute(nodes, other, eid, nb, self.memory, self.last_update)
            self.memory[nodes], self.last_update[nodes] = new, new_lu
            self.store.insert(ev)
        else:
            nodes = other = eid = torch.empty(0, dtype=torch.long)
            nb = torch.empty(0, self.K, dtype=torch.long)
            pre_m = new = self.memory.new_empty(0, self.model.d)
            pre_l = new_lu = torch.empty(0, dtype=torch.long)
        if journal:
            self.journal[self.step] = DyRepRecord(nodes, other, eid, nb, pre_m, pre_l, new, new_lu)
            self.batch_events[self.step] = torch.sort(ev).values
            self.step += 1
            self.normal_updates += int(nodes.numel())

    def advance(self, ev):
        """Process the next step, given by the events ``ev``, with a journal."""
        self._apply(ev.long(), journal=True)

    def edit(self, insert=None, delete=None):
        """Insert events into, or delete events from, past steps; ``repair()`` then corrects the memory."""
        for kind, ev in (("insert", insert), ("delete", delete)):
            if ev is None or ev.numel() == 0:
                continue
            steps = self.E.step[ev]
            assert bool((steps >= 0).all() & (steps < self.step).all())
            for k in torch.unique(steps).tolist():
                current, changed = self.batch_events[k], ev[steps == k]
                if kind == "insert":
                    self.batch_events[k] = torch.unique(torch.cat([current, changed]))
                else:
                    self.batch_events[k] = current[~torch.isin(current, changed)]
                self.pending[k] = True

    @torch.no_grad()
    def repair(self, mode="exact", eps=0.0) -> RepairStats:
        """Repair the memory after ``edit()``: roll back to the earliest edited step and walk forward, recomputing
        ('exact') the updates whose event, partner or neighbour reads changed or that read a changed memory, or every
        update ('replay'), or as 'exact' but keeping changes smaller than ``eps`` times the old memory's norm
        ('eps')."""
        stats = RepairStats()
        if not self.pending:
            return stats
        k0, K = min(self.pending), self.step
        stats.k0, stats.steps = k0, K - k0
        mem, lu = self.memory, self.last_update
        for k in range(K - 1, k0 - 1, -1):                   # undo the memory back to before step k0
            rec = self.journal[k]
            if rec.nodes.numel():
                mem[rec.nodes], lu[rec.nodes] = rec.pre_mem, rec.pre_lu
        store = self.base_store.clone()                      # neighbour lists from before step k0 (untouched by edits)
        for k in range(0, k0):
            store.insert(self.batch_events[k])
        dirty = torch.zeros(self.N, dtype=torch.bool)
        E = self.E
        for k in range(k0, K):
            old, ev = self.journal[k], self.batch_events[k]
            stats.window_updates += int(old.nodes.numel())
            if ev.numel():
                nodes, other, eid = choose(E, ev)
            else:
                nodes = other = eid = torch.empty(0, dtype=torch.long)
            nb = store.e_id[other].clone()
            n_old = old.nodes.numel()
            if n_old:
                pos = torch.searchsorted(old.nodes, nodes).clamp(max=n_old - 1)
                in_old = old.nodes[pos] == nodes
                same = in_old & (old.eid[pos] == eid) & (old.other[pos] == other) & (old.nb[pos] == nb).all(1)
            else:
                pos = torch.zeros_like(nodes)
                in_old = same = torch.zeros(nodes.numel(), dtype=torch.bool)
            filled = nb >= 0
            slot = nb.clamp(min=0)
            neighbour = torch.where(E.src[slot] == other.view(-1, 1), E.dst[slot], E.src[slot])
            reads_dirty = dirty[nodes] | dirty[other] | (dirty[neighbour] & filled).any(1)
            aff = torch.ones(nodes.numel(), dtype=torch.bool) if mode == "replay" else (~same | reads_dirty)
            pre_m, pre_l = mem[nodes].clone(), lu[nodes].clone()
            post_m, post_l = torch.empty_like(pre_m), torch.empty_like(pre_l)
            keep = ~aff
            post_m[keep], post_l[keep] = old.post_mem[pos[keep]], old.post_lu[pos[keep]]
            new_dirty = torch.zeros(nodes.numel(), dtype=torch.bool)
            if bool(aff.any()):
                na = aff.nonzero().view(-1)
                new_m, new_l = self._compute(nodes[na], other[na], eid[na], nb[na], mem, lu)
                stats.recomputed += int(na.numel())
                if mode == "eps" and n_old:
                    allowed = same[na] & (new_l == old.post_lu[pos[na]])
                    ref = old.post_mem[pos[na]]
                    change = (new_m - ref).norm(dim=1)
                    skip = allowed & (change <= eps * ref.norm(dim=1))
                    if bool(skip.any()):
                        stats.skipped += int(skip.sum())
                        stats.max_skipped_change = max(stats.max_skipped_change, float(change[skip].max()))
                        new_m[skip] = ref[skip]
                    new_dirty[na] = ~skip
                else:
                    new_dirty[na] = True
                post_m[na], post_l[na] = new_m, new_l
            gone = old.nodes[~torch.isin(old.nodes, nodes)] if n_old else torch.empty(0, dtype=torch.long)
            mem[nodes], lu[nodes] = post_m, post_l
            dirty[nodes] = new_dirty
            if gone.numel():
                dirty[gone] = True
            self.journal[k] = DyRepRecord(nodes, other, eid, nb, pre_m, pre_l, post_m, post_l)
            store.insert(ev)
        self.store = store
        self.pending = {}
        return stats
