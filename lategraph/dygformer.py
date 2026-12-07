"""DyGFormer (Yu et al., NeurIPS 2023), the memory-free baseline: it reads each node's own interaction history.

To score a link (u, v) at time t, each endpoint becomes a sequence: the node itself, then its L-1 latest interactions
before t (neighbour, edge features, time gap). Every position carries three channels: the edge features, an encoding of
the time gap, and the neighbour co-occurrence encoding ``f(count in u's sequence) + f(count in v's sequence)`` of the
neighbour at that position. The sequences are split into patches of P positions, each channel is projected per patch,
the channels are concatenated, and a single Transformer encoder reads the patches of u and v jointly; a node's
representation is the mean of its patches, and an MLP scores the link. All state lives in the weights, so removing an
event from the history removes it from the model.

  model = DyGFormer(msg_dim, L=32, P=1)
  hist = HistoryStore(src, dst, t, num_nodes, L - 1)     # in time order: insert a batch only after scoring it
  logits = model(hist, events, u, v, now)

Defaults follow DyGLib's configuration: channel size 50, co-occurrence size 50, 2 layers, 2 heads, dropout 0.1.
"""
import torch
from torch.nn import Linear

from .model import LinkPredictor
from .neighbors import TimeOrderedNeighborStore


class HistoryStore(TimeOrderedNeighborStore):
    """Each node's k latest interactions (by occurrence key), returned as ordered sequences."""

    def sequences(self, nodes: torch.Tensor):
        """Per node: the neighbour ids and event ids of its interactions from newest to oldest (``[B, k]``, -1 when
        empty)."""
        e_id, nbr, key = self.e_id[nodes], self.nbr[nodes], self.ekey[nodes]
        newest_first = torch.argsort(key, dim=1, descending=True)          # empty slots carry key -1, so they sort last
        return nbr.gather(1, newest_first), e_id.gather(1, newest_first)


class DyGFormer(torch.nn.Module):
    """DyGFormer as described in the module docstring. For a link (u, v), the sequences of both endpoints (the node,
    then its L-1 latest interactions with edge features, time-gap encodings and neighbour co-occurrence counts) are
    split into patches of P positions and read jointly by a Transformer encoder; the mean patch of each node goes
    through an MLP that decodes the link. Defaults follow DyGLib, and no state exists outside the weights."""

    def __init__(self, msg_dim: int, L: int = 32, P: int = 1, time_dim: int = 100, ch: int = 50, co_dim: int = 50,
                 layers: int = 2, heads: int = 2, dropout: float = 0.1, out_dim: int = 100):
        """DyGFormer with DyGLib's defaults: each endpoint's last ``L`` interactions in patches of ``P``, ``ch``
        channels per feature kind, and a Transformer encoder with ``layers`` layers and ``heads`` heads."""
        super().__init__()
        assert L % P == 0
        self.L, self.P, self.msg_dim, self.time_dim = L, P, msg_dim, time_dim
        self.time_w = Linear(1, time_dim)
        self.co = torch.nn.Sequential(Linear(1, co_dim), torch.nn.ReLU(), Linear(co_dim, co_dim))
        self.proj_edge = Linear(P * msg_dim, ch)
        self.proj_time = Linear(P * time_dim, ch)
        self.proj_co = Linear(P * co_dim, ch)
        width = 3 * ch
        layer = torch.nn.TransformerEncoderLayer(width, heads, dim_feedforward=4 * width, dropout=dropout, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = Linear(width, out_dim)
        self.pred = LinkPredictor(out_dim)

    def time_enc(self, dt):
        """Time encoding ``cos(w dt + b)`` of the gaps ``dt``."""
        return torch.cos(self.time_w(dt.unsqueeze(-1)))

    def _side(self, nodes, nbrs, eids, t_all, msg_all, now):
        """Each node's sequence, starting with the node itself (no edge, gap 0) followed by its interactions. Returns
        the ids ``[B, L]`` (-1 when empty), the edge features, the time gaps and the mask of filled positions."""
        n = nodes.numel()
        ids = torch.cat([nodes.view(-1, 1), nbrs[:, :self.L - 1]], 1)
        eid = torch.cat([torch.full((n, 1), -1, dtype=torch.long), eids[:, :self.L - 1]], 1)
        valid = torch.cat([torch.ones(n, 1, dtype=torch.bool), eids[:, :self.L - 1] >= 0], 1)
        safe = eid.clamp(min=0)
        msg = msg_all[safe] * (eid >= 0).unsqueeze(-1)
        dt = torch.where(eid >= 0, (now.view(-1, 1) - t_all[safe]).clamp(min=0), torch.zeros_like(safe)).to(msg.dtype)
        return ids.masked_fill(~valid, -1), msg, dt, valid

    def _tokens(self, msg, dt, counts, valid):
        """The patch tokens of one endpoint: its edge features, time encodings and co-occurrence encodings, each
        projected and then concatenated per patch, plus the mask of patches holding at least one position."""
        co = self.co(counts.unsqueeze(-1)).sum(2) * valid.unsqueeze(-1)    # shape [B, L, co_dim]
        te = self.time_enc(dt) * valid.unsqueeze(-1)
        batch, patches = msg.size(0), self.L // self.P
        x = torch.cat([self.proj_edge(msg.reshape(batch, patches, -1)), self.proj_time(te.reshape(batch, patches, -1)),
                       self.proj_co(co.reshape(batch, patches, -1))], -1)
        return x, valid.reshape(batch, patches, self.P).any(-1)

    def forward(self, hist: HistoryStore, t_all, msg_all, u, v, now):
        """Logits of the links ``(u[i], v[i])`` at times ``now[i]`` (``now`` has the same length)."""
        nbr_u, eid_u = hist.sequences(u)
        nbr_v, eid_v = hist.sequences(v)
        ids_u, msg_u, dt_u, valid_u = self._side(u, nbr_u, eid_u, t_all, msg_all, now)
        ids_v, msg_v, dt_v, valid_v = self._side(v, nbr_v, eid_v, t_all, msg_all, now)

        def occurrences(ids, other_ids):
            """How often each neighbour in ``ids`` appears in ``other_ids`` (-1 marks an empty slot)."""
            same = (ids.unsqueeze(2) == other_ids.unsqueeze(1)) & (ids.unsqueeze(2) >= 0)
            return same.sum(2).to(msg_u.dtype)

        counts_u = torch.stack([occurrences(ids_u, ids_u), occurrences(ids_u, ids_v)], -1)     # shape [B, L, 2]
        counts_v = torch.stack([occurrences(ids_v, ids_u), occurrences(ids_v, ids_v)], -1)
        x_u, patch_u = self._tokens(msg_u, dt_u, counts_u, valid_u)
        x_v, patch_v = self._tokens(msg_v, dt_v, counts_v, valid_v)
        h = self.enc(torch.cat([x_u, x_v], 1), src_key_padding_mask=~torch.cat([patch_u, patch_v], 1))
        patches = self.L // self.P
        h_u = (h[:, :patches] * patch_u.unsqueeze(-1)).sum(1) / patch_u.sum(1, keepdim=True).clamp(min=1)
        h_v = (h[:, patches:] * patch_v.unsqueeze(-1)).sum(1) / patch_v.sum(1, keepdim=True).clamp(min=1)
        return self.pred(self.out(h_u), self.out(h_v)).squeeze(-1)


# patch size and sequence length for each dataset (from DyGLib's configuration)
CONFIG = {"wikipedia": (1, 32), "reddit": (2, 64), "mooc": (8, 256), "lastfm": (8, 512)}
