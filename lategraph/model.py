"""The temporal GNN we study: PyG's TGN (Rossi et al., 2020), assembled as in PyG's ``examples/tgn.py``, plus variants.

A TGN consists of three parts:

  memory      ``TGNMemory`` with ``IdentityMessage`` and ``LastAggregator``: one vector per node, updated by a GRU cell
  embedding   a single ``TransformerConv`` layer over each node's last k temporal neighbours, with edge attributes
              ``[phi(dt) || x_e]``
  decoder     an MLP that scores a link as ``s(u, v) = w^T relu(W_s z_u + W_d z_v) + b``

Embedding variants (``cfg.emb``):
  'attn'   standard TGN
  'id'     memory only: the memory serves as the whole node representation
  'nomem'  a control without memory (TGAT-like, one attention layer); removing an event from the neighbour lists
           already removes it from the model
  'mixer'  GraphMixer (Cong et al., ICLR 2023), also without memory: an MLP-Mixer over a node's last k links with a
           fixed time encoding
  'proj'   JODIE's time projection ``z_u(t) = s_u * (1 + w * dt_u)``, using the standardised time since the last
           update
Memory updaters (``cfg.updater``):
  'gru'    the one of TGN (PyG's ``TGNMemory``)
  'rnn'    a tanh RNN cell as in JODIE and DyRep (together with ``emb='proj'`` it is DyGLib's JODIE)
  'crnn'   ``ContractiveRNNCell``: each update provably shrinks the difference between two memories
  'ssm'    ``ContractiveSSMCell``: a selective state-space memory (a diagonal linear recurrence whose decay depends on
           the input, as in S4, LRU and Mamba) that also provably shrinks the difference between two memories
"""
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as Fn
from torch.nn import Linear, Parameter
from torch_geometric.nn import TGNMemory, TransformerConv
from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator


@dataclass
class TGNConfig:
    """Configuration of a TGN: the sizes of the memory, the time encoding and the embedding, the number of temporal
    neighbours the embedding reads, and the embedding variant ``emb`` and memory updater ``updater`` with their
    parameters (see the module docstring)."""
    memory_dim: int = 100
    time_dim: int = 100
    emb_dim: int = 100
    n_neighbors: int = 10
    emb: str = "attn"            # one of 'attn', 'id', 'nomem', 'proj', 'mixer'
    updater: str = "gru"         # one of 'gru', 'rnn', 'crnn', 'ssm'
    crnn_amin: float = 0.2       # 'crnn': minimum write rate a_min
    crnn_c: float = 0.5          # 'crnn' and 'ssm': bound c on each output row's memory weights
    ssm_lmax: float = 0.8        # 'ssm': maximum decay (rho = l_max + (1 - l_max) c)
    ssm_kind: str = "tanh"       # 'ssm': 'linear' (memories enter linearly, like LRU and Mamba) or 'tanh' (1-Lipschitz)
    ssm_heads: int = 0           # 'ssm': 0 = a decay per dimension (inf-norm); H = a decay per head (L2 per head)
    ssm_free: bool = False       # 'ssm': the same cell, unconstrained (a control)
    ssm_noise: float = 0.0       # 'ssm': std of Gaussian noise added to every update (training and inference)
    ssm_clamp: float = 0.0       # 'ssm': clamp the memories read by the cell to [-clamp, clamp] (0 disables the clamp)
    node_emb: bool = False       # add a learned static node embedding to the memory before the embedding layer, as
                                 # JODIE keeps static and dynamic embeddings; part of the weights, untouched by edits
    node_emb_std: float = 0.1    # initial std of the static embeddings (0 starts them at 0, so unseen nodes stay at 0)
    mixer_layers: int = 1        # 'mixer': number of MLP-Mixer blocks (DyGLib: 2)
    mixer_token_expansion: float = 4.0   # 'mixer': token-mixing width divided by k (DyGLib: 0.5)
    mixer_dropout: float = 0.0   # 'mixer': dropout (DyGLib: 0.1)
    proj_mean: float = 0.0       # 'proj': time gaps standardised by the mean and std of the training gaps (in seconds)
    proj_std: float = 1.0
    time_enc: str = "learned"    # 'learned': PyG's encoder (U(-1, 1) rad/s frequencies, trained); 'geo': DyGLib's start
                                 # values (frequencies 10^(-9 i / (time_dim - 1)), trained); 'fixed': same, frozen
                                 # (GraphMixer's time encoding)


# ----------------------------------------------------------------------------------------------- cells that contract
class ContractiveRNNCell(torch.nn.Module):
    """A memory update that contracts for any input (which turns the eps-repair certificate into a theorem):

        s' = (1 - a) * s + a * tanh(W [s || p || x || phi] + b),   a = a_min + (1 - a_min) * sigmoid(theta)  (per dim)

    Each row of the memory block ``W[:, :2d]`` (own memory s, partner memory p) is scaled to an L1 norm of at most c.
    When two inputs differ only in their memories, coordinate i moves by at most ``(1 - a_i)|ds_i| + a_i (|W_s,i| |ds| +
    |W_p,i| |dp|)`` because tanh is 1-Lipschitz, and therefore

        ||s'(s, p) - s'(s~, p~)||_inf <= rho * max(||s - s~||_inf, ||p - p~||_inf),
        rho = max_i (1 - a_i + a_i ||W_i,:2d||_1) <= 1 - a_min (1 - c) < 1.

    Its call signature is that of ``GRUCell(input, hidden)``, so it can take the place of ``memory.gru`` in PyG's
    ``TGNMemory``."""

    def __init__(self, input_size: int, hidden_size: int, a_min: float = 0.2, c: float = 0.5):
        """Cell for messages of size ``input_size`` and memories of size ``hidden_size``, with minimum write rate
        ``a_min`` and L1 bound ``c`` on the memory rows of W."""
        super().__init__()
        assert 0 < a_min <= 1 and 0 <= c < 1
        self.input_size, self.hidden_size, self.a_min, self.c = input_size, hidden_size, a_min, c
        self.lin = Linear(input_size, hidden_size)
        self.theta = Parameter(torch.zeros(hidden_size))

    def reset_parameters(self):
        """Reset the linear map to fresh initial weights and every write rate to theta = 0."""
        self.lin.reset_parameters()
        torch.nn.init.zeros_(self.theta)

    def weight(self) -> torch.Tensor:
        """The weight matrix after scaling every row of its memory block (own and partner memory) to an L1 norm of at
        most c."""
        full = self.lin.weight
        memory_block = full[:, :2 * self.hidden_size]
        shrink = (self.c / memory_block.abs().sum(1, keepdim=True).clamp(min=1e-12)).clamp(max=1.0)
        return torch.cat([memory_block * shrink, full[:, 2 * self.hidden_size:]], 1)

    def alpha(self) -> torch.Tensor:
        """Write rate of each dimension, ``a = a_min + (1 - a_min) sigmoid(theta)``."""
        return self.a_min + (1 - self.a_min) * torch.sigmoid(self.theta)

    def _candidate(self, x):
        """Pre-activation ``W x + b`` using the constrained W, in the dtype of ``x``."""
        return Fn.linear(x, self.weight().to(x.dtype), self.lin.bias.to(x.dtype))

    def forward(self, x, h):
        """A single update ``s' = (1 - a) s + a tanh(W x + b)`` for messages ``x = [s || p || x_e || phi]`` and
        memories ``h = s``."""
        a = self.alpha().to(h.dtype)
        return (1 - a) * h + a * torch.tanh(self._candidate(x))

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        """For each row of ``x``, the norm in which the update contracts (the inf-norm)."""
        return x.abs().amax(-1)

    @torch.no_grad()
    def gains(self):
        """For each coordinate: the L1 norms of the memory weights coming from the own memory and from the partner's
        memory, and the weight of the old memory (here the constant ``1 - a``)."""
        d = self.hidden_size
        memory_block = self.weight()[:, :2 * d].double()
        return memory_block[:, :d].abs().sum(1), memory_block[:, d:].abs().sum(1), (1 - self.alpha()).double()

    @torch.no_grad()
    def abs_memory_weights(self):
        """``|W|`` restricted to the memory block, ``[d, 2d]`` with the own-memory columns first, in float64 (used to
        propagate errors coordinate by coordinate)."""
        return self.weight()[:, :2 * self.hidden_size].double().abs()

    @torch.no_grad()
    def decay_and_preact(self, x):
        """For messages ``x``: the per-coordinate weight of the old memory and the pre-activation inside the tanh."""
        keep = (1 - self.alpha()).to(x.dtype).expand(x.size(0), -1)
        return keep, self._candidate(x)

    @torch.no_grad()
    def rho(self) -> float:
        """The contraction constant of this cell, computed in float64 from its weights (never above ``1 - a_min (1 -
        c)``)."""
        a = self.alpha().double()
        row_l1 = self.weight()[:, :2 * self.hidden_size].double().abs().sum(1)
        return float((1 - a + a * row_l1).max())


class ContractiveSSMCell(torch.nn.Module):
    """A selective state-space memory (a diagonal linear recurrence, as in S4, LRU and Mamba) that contracts for any
    input:

        s' = lam * s + (1 - lam) * (W_m [s || p] + g(e)),        lam = l_max * sigmoid(V e + b)

    Here ``e = [x_e || phi(t - tau)]`` is the event part of the message (features and time since the last update) and
    ``g`` a small MLP applied to it. With ``kind='tanh'`` the candidate goes through a tanh, which is 1-Lipschitz, so
    the bounds below still hold, and memories and event can interact. The decay is *selective*: like Mamba's step size
    it depends on the event and its time gap, but never on a memory, and memories enter linearly. There are two
    variants:

      heads=0   one decay per dimension (as in Mamba-1). Every row of W_m (own memory s, partner memory p) is scaled to
                an L1 norm of at most c. When two inputs differ only in their memories,
                    |s'_i - s~'_i| <= lam_i |ds_i| + (1 - lam_i) ||W_m,i||_1 max(||ds||_inf, ||dp||_inf),
                so the update contracts in the inf-norm with rho = max_i (l_max + (1 - l_max) ||W_m,i||_1)
                <= l_max + (1 - l_max) c (the bound increases with lam).
      heads=H   one decay per head of d/H dimensions (Mamba-2's scalar decay per head). W_m is split into d/H x d/H
                blocks, and the spectral norms of the 2H blocks feeding head h are scaled to sum to at most c. The
                update then contracts in ``||s||_H = max_h ||s^h||_2`` with the same rho, since head h moves by at most
                lam_h ||ds^h||_2 + (1 - lam_h) sum_b ||W_m^{h,b}||_2 ||dx^b||_2. H = d gives the first variant; H = 1
                is a contraction in L2 under a spectral bound, which permits much larger (dense, rotating) memory
                weights.

    Its call signature is that of ``GRUCell(input, hidden)``, so it can take the place of ``memory.gru`` in PyG's
    ``TGNMemory``."""

    def __init__(self, input_size: int, hidden_size: int, l_max: float = 0.8, c: float = 0.5, kind: str = "tanh",
                 heads: int = 0, free: bool = False, noise: float = 0.0, clamp: float = 0.0):
        """Cell with maximum decay ``l_max``, bound ``c`` on the memory weights, a tanh or linear candidate
        (``kind``) and a decay per dimension or per head (``heads``); ``free`` removes the constraint (a control).
        With ``noise > 0`` the memory is noisy: ``s' = F(clamp(s), clamp(p), e) + N(0, noise^2 I)`` at every update.
        The clamp to ``[-clamp, clamp]`` is 1-Lipschitz, so it leaves the contraction constant unchanged and keeps
        the memories the cell reads bounded."""
        super().__init__()
        self.noise, self.clamp_to, self.noise_on = float(noise), float(clamp), True
        assert 0 <= l_max < 1 and 0 <= c < 1 and kind in ("linear", "tanh") and (heads == 0 or hidden_size % heads == 0)
        self.free = free
        if free:                                                    # control: no rescaling, decay allowed up to 1
            l_max = 1.0
        self.input_size, self.hidden_size, self.l_max, self.c, self.kind = input_size, hidden_size, l_max, c, kind
        self.heads = heads
        d, event_dim = hidden_size, input_size - 2 * hidden_size
        self.mem = Linear(2 * d, d, bias=False)                     # W_m: the only route from the memories
        self.g = torch.nn.Sequential(Linear(event_dim, d), torch.nn.ReLU(), Linear(d, d))
        self.decay = Linear(event_dim, d if heads == 0 else heads)  # V and b: the selective decay

    def reset_parameters(self):
        """Reset the memory map, the decay parameters and the event network to fresh initial values."""
        self.mem.reset_parameters()
        self.decay.reset_parameters()
        for layer in self.g:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def row_bound(self, W: torch.Tensor) -> torch.Tensor:
        """``[d, 1]``: for each output dimension, the gain of ``W`` from the memories (the L1 norm of the row, or the
        sum of the spectral norms of the blocks feeding its head)."""
        if self.heads == 0:
            return W.abs().sum(1, keepdim=True)
        n_heads, size = self.heads, self.hidden_size // self.heads
        blocks = W.reshape(n_heads, size, 2 * n_heads, size).permute(0, 2, 1, 3)    # [head, in-block, size, size]
        return torch.linalg.matrix_norm(blocks, ord=2).sum(1).repeat_interleave(size).unsqueeze(1)

    def weight(self) -> torch.Tensor:
        """``W_m`` rescaled so that each row (or, with heads, the set of blocks feeding each head) satisfies the
        bound c; left as is for the ``free`` control."""
        W = self.mem.weight
        if self.free:
            return W
        return W * (self.c / self.row_bound(W).clamp(min=1e-12)).clamp(max=1.0)

    def _split(self, x):
        """Split messages ``x`` into the memory block ``[s || p]`` and the event block ``e``."""
        d = self.hidden_size
        return x[:, :2 * d], x[:, 2 * d:]

    def forward(self, x, h):
        """A single update ``s' = lam s + (1 - lam) u`` with selective decay ``lam = l_max sigmoid(V e + b)`` and ``u
        = W_m [s || p] + g(e)`` (passed through a tanh when ``kind='tanh'``), for messages ``x = [s || p || e]`` and
        memories ``h = s``."""
        memories, event = self._split(x)
        if self.clamp_to > 0:
            memories, h = memories.clamp(-self.clamp_to, self.clamp_to), h.clamp(-self.clamp_to, self.clamp_to)
        lam = self.l_max * torch.sigmoid(self.decay(event))
        if self.heads:
            lam = lam.repeat_interleave(self.hidden_size // self.heads, dim=1)
        u = Fn.linear(memories, self.weight().to(x.dtype)) + self.g(event)
        if self.kind == "tanh":
            u = torch.tanh(u)
        out = lam * h + (1 - lam) * u
        if self.noise > 0 and self.noise_on:
            out = out + self.noise * torch.randn_like(out)
        return out

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        """For each row of ``x``, the norm in which the update contracts: the inf-norm, or with heads the largest L2
        norm over the heads."""
        if self.heads == 0:
            return x.abs().amax(-1)
        return x.reshape(*x.shape[:-1], self.heads, -1).norm(dim=-1).amax(-1)

    @torch.no_grad()
    def gains(self):
        """For each coordinate: the L1 norms of ``W_m`` from the own memory and from the partner's memory, and the
        maximum decay ``l_max`` (only with one decay per coordinate, ``heads == 0``)."""
        assert self.heads == 0 and not self.free
        d = self.hidden_size
        W = self.weight().double()
        return W[:, :d].abs().sum(1), W[:, d:].abs().sum(1), torch.full((d,), self.l_max, dtype=torch.float64)

    @torch.no_grad()
    def abs_memory_weights(self):
        """``|W_m|`` as ``[d, 2d]`` with the own-memory columns first, in float64 (for propagating errors coordinate
        by coordinate)."""
        assert self.heads == 0 and not self.free
        return self.weight().double().abs()

    @torch.no_grad()
    def decay_and_preact(self, x):
        """For messages ``x``: the per-coordinate decay ``lam(e)`` and the pre-activation inside the tanh."""
        memories, event = self._split(x)
        lam = self.l_max * torch.sigmoid(self.decay(event))
        return lam, Fn.linear(memories, self.weight().to(x.dtype)) + self.g(event)

    @torch.no_grad()
    def rho(self) -> float:
        """The contraction constant of this cell, in float64 (at most ``l_max + (1 - l_max) c``; infinite for the
        unconstrained control)."""
        if self.free:
            return float("inf")
        gain = self.row_bound(self.weight().double())
        return float((self.l_max + (1 - self.l_max) * gain).max())


# ----------------------------------------------------------------------------------------------- embedding layers
class MixerEmbedding(torch.nn.Module):
    """GraphMixer's link encoder (Cong et al., ICLR 2023). The last k links of a node are turned into tokens ``[x_e
    || cos(w (t - t_e))]`` using the fixed time encoding ``w_i = alpha^(-(i - 1) / beta)``; MLP-Mixer blocks mix the
    tokens (first across tokens, then across channels), and their mean is the embedding. No memory is read, so
    removing an event from the neighbour list removes it from the model. Defaults: one block, expansion 4 for tokens
    and channels, no dropout (DyGLib uses layers=2, token_expansion=0.5, dropout=0.1)."""

    def __init__(self, msg_dim: int, out_channels: int, k: int = 10, time_dim: int = 100, layers: int = 1,
                 token_expansion: float = 4.0, dropout: float = 0.0):
        """Encoder over a node's last ``k`` links with ``layers`` mixer blocks (token expansion ``token_expansion``,
        dropout ``dropout``) and a fixed time encoding with ``time_dim`` dimensions."""
        super().__init__()
        self.k, self.time_dim = k, time_dim
        base = time_dim ** 0.5
        self.register_buffer("w", base ** (-torch.arange(time_dim, dtype=torch.float) / base))
        width = msg_dim + time_dim
        token_width = max(1, int(round(token_expansion * k)))
        self.blocks = torch.nn.ModuleList()
        for _ in range(layers):
            norm1, norm2 = torch.nn.LayerNorm(width), torch.nn.LayerNorm(width)
            token_mlp = torch.nn.Sequential(Linear(k, token_width), torch.nn.GELU(), torch.nn.Dropout(dropout),
                                            Linear(token_width, k), torch.nn.Dropout(dropout))
            channel_mlp = torch.nn.Sequential(Linear(width, 4 * width), torch.nn.GELU(), torch.nn.Dropout(dropout),
                                              Linear(4 * width, width), torch.nn.Dropout(dropout))
            self.blocks.append(torch.nn.ModuleDict(dict(norm1=norm1, norm2=norm2, tok=token_mlp, chan=channel_mlp)))
        self.out = Linear(width, out_channels)

    def forward(self, num_nodes, edge_index, t_e, msg_e, now: int):
        """Embeddings of the ``num_nodes`` nodes of a local subgraph, computed from their latest links (edges from
        neighbour to centre): the k newest links of each node become tokens, which the blocks mix and which are then
        averaged."""
        nbr, centre = edge_index
        dt = (now - t_e).clamp(min=0).to(msg_e.dtype)
        tokens = torch.cat([msg_e, torch.cos(dt.view(-1, 1) * self.w.to(msg_e.dtype))], 1)
        # within each centre, newest first: sort by time in descending order, then stably by centre
        order = torch.argsort(-t_e, stable=True)
        order = order[torch.argsort(centre[order], stable=True)]
        grouped = centre[order]
        position = torch.arange(grouped.numel()) - torch.searchsorted(grouped, grouped)
        kept = position < self.k
        X = tokens.new_zeros(num_nodes, self.k, tokens.size(1))
        present = tokens.new_zeros(num_nodes, self.k)
        X[grouped[kept], position[kept]] = tokens[order[kept]]
        present[grouped[kept], position[kept]] = 1
        mask = present.unsqueeze(-1)
        h = X
        for block in self.blocks:
            h = h + block["tok"](block["norm1"](h).transpose(1, 2)).transpose(1, 2) * mask
            h = h + block["chan"](block["norm2"](h)) * mask
        pooled = (h * mask).sum(1) / present.sum(1, keepdim=True).clamp(min=1)
        return self.out(pooled)


class TimeProjection(torch.nn.Module):
    """JODIE's projection of the memory, ``z_u(t) = s_u * (1 + w * dt_u)``, where ``dt_u = (t - t_u - mean) / std``."""

    def __init__(self, dim: int, mean: float, std: float):
        """A learned ``w`` with ``dim`` dimensions (small at initialisation) and the mean and std of the training
        time gaps."""
        super().__init__()
        self.w = Linear(1, dim)
        torch.nn.init.normal_(self.w.weight, 0, 0.1)
        torch.nn.init.zeros_(self.w.bias)
        self.mean, self.std = mean, max(std, 1e-6)

    def forward(self, mem, last_update, now: int):
        """Memories multiplied by ``1 + w dt``, where ``dt`` is the standardised time since each node's last update."""
        dt = ((now - last_update).clamp(min=0).to(mem.dtype) - self.mean) / self.std
        return mem * (1 + self.w(dt.view(-1, 1)))


class GraphAttentionEmbedding(torch.nn.Module):
    """``z_u`` is a ``TransformerConv`` over the last k neighbours of u, with edge attributes ``[phi(t_last(u) - t_e)
    || x_e]`` (as in PyG's TGN example)."""

    def __init__(self, in_channels, out_channels, msg_dim, time_enc):
        """A single ``TransformerConv`` with two concatenated heads of size ``out_channels // 2``; its edge
        attributes join the shared time encoder ``time_enc`` and the event features."""
        super().__init__()
        self.time_enc = time_enc
        edge_dim = msg_dim + time_enc.out_channels
        self.conv = TransformerConv(in_channels, out_channels // 2, heads=2, dropout=0.1, edge_dim=edge_dim)

    def forward(self, x, last_update, edge_index, t, msg, return_attention=False):
        """Embeddings of the nodes of a local subgraph, where ``x`` holds their memories and ``edge_index`` the
        (neighbour, centre) pairs of their last k interactions, which took place at ``t`` with features ``msg``. With
        ``return_attention`` the call also returns the ``(edge_index, attention weights)`` of TransformerConv."""
        time_since = last_update[edge_index[0]] - t
        edge_attr = torch.cat([self.time_enc(time_since.to(x.dtype)), msg], dim=-1)
        if return_attention:
            return self.conv(x, edge_index, edge_attr, return_attention_weights=True)
        return self.conv(x, edge_index, edge_attr)


class LinkPredictor(torch.nn.Module):
    """Link decoder of PyG's TGN example, ``s(u, v) = w^T relu(W_s z_u + W_d z_v) + b``."""

    def __init__(self, in_channels):
        """Linear maps for the source and the destination embedding, followed by a final layer that outputs one
        logit."""
        super().__init__()
        self.lin_src = Linear(in_channels, in_channels)
        self.lin_dst = Linear(in_channels, in_channels)
        self.lin_final = Linear(in_channels, 1)

    def forward(self, z_src, z_dst):
        """Logits ``[B, 1]`` for the links ``(z_src[i], z_dst[i])``."""
        hidden = self.lin_src(z_src) + self.lin_dst(z_dst)
        return self.lin_final(hidden.relu())


# ----------------------------------------------------------------------------------------------- the full model
def _set_geometric_time_encoding(time_enc, trainable: bool):
    """Set PyG's time encoder to DyGLib's frequencies ``10^(-9 i / (d - 1))`` with zero phases, either trainable or
    frozen."""
    lin = time_enc.lin
    with torch.no_grad():
        lin.weight.copy_((1.0 / 10 ** torch.linspace(0, 9, lin.out_features)).view(-1, 1))
        lin.bias.zero_()
    lin.requires_grad_(trainable)


class TGN(torch.nn.Module):
    """The three TGN modules, kept as separate parts as in PyG's example so that ``TGNMemory`` remains a plain PyG
    module: ``memory``, the embedding (``gnn``, ``mixer`` or ``proj``) and ``link_pred``."""

    def __init__(self, num_nodes: int, msg_dim: int, cfg: TGNConfig = TGNConfig()):
        """Create the modules selected by ``cfg`` for ``num_nodes`` nodes with ``msg_dim`` event features. The
        creation order is fixed, so a seed determines all initial weights."""
        super().__init__()
        self.cfg = cfg
        d = cfg.memory_dim
        self.memory = TGNMemory(num_nodes, msg_dim, d, cfg.time_dim,
                                message_module=IdentityMessage(msg_dim, d, cfg.time_dim),
                                aggregator_module=LastAggregator())
        if cfg.time_enc != "learned":
            assert cfg.time_enc in ("geo", "fixed"), cfg.time_enc
            _set_geometric_time_encoding(self.memory.time_enc, trainable=cfg.time_enc == "geo")
        message_size = self.memory.msg_s_module.out_channels
        if cfg.updater == "rnn":
            self.memory.gru = torch.nn.RNNCell(message_size, d)
        elif cfg.updater == "crnn":
            self.memory.gru = ContractiveRNNCell(message_size, d, cfg.crnn_amin, cfg.crnn_c)
        elif cfg.updater == "ssm":
            self.memory.gru = ContractiveSSMCell(message_size, d, cfg.ssm_lmax, cfg.crnn_c, cfg.ssm_kind,
                                                 cfg.ssm_heads, cfg.ssm_free, cfg.ssm_noise, cfg.ssm_clamp)
        self.gnn = GraphAttentionEmbedding(d, cfg.emb_dim, msg_dim, self.memory.time_enc)
        if cfg.emb == "mixer":
            self.mixer = MixerEmbedding(msg_dim, cfg.emb_dim, cfg.n_neighbors, cfg.time_dim, cfg.mixer_layers,
                                        cfg.mixer_token_expansion, cfg.mixer_dropout)
        if cfg.emb == "proj":
            self.proj = TimeProjection(d, cfg.proj_mean, cfg.proj_std)
        self.link_pred = LinkPredictor(d if cfg.emb in ("id", "proj") else cfg.emb_dim)
        if cfg.node_emb:
            self.node_emb = torch.nn.Embedding(num_nodes, d)
            if cfg.node_emb_std > 0:
                torch.nn.init.normal_(self.node_emb.weight, std=cfg.node_emb_std)
            else:
                torch.nn.init.zeros_(self.node_emb.weight)

    @staticmethod
    def _now(now, times):
        """Query time: ``now`` when given, otherwise the latest of ``times`` (0 if there are none)."""
        if now is not None:
            return int(now)
        return int(times.max() if times.numel() else 0)

    def embed(self, mem, last_update, edge_index, t_e, msg_e, now=None, n_id=None):
        """Node embeddings computed from the memory rows ``mem`` of a local subgraph (node ids ``n_id``) and its
        neighbour edges (event times ``t_e``, features ``msg_e``) at query time ``now``."""
        static = None
        if self.cfg.node_emb:
            assert n_id is not None, "a model with static node embeddings needs the node ids"
            static = self.node_emb(n_id).to(mem.dtype)
        with_static = (lambda m: m) if static is None else (lambda m: m + static)
        if self.cfg.emb == "id":
            return with_static(mem)
        if self.cfg.emb == "proj":
            when = int(now) if now is not None else int(last_update.max())
            return self.proj(with_static(mem), last_update, when)
        if self.cfg.emb == "mixer":
            return with_static(self.mixer(mem.size(0), edge_index, t_e, msg_e, self._now(now, t_e)))
        if self.cfg.emb == "nomem":
            mem = torch.zeros_like(mem)
            last_update = torch.full_like(last_update, self._now(now, t_e))
        return self.gnn(with_static(mem), last_update, edge_index, t_e, msg_e)

    def score(self, z_src, z_dst):
        """Logits ``[B]`` for the links between the embeddings ``z_src[i]`` and ``z_dst[i]``."""
        return self.link_pred(z_src, z_dst).squeeze(-1)


# ----------------------------------------------------------------------------------------------- saving and loading
_OLD_MIXER_KEYS = {"norm1": "norm1", "norm2": "norm2", "tok.0": "tok.0", "tok.2": "tok.3", "chan.0": "chan.0",
                   "chan.2": "chan.3"}


def _upgrade_mixer_state(state: dict) -> dict:
    """Rename the keys of a GraphMixer saved before its embedding had blocks (``mixer.tok.0`` becomes
    ``mixer.blocks.0.tok.0``, and so on)."""
    if not any(k.startswith(("mixer.norm1.", "mixer.tok.")) for k in state):
        return state
    upgraded = {}
    for key, value in state.items():
        for old, new in _OLD_MIXER_KEYS.items():
            if key.startswith(f"mixer.{old}."):
                key = f"mixer.blocks.0.{new}." + key[len(f"mixer.{old}."):]
                break
        upgraded[key] = value
    return upgraded


def save_checkpoint(path, model: TGN, meta: dict):
    """Write a TGN's weights, its configuration and ``meta`` (such as the training history) to ``path``."""
    torch.save(dict(state=model.state_dict(), cfg=asdict(model.cfg), meta=meta,
                    num_nodes=model.memory.num_nodes, msg_dim=model.memory.raw_msg_dim), path)


def load_checkpoint(path, map_location="cpu") -> TGN:
    """Load a TGN saved by ``save_checkpoint``, in eval mode, with its ``meta`` attached as ``model.meta``."""
    saved = torch.load(path, map_location=map_location, weights_only=False)
    model = TGN(saved["num_nodes"], saved["msg_dim"], TGNConfig(**saved["cfg"]))
    model.load_state_dict(_upgrade_mixer_state(saved["state"]))
    model.meta = saved.get("meta", {})
    model.eval()
    return model
