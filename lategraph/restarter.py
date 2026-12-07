"""A restarter in the style of TIGER (Zhang et al., WWW 2023): a small network that rebuilds a node's memory from its
last k interactions, distilled from the memory of the trained TGN.

LateGraph uses it as the "learned correction" baseline. Rather than recomputing the dependency cone, it gives each
edited node a new memory computed from its corrected neighbour list. That is cheap (one forward pass per node) but only
approximate, and it affects only the restarted nodes (TIGER restarts nodes without tracking what else changed).

    s_hat_n = MLP( sum_j alpha_j * W [ s_{partner_j} || x_{e_j} || phi(now - t_{e_j}) ] ),   alpha = softmax_j(w^T h_j)
"""
import torch
from torch.nn import Linear
from torch_geometric.nn.models.tgn import TimeEncoder

from .memory import RetroactiveTGNMemory
from .neighbors import TimeOrderedNeighborStore


class Restarter(torch.nn.Module):
    """The restarter described in the module docstring. It rebuilds a node's memory from the node's row of the
    neighbour store, as an attention-weighted sum over its last k interactions followed by an MLP, and is trained by
    ``train_restarter``."""

    def __init__(self, memory_dim: int, msg_dim: int, time_dim: int = 100, hidden: int = 200):
        """Sets up the time encoder, the attention score and projection of each interaction, and the MLP that outputs
        a memory of ``memory_dim``."""
        super().__init__()
        self.time_enc = TimeEncoder(time_dim)
        width = memory_dim + msg_dim + time_dim
        self.score = Linear(width, 1)
        self.proj = Linear(width, hidden)
        self.out = torch.nn.Sequential(torch.nn.ReLU(), Linear(hidden, hidden), torch.nn.ReLU(), Linear(hidden, memory_dim))

    def forward(self, nodes, mem: torch.Tensor, store: TimeOrderedNeighborStore, events, now: int):
        """Rebuilt memories of ``nodes``, computed from their rows of the neighbour store (an empty row yields a zero
        memory)."""
        e_id, nbr = store.e_id[nodes], store.nbr[nodes]                    # shape [B, K]
        filled = e_id >= 0
        e_safe, n_safe = e_id.clamp(min=0), nbr.clamp(min=0)
        dt = (now - events.t[e_safe]).clamp(min=0).to(mem.dtype)
        h = torch.cat([mem[n_safe], events.msg[e_safe].to(mem.dtype), self.time_enc(dt.view(-1)).view(*dt.shape, -1)], -1)
        logits = self.score(h).squeeze(-1).masked_fill(~filled, float("-inf"))
        weights = torch.softmax(logits, dim=1).nan_to_num(0.0) * filled
        regenerated = self.out((weights.unsqueeze(-1) * self.proj(h)).sum(1))
        return torch.where(filled.any(1, keepdim=True), regenerated, torch.zeros_like(regenerated))


def train_restarter(model, S, table, epochs=3, batch_size=200, lr=1e-3, seed=0, log=print):
    """Distil the restarter from the trained TGN on the history (training and validation events): after each batch,
    it has to reproduce, from their last k neighbours, the new memories of the nodes the batch updated (MSE loss)."""
    torch.manual_seed(seed)
    restarter = Restarter(model.memory.memory_dim, S.msg_dim)
    optimizer = torch.optim.Adam(restarter.parameters(), lr=lr)
    for epoch in range(epochs):
        mem = RetroactiveTGNMemory.from_trained(model.memory, table)
        store = TimeOrderedNeighborStore(S.src, S.dst, S.t, S.num_nodes, model.cfg.n_neighbors)
        total, count = 0.0, 0
        for begin in range(0, S.test0, batch_size):
            ev = torch.arange(begin, min(begin + batch_size, S.test0))
            nodes, _, _ = mem.choose(ev)
            mem.apply(ev)
            store.insert(ev)
            if begin < batch_size * 20:             # ignore the start, while the memories are still empty
                continue
            loss = torch.nn.functional.mse_loss(restarter(nodes, mem.memory, store, table, int(S.t[ev].max())),
                                                mem.memory[nodes])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * nodes.numel()
            count += nodes.numel()
        log(f"restarter epoch {epoch + 1}: distillation MSE {total / max(count, 1):.4f} (memory variance "
            f"{float(mem.memory[mem.memory.abs().sum(1) > 0].var()):.4f})")
    restarter.eval()
    return restarter
