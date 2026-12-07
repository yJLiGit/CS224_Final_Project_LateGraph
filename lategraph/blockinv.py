"""Block-invariant memory updates: bit-exact repair for the price of plain exact repair.

BLAS may round a row of a float32 matrix product differently depending on how many rows the call holds (and on how it
splits the call over threads). Plain exact repair recomputes only the dependency cone's rows, a handful per step, and
copies the rest from the journal, whereas a model that never saw the deleted events computes every step with all of its
remaining rows. The two can therefore disagree in the last bits, which a strong attacker can rank. Batch-exact repair
(``repair("exact", batch_exact=True)``) sidesteps this by recomputing each visited step completely, which is nearly as
expensive as a replay.

``BlockInvariantTGNMemory`` removes the cause. It computes every memory update, during normal processing, during the
warm-up and during repair, in a single kernel call whose row count is a multiple of ``block``: the updates are padded
with copies of the first one, and the padded results are thrown away. A row's result then depends on its own inputs
only, not on the other rows of the call or on their number (tests/test_blockinv.py and scripts/run_blockinv.py check
this with 1, 2 and 4 threads; it is a property of the kernel library, so check it again on the serving machine). Plain
exact repair, which still recomputes only the cone, then equals replay and a never-seen model bit for bit, in float32
too. The function the model computes is unchanged; only the rounding during normal processing differs.

    mem = BlockInvariantTGNMemory.from_trained(tgn.memory, events)     # in place of RetroactiveTGNMemory
    mem.block = 64                                                     # one block size for everything
"""
import torch

from .memory import RetroactiveTGNMemory


class BlockInvariantTGNMemory(RetroactiveTGNMemory):
    """A ``RetroactiveTGNMemory`` that computes its updates in blocks of a fixed shape (see the module docstring)."""

    block = 64        # rows per kernel call; keep it (and the thread count) the same in normal processing and in repair

    def copy_state_from(self, other):
        """Like ``RetroactiveTGNMemory.copy_state_from``, and also copies the block size of ``other``."""
        super().copy_state_from(other)
        if isinstance(other, BlockInvariantTGNMemory):
            self.block = other.block
        return self

    @torch.no_grad()
    def compute_update(self, nodes, other, eid, mem=None, lu=None, return_msg=False):
        """The update F for a batch of (node, partner, event) triples, computed in one call that is padded to a
        multiple of ``self.block`` rows with copies of the first row. Returns the same tensors as
        ``RetroactiveTGNMemory.compute_update``."""
        n, block = nodes.numel(), int(self.block)
        padding = (-n) % block
        if n == 0 or padding == 0:
            return super().compute_update(nodes, other, eid, mem, lu, return_msg)
        nodes, other, eid = (torch.cat([x, x[:1].expand(padding)]) for x in (nodes, other, eid))
        return tuple(x[:n] for x in super().compute_update(nodes, other, eid, mem, lu, return_msg))
