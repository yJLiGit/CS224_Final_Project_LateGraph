"""A temporal neighbour store that keeps each node's last k interactions by occurrence time, and supports deletion.

PyG's ``LastNeighborLoader`` remembers, for each node, the k interactions that were *inserted* last. Once events can
arrive late, that is the wrong meaning of "most recent": a late event would evict neighbours that happened after it.
This store instead keeps the k incident events with the largest occurrence key ``(t_e, e)``, so what it holds depends
only on *which* events were inserted, never on their order. Events can also be taken out, and the affected rows are then
refilled from the node's older events.

It is used exactly like ``LastNeighborLoader``: ``store(n_id) -> (n_id, edge_index, e_id)``, with ``edge_index =
[neighbour, centre]`` in local indices.
"""
import numpy as np
import torch

_KEY_SHIFT = 22                            # any event id below 2^22 fits within one time unit of the key


def event_keys(t: torch.Tensor) -> torch.Tensor:
    """A strict total order of events: by occurrence time, then by event id (ids already follow time order)."""
    return t.long() * (1 << _KEY_SHIFT) + torch.arange(t.numel(), dtype=torch.long)


def _rank_newest_first(group: torch.Tensor, key: torch.Tensor):
    """Order the entries by ``group`` and, within a group, from the newest (largest ``key``) to the oldest. Returns
    this order and each ordered entry's rank within its group (0 for the newest)."""
    newest_first = torch.sort(key, descending=True, stable=True).indices
    order = newest_first[torch.sort(group[newest_first], stable=True).indices]
    grouped = group[order]
    group_size = torch.bincount(grouped)
    group_start = torch.cumsum(group_size, 0) - group_size
    return order, torch.arange(order.numel()) - group_start[grouped]


class TimeOrderedNeighborStore:
    """Each node's last k neighbours by occurrence time (see the module docstring). A node holds the k incident events
    with the largest ``(time, id)`` key, regardless of the order of insertion, and events can be removed. It is built
    and filled differently from PyG's ``LastNeighborLoader`` but called in the same way:

        store = TimeOrderedNeighborStore(src, dst, t, num_nodes, size=10)
        store.insert(events)                  # any order: only the set of held events matters
        store.remove(deleted)                 # rows are refilled from the node's older events
        n_id, edge_index, e_id = store(nodes) # as LastNeighborLoader(nodes): edge_index = [neighbour, centre]

    Rows: ``e_id``, ``nbr`` and ``ekey``, each ``[num_nodes, k]``, newest first, with -1 in empty slots."""

    def __init__(self, src: torch.Tensor, dst: torch.Tensor, t: torch.Tensor, num_nodes: int, size: int = 10):
        """Empty rows with ``size`` slots for each of the ``num_nodes`` nodes, over the events given by ``src``,
        ``dst`` and ``t``."""
        self.src, self.dst, self.N, self.K = src, dst, num_nodes, size
        self.key = event_keys(t)
        self.E = src.numel()
        empty = lambda: torch.full((num_nodes, size), -1, dtype=torch.long)
        self.e_id, self.nbr, self.ekey = empty(), empty(), empty()
        self.alive = torch.zeros(self.E, dtype=torch.bool)       # the events currently held
        self._csr = None                                          # incident events per node (made at first removal)
        self._assoc = torch.empty(num_nodes, dtype=torch.long)    # scratch space: global to local node index

    # ------------------------------------------------------------------------------------------------ internals
    def clone(self):
        """A copy that can change independently: rows and the set of held events are copied, while the event arrays
        and the incident-event index are shared."""
        copy = TimeOrderedNeighborStore.__new__(TimeOrderedNeighborStore)
        copy.__dict__.update(self.__dict__)
        copy.e_id, copy.nbr, copy.ekey, copy.alive = self.e_id.clone(), self.nbr.clone(), self.ekey.clone(), self.alive.clone()
        copy._assoc = torch.empty(self.N, dtype=torch.long)
        return copy

    def _node_csr(self):
        """All incident event ids of each node, sorted by key from oldest to newest, as ``(row pointers, event
        ids)``. Built once and used to refill rows after removals."""
        if self._csr is None:
            node = torch.cat([self.src, self.dst]).numpy()
            event = np.concatenate([np.arange(self.E), np.arange(self.E)])
            order = np.lexsort((self.key.numpy()[event], node))
            node, event = node[order], event[order]
            counts = np.zeros(self.N + 1, dtype=np.int64)
            np.add.at(counts, node + 1, 1)
            self._csr = (np.cumsum(counts), event)
        return self._csr

    # ------------------------------------------------------------------------------------------------ insert and remove
    def insert(self, ev: torch.Tensor):
        """Insert the events ``ev`` (events already held are skipped); every endpoint keeps its k newest incident
        events."""
        if ev.numel():
            ev = ev[~self.alive[ev]]
        if ev.numel() == 0:
            return
        self.alive[ev] = True
        centre = torch.cat([self.src[ev], self.dst[ev]])
        other = torch.cat([self.dst[ev], self.src[ev]])
        eid = torch.cat([ev, ev])
        key = self.key[eid]
        nodes, row_of = torch.unique(centre, return_inverse=True)
        k = self.K
        # for each touched node, its k newest new entries, newest first ...
        order, rank = _rank_newest_first(row_of, key)
        top = rank < k
        order, rank = order[top], rank[top]
        rows = row_of[order]
        fresh_key, fresh_eid, fresh_nbr = (torch.full((nodes.numel(), k), -1, dtype=torch.long) for _ in range(3))
        fresh_key[rows, rank], fresh_eid[rows, rank], fresh_nbr[rows, rank] = key[order], eid[order], other[order]
        # ... merged with the node's current row, keeping the k largest keys
        merged_key = torch.cat([self.ekey[nodes], fresh_key], 1)
        best = merged_key.topk(k, dim=1).indices
        self.ekey[nodes] = merged_key.gather(1, best)
        self.e_id[nodes] = torch.cat([self.e_id[nodes], fresh_eid], 1).gather(1, best)
        self.nbr[nodes] = torch.cat([self.nbr[nodes], fresh_nbr], 1).gather(1, best)

    def remove(self, ev: torch.Tensor):
        """Remove the events ``ev`` (events not held are skipped) and refill their endpoints' rows from older events
        that the store still holds."""
        if ev.numel():
            ev = ev[self.alive[ev]]
        if ev.numel() == 0:
            return
        self.alive[ev] = False
        pointer, incident = self._node_csr()
        held = self.alive.numpy()
        for node in torch.unique(torch.cat([self.src[ev], self.dst[ev]])).tolist():
            events = incident[pointer[node]:pointer[node + 1]]               # from the oldest
            newest = events[held[events]][-self.K:][::-1]                    # keep the k largest keys, newest first
            row_eid = torch.full((self.K,), -1, dtype=torch.long)
            row_key, row_nbr = row_eid.clone(), row_eid.clone()
            if len(newest):
                chosen = torch.from_numpy(newest.copy())
                row_eid[:len(newest)] = chosen
                row_key[:len(newest)] = self.key[chosen]
                row_nbr[:len(newest)] = torch.where(self.src[chosen] == node, self.dst[chosen], self.src[chosen])
            self.e_id[node], self.ekey[node], self.nbr[node] = row_eid, row_key, row_nbr

    def reset(self):
        """Drop every event."""
        for rows in (self.e_id, self.nbr, self.ekey):
            rows.fill_(-1)
        self.alive.zero_()

    def rebuild_from(self, alive: torch.Tensor):
        """Clear the store, then insert every event selected by the boolean mask ``alive`` (a store missing some
        events)."""
        self.reset()
        events = alive.nonzero().view(-1)
        for begin in range(0, events.numel(), 50000):
            self.insert(events[begin:begin + 50000])

    # ------------------------------------------------------------------------------------------------ lookups
    def __call__(self, n_id: torch.Tensor):
        """Same as PyG's ``LastNeighborLoader(n_id)``: the nodes ``n_id`` plus their stored neighbours (sorted and
        unique), the (neighbour, centre) edges among them in local indices, and the event id of each edge."""
        e_id, nbr = self.e_id[n_id], self.nbr[n_id]
        filled = e_id >= 0
        centre = n_id.view(-1, 1).expand_as(e_id)[filled]
        nbr, e_id = nbr[filled], e_id[filled]
        all_id = torch.cat([n_id, nbr]).unique()
        self._assoc[all_id] = torch.arange(all_id.numel())
        return all_id, torch.stack([self._assoc[nbr], self._assoc[centre]]), e_id
