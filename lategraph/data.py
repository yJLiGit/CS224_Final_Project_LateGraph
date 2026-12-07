"""Event streams: a log of timestamped interactions, split by time into training, validation and test periods.

An event ``e = (src_e, dst_e, t_e, x_e)`` records who interacted with what, when (its occurrence time, in seconds)
and with which edge features. Events are sorted by occurrence time, and the position in that order is the event's id.
A second clock can be added afterwards, the arrival time ``a_e >= t_e``: simulated for the JODIE datasets
(``lategraph.delays``) and real for SEC Form 4 (``lategraph.sec``).
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from . import paths


@dataclass
class EventStream:
    """An interaction stream sorted by occurrence time, together with its split by time: the events ``[0, val0)``
    make up the training period, ``[val0, test0)`` the validation period and ``[test0, E)`` the test period. Sources
    are the users and the destinations ``dst_min .. dst_max`` the items; ``arrival`` holds the optional second clock."""
    name: str
    src: torch.Tensor                        # [E] long: each event's source
    dst: torch.Tensor                        # [E] long: each event's destination
    t: torch.Tensor                          # [E] long: occurrence time in seconds, never decreasing
    msg: torch.Tensor                        # [E, F]: the edge features
    num_nodes: int
    dst_min: int                             # destinations (the items) occupy the contiguous ids dst_min .. dst_max
    dst_max: int
    val0: int                                # index of the first validation event
    test0: int                               # index of the first test event
    arrival: Optional[torch.Tensor] = None   # [E] long arrival times, or None while there is no second clock
    extra: dict = field(default_factory=dict)

    @property
    def num_events(self) -> int:
        """Number of events, E."""
        return int(self.src.numel())

    @property
    def msg_dim(self) -> int:
        """Dimension of the edge features."""
        return int(self.msg.size(-1))

    def summary(self) -> dict:
        """Summary of the stream's size: events, nodes, sources and destinations, the feature dimension, and for each
        period its number of events and its length in days."""
        t = self.t.double()
        return dict(name=self.name, events=self.num_events, nodes=self.num_nodes,
                    src_nodes=int(torch.unique(self.src).numel()), dst_nodes=self.dst_max - self.dst_min + 1,
                    msg_dim=self.msg_dim, train=self.val0, val=self.test0 - self.val0, test=self.num_events - self.test0,
                    span_days=float((t.max() - t.min()) / 86400))

    def subset(self, keep: torch.Tensor, name: Optional[str] = None) -> "EventStream":
        """A copy of the stream without the events whose entry in the boolean mask ``keep`` is False. Node ids stay
        as they are, and the split points shift with the remaining events."""
        rows = keep.nonzero().view(-1)
        arrival = None if self.arrival is None else self.arrival[rows]
        return EventStream(name or self.name, self.src[rows], self.dst[rows], self.t[rows], self.msg[rows],
                           self.num_nodes, self.dst_min, self.dst_max, int(keep[:self.val0].sum()),
                           int(keep[:self.test0].sum()), arrival, dict(self.extra))

    def to_temporal_data(self):
        """The stream converted to PyG's ``TemporalData`` (the object ``TemporalDataLoader`` iterates over during
        training)."""
        from torch_geometric.data import TemporalData
        return TemporalData(src=self.src, dst=self.dst, t=self.t, msg=self.msg)


def chronological_split(t: torch.Tensor, val_ratio: float = 0.15, test_ratio: float = 0.15):
    """The split used by PyG's ``TemporalData.train_val_test_split``: validation starts after the 70% quantile of the
    timestamps and test after the 85% quantile. Returns ``(val0, test0)``."""
    val_time, test_time = np.quantile(t.cpu().numpy(), [1. - val_ratio - test_ratio, 1. - test_ratio])
    return int((t <= val_time).sum()), int((t <= test_time).sum())


def load_jodie(name: str, root=None) -> EventStream:
    """Load Wikipedia, Reddit, MOOC or LastFM with PyG's ``JODIEDataset`` (Kumar et al., KDD 2019), with users as
    sources and items as destinations."""
    from torch_geometric.datasets import JODIEDataset
    data = JODIEDataset(str(root or paths.JODIE_ROOT), name=name)[0]
    t = data.t.long()
    assert bool((t[1:] >= t[:-1]).all()), "JODIE events are expected to be sorted by time"
    val0, test0 = chronological_split(t)
    return EventStream(name=name, src=data.src.long(), dst=data.dst.long(), t=t, msg=data.msg.float(),
                       num_nodes=int(data.num_nodes), dst_min=int(data.dst.min()), dst_max=int(data.dst.max()),
                       val0=val0, test0=test0)


# First timestamps of TGB's validation and test periods. tgbl-review: TGB's official dates. tgbl-coin (UTC, seconds):
# TGB's chronological 70/15/15 split (generate_splits: train t <= q70, validation q70 < t <= q85, test t > q85, where
# q70 and q85 are np.quantile over all 22,809,486 timestamps). Here q70 = 2022-09-02 05:23:37 and q85 =
# 2022-09-29 20:11:47 are timestamps of events, and the dates below are the first timestamps after them (the
# val_timestamp and test_timestamp of the mirror's manifest.yaml), so val0 = 15,966,659 and test0 = 19,388,075.
TGB_SPLITS = {"tgbl-review": ("2016-06-03", "2017-03-07"),
              "tgbl-coin": ("2022-09-02T05:24:09", "2022-09-29T20:11:59")}


def load_tgb(name: str, root=None) -> EventStream:
    """A TGB link-prediction dataset (Huang et al., NeurIPS 2023), read from the event table of the Hugging Face
    mirror (``stanford-star/tgb``, ``<root>/<name>/db/events.parquet``), with TGB's split by time and the edge weight
    as the only edge feature. tgbl-review has timestamps to the day and tgbl-coin to the second. In this mirror
    sources and destinations share one id space, and the graph is not bipartite (2.3M of tgbl-review's 4.9M edges
    close an odd cycle), so any node can be a destination: ``dst_min = 0`` and ``dst_max = num_nodes - 1``. The
    processed tensors are cached beside the table (``processed_stream.pt``)."""
    import pyarrow.parquet as pq
    root = Path(root or paths.DATA / "tgb")
    cache = root / name / "processed_stream.pt"
    if cache.exists():
        fields = torch.load(cache, weights_only=False)
    else:
        table = pq.read_table(root / name / "db" / "events.parquet").to_pandas()
        src, dst = table.src_id.to_numpy(), table.dst_id.to_numpy()
        n_nodes = int(max(src.max(), dst.max())) + 1
        t = (table.event_ts.astype("int64").to_numpy() // 10 ** 9).astype(np.int64)
        assert (np.diff(t) >= 0).all()
        val_start, test_start = (int(np.datetime64(day, "s").astype(np.int64)) for day in TGB_SPLITS[name])
        fields = dict(src=torch.from_numpy(src).long(), dst=torch.from_numpy(dst).long(), t=torch.from_numpy(t),
                      msg=torch.from_numpy(table.weight.to_numpy(np.float32)).view(-1, 1), num_nodes=n_nodes,
                      dst_min=0, dst_max=n_nodes - 1, val0=int(np.searchsorted(t, val_start)),
                      test0=int(np.searchsorted(t, test_start)))
        torch.save(fields, cache)
    return EventStream(name=name, **fields)


def load(name: str) -> EventStream:
    """Load a stream by its name: ``wikipedia``, ``reddit``, ``mooc`` and ``lastfm`` (JODIE), ``tgbl-...`` (TGB) or
    ``sec`` (SEC Form 4)."""
    if name in ("wikipedia", "reddit", "mooc", "lastfm"):
        return load_jodie(name)
    if name.startswith("tgbl-"):
        return load_tgb(name)
    if name.startswith("sec"):
        from .sec import load_sec_stream
        return load_sec_stream()
    raise ValueError(name)


class BatchGrid:
    """The steps of the deployed (test) period.

    Step ``j`` spans the occurrence times ``[T_j, T_{j+1})``. Like PyG's TGN evaluation, the grid places a step
    boundary every ``bq`` test events (``T_j`` is the time of test event ``j * bq``), but an event's step is decided
    by its *time* rather than its position: ``step(e) = max{j : T_j <= t_e}``. A late, deleted or amended event thus
    stays in the same step, which is what makes repair well defined (the target memory is computed with the "same
    batching").
    """

    def __init__(self, t: torch.Tensor, start: int, bq: int, max_steps: Optional[int] = None):
        """Steps of ``bq`` events each, starting at event ``start`` (no more than ``max_steps``), every step
        beginning at the time of its first event."""
        remaining = t.numel() - start
        n_steps = (remaining + bq - 1) // bq
        if max_steps is not None:
            n_steps = min(n_steps, max_steps)
        starts = [int(t[start + j * bq]) for j in range(n_steps)]
        last_covered = min(start + n_steps * bq, t.numel()) - 1           # the final test event covered by the steps
        end = int(t[last_covered]) + 1
        self.T = torch.tensor(starts + [max(end, starts[-1] + 1)], dtype=torch.long)
        self.J, self.bq, self.start = n_steps, bq, start

    @classmethod
    def from_boundaries(cls, T):
        """A grid with given step boundaries ``T_0 < T_1 < ... < T_J``, for instance one step per calendar day."""
        grid = cls.__new__(cls)
        grid.T = torch.as_tensor(T, dtype=torch.long)
        grid.J, grid.bq, grid.start = int(grid.T.numel() - 1), None, None
        return grid

    def step_of_time(self, tt: torch.Tensor) -> torch.Tensor:
        """Step of every occurrence time (-1 before the first step, J after the last one)."""
        return torch.searchsorted(self.T, tt.contiguous(), right=True) - 1

    def receipt_step(self, arrival: torch.Tensor, own_step: torch.Tensor) -> torch.Tensor:
        """For each event, the first step whose predictions may use it: the first ``j`` with ``T_j > a_e``, but never
        before the step that follows the event's own step."""
        first_after_arrival = torch.searchsorted(self.T, arrival.contiguous(), right=True)
        return torch.maximum(first_after_arrival, own_step + 1)
