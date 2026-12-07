"""SEC Form 4 as a temporal graph with two clocks (the point-in-time "insider-trading" data from ZipLime, Apache-2.0).

One row of the point-in-time table is one disclosed insider transaction:
  occurrence time  t = event_date (the trade date, to the day)
  arrival time     a = knowledge_date (EDGAR acceptance, in seconds, UTC): when the market could learn of it
  src = reporting insider (CIK), dst = issuer (CIK); edge features = transaction code, derivative flag, size, role
Amendments (Form 4/A) are genuine edits: a row whose amendment_status is 'amended' replaces an earlier row
(supersedes_transaction_id), so on its arrival the old version has to be deleted and the new one inserted.

The split follows the occurrence date: training 2023-01-01..2024-12-31, validation 2025-01-01..2025-03-31, test
2025-04-01..2025-09-30. The history (training and validation) holds only the final, corrected version of each
transaction, while the test period keeps every version with its own arrival time, so that policies can be compared
under the real delays and amendments.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import paths
from .data import EventStream

CODES = ["A", "M", "S", "F", "P", "D", "J", "C", "G"]           # all other transaction codes are mapped to "other"
ROLES = ["Director", "Other Officer", "CEO", "CFO", "President", "10pct_owner", "COO", "Chair", "Other"]
SPLITS = dict(start="2023-01-01", val="2025-01-01", test="2025-04-01", end="2025-10-01")
COLS = ["operation", "event_date", "knowledge_date", "issuer_cik", "insider_cik", "primary_role", "transaction_code",
        "shares", "price", "transaction_value", "is_10b5_1", "is_derivative", "transaction_id", "logical_transaction_id",
        "revision", "supersedes_transaction_id", "amendment_status", "accession_number"]


def read_pit(root=None) -> pd.DataFrame:
    """Load the point-in-time parquet files of SEC Form 4 (the columns in ``COLS``) into one DataFrame."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = Path(root or paths.SEC_ROOT)
    files = sorted(glob.glob(str(root / "pit" / "knowledge_year=*" / "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no PIT parquet files under {root}/pit (see scripts/prepare_data.py)")
    return pa.concat_tables([pq.read_table(f, columns=COLS) for f in files]).to_pandas()


def edge_features(df: pd.DataFrame, stats=None):
    """The 25-dimensional edge features: a one-hot transaction code (including "other"), the derivative flag, shares,
    price and value on a log scale and standardised with the training statistics ``stats`` (computed here when None),
    a one-hot role, and the 10b5-1 plan flag (yes / no / unknown). Returns the features together with the statistics."""
    code = df.transaction_code.fillna("").to_numpy()
    code_onehot = np.stack([code == c for c in CODES] + [~np.isin(code, CODES)], 1).astype(np.float32)
    role = df.primary_role.fillna("Other").to_numpy()
    role_onehot = np.stack([role == r for r in ROLES], 1).astype(np.float32)
    plan = df.is_10b5_1.to_numpy()
    plan_flags = np.stack([plan == True, plan == False], 1).astype(np.float32)        # noqa: E712 (None means neither)
    sizes = np.stack([np.log1p(np.abs(df.shares.fillna(0).to_numpy())),
                      np.log1p(np.abs(df.price.fillna(0).to_numpy())),
                      np.log1p(np.abs(df.transaction_value.fillna(0).to_numpy()))], 1).astype(np.float32)
    if stats is None:
        stats = (sizes.mean(0), sizes.std(0) + 1e-6)
    sizes = (sizes - stats[0]) / stats[1]
    derivative = df.is_derivative.fillna(False).to_numpy().astype(np.float32)[:, None]
    return np.concatenate([code_onehot, derivative, sizes, role_onehot, plan_flags], 1), stats


def build_sec_stream(root=None, splits=SPLITS) -> EventStream:
    """Build the two-clock SEC Form 4 stream of the module docstring from the point-in-time files: insiders and
    issuers become nodes, with occurrence and arrival times, edge features, the split by occurrence date and, in
    ``extra``, the amendments of the test period."""
    df = read_pit(root)
    df = df[df.operation == "UPSERT"]                                  # amendments marked UNRESOLVED are dropped
    df = df[df.amendment_status != "unchanged"]                        # a Form 4/A that only repeats a row adds nothing
    df["occ"] = pd.to_datetime(df.event_date).astype("datetime64[s]").astype(np.int64)
    df["arr"] = df.knowledge_date.dt.tz_convert(None).astype("datetime64[s]").astype(np.int64)
    bounds = {k: int(pd.Timestamp(v).value // 10**9) for k, v in splits.items()}
    df = df[(df.occ >= bounds["start"]) & (df.occ < bounds["end"]) & (df.arr >= df.occ)]
    df = df[df.insider_cik.notna() & df.issuer_cik.notna()].copy()    # some rows lack the reporting owner's CIK
    df["insider_cik"] = df.insider_cik.astype(str)
    df["issuer_cik"] = df.issuer_cik.astype(str)
    # amendment chain: which row each amended row replaces
    df["is_amend"] = df.amendment_status == "amended"
    row_of_tid = pd.Series(np.arange(len(df)), index=df.transaction_id.to_numpy())
    row_of_tid = row_of_tid[~row_of_tid.index.duplicated()]
    df["sup_pos"] = df.supersedes_transaction_id.map(row_of_tid).fillna(-1).astype(np.int64).to_numpy()
    has_old = df.is_amend.to_numpy() & (df.sup_pos.to_numpy() >= 0)
    # before the test period, only the final version of each transaction is kept
    superseded = np.zeros(len(df), bool)
    superseded[df.sup_pos.to_numpy()[has_old]] = True
    in_history = df.occ.to_numpy() < bounds["test"]
    df["edit"] = has_old                     # amended rows whose old version is outside the window count as late events
    df = df[~(in_history & superseded)].copy()
    # node ids: insiders who are not issuers come first, then all issuers (destinations form one contiguous range)
    issuers = np.sort(df.issuer_cik.unique())
    insiders = np.sort(np.setdiff1d(df.insider_cik.unique(), issuers))
    node_id = {c: i for i, c in enumerate(insiders)}
    node_id.update({c: len(insiders) + i for i, c in enumerate(issuers)})
    df["src"] = df.insider_cik.map(node_id).astype(np.int64)
    df["dst"] = df.issuer_cik.map(node_id).astype(np.int64)
    df["rowid"] = np.arange(len(df))
    # order: occurrence day, then arrival time (deterministic within a day)
    df = df.sort_values(["occ", "arr", "rowid"], kind="stable").reset_index(drop=True)
    t = torch.from_numpy(df.occ.to_numpy())
    val0, test0 = int((df.occ < bounds["val"]).sum()), int((df.occ < bounds["test"]).sum())
    _, stats = edge_features(df.iloc[:val0])
    features, _ = edge_features(df, stats)
    # amendments of the test period as (new version, replaced version), in the new event ids
    position_of_tid = pd.Series(np.arange(len(df)), index=df.transaction_id.to_numpy())
    position_of_tid = position_of_tid[~position_of_tid.index.duplicated()]
    amend_new, amend_old = [], []
    for i in np.flatnonzero(df.edit.to_numpy()):
        j = position_of_tid.get(df.supersedes_transaction_id.iat[i], None)
        if j is not None and i >= test0 and j >= test0:
            amend_new.append(i)
            amend_old.append(int(j))
    days = df.occ.to_numpy()
    day_starts = np.r_[0, np.flatnonzero(days[1:] != days[:-1]) + 1]
    day_ends = np.r_[day_starts[1:], len(df)]
    S = EventStream(name="sec", src=torch.from_numpy(df.src.to_numpy()), dst=torch.from_numpy(df.dst.to_numpy()), t=t,
                    msg=torch.from_numpy(features), num_nodes=len(node_id), dst_min=len(insiders),
                    dst_max=len(node_id) - 1, val0=val0, test0=test0, arrival=torch.from_numpy(df.arr.to_numpy()))
    S.extra = dict(day_bounds=[(int(a), int(b)) for a, b in zip(day_starts, day_ends)],
                   amend_new=torch.tensor(amend_new, dtype=torch.long), amend_old=torch.tensor(amend_old, dtype=torch.long),
                   n_insiders=len(insiders), n_issuers=len(issuers), splits=splits,
                   transaction_code=df.transaction_code.fillna("").to_numpy(),
                   is_derivative=df.is_derivative.fillna(False).to_numpy())
    return S


def load_sec_stream(cache=True) -> EventStream:
    """Load the SEC Form 4 stream from its cache file, or build it with ``build_sec_stream`` and cache it."""
    path = paths.SEC_ROOT / "processed_stream.pt"
    if cache and path.exists():
        return EventStream(**torch.load(path, weights_only=False))
    S = build_sec_stream()
    if cache:
        torch.save(dict(name=S.name, src=S.src, dst=S.dst, t=S.t, msg=S.msg, num_nodes=S.num_nodes, dst_min=S.dst_min,
                        dst_max=S.dst_max, val0=S.val0, test0=S.test0, arrival=S.arrival, extra=S.extra), path)
    return S
