"""Download every dataset the experiments use.

JODIE Wikipedia, Reddit, MOOC and LastFM come through PyG; the TGB tables of tgbl-review and tgbl-coin and the
point-in-time files of SEC Form 4 come from Hugging Face (the mirror `stanford-star/tgb` and the dataset
`ZipLime/insider-trading`).

  python scripts/prepare_data.py [--only jodie|tgb|coin|sec]

Everything goes to $LATEGRAPH_HOME/data (by default ~/.cache/lategraph/data), about 5 GB in total (the CSV of Reddit
alone is 2.4 GB). The TGB and SEC files are pinned to one dataset revision each, and tgbl-coin is verified against
the SHA-256 recorded by the scale study (results/scale/data_tgbl-coin.json).
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from lategraph import paths                                    # noqa: E402

SEC_REPO = "ZipLime/insider-trading"
SEC_REVISION = "dd96ce005c3e82438a6017ba157357641b80e159"
SEC_YEARS = [2023, 2024, 2025, 2026]
TGB_REVISION = "af2aaea1b75bf58dcc9d01521d0347c89afec878"     # revision used by the scale study
TGB_MIRROR = f"https://huggingface.co/datasets/stanford-star/tgb/resolve/{TGB_REVISION}"


def fetch(url: str, dst: Path):
    """Download ``url`` to ``dst`` unless it exists already; an interrupted download leaves no partial file."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dst)


def jodie():
    """Wikipedia, MOOC, Reddit and LastFM via PyG's JODIEDataset (downloaded and processed when first used)."""
    from torch_geometric.datasets import JODIEDataset
    for name in ("wikipedia", "mooc", "reddit", "lastfm"):
        d = JODIEDataset(str(paths.JODIE_ROOT), name=name)[0]
        print(f"{name}: {d.num_events} events, {d.num_nodes} nodes")


def tgb(name="tgbl-review"):
    """Event and node tables of a TGB dataset (56 MB for tgbl-review); TGB's negative samples are not needed."""
    out = paths.DATA / "tgb" / name / "db"
    for f in ("events.parquet", "nodes.parquet"):
        fetch(f"{TGB_MIRROR}/{name}/db/{f}", out / f)
    from lategraph.data import load
    print(load(name).summary())


def coin():
    """The event table of tgbl-coin (331 MB, 22.8M events, used only by the scale study and the dataset table),
    verified against the SHA-256 recorded by the scale study."""
    rec = json.load(open(REPO / "results" / "scale" / "data_tgbl-coin.json"))
    dst = paths.DATA / "tgb" / "tgbl-coin" / "db" / "events.parquet"
    fetch(f"{TGB_MIRROR}/tgbl-coin/db/events.parquet", dst)
    h = hashlib.sha256()
    with open(dst, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    if h.hexdigest() != rec["sha256"]:
        raise SystemExit(f"tgbl-coin: SHA-256 {h.hexdigest()} differs from the recorded {rec['sha256']}")
    print(f"tgbl-coin: {rec['rows']:,} events, SHA-256 equal to the scale study's")


def sec():
    """Point-in-time parquet files of SEC Form 4 for the knowledge years 2023-2026, followed by the processed
    two-clock stream."""
    for y in SEC_YEARS:
        api = f"https://huggingface.co/api/datasets/{SEC_REPO}/tree/{SEC_REVISION}/data/pit/knowledge_year%3D{y}"
        files = [x["path"] for x in json.load(urllib.request.urlopen(api)) if x["type"] == "file"]
        out = paths.SEC_ROOT / "pit" / f"knowledge_year={y}"
        for p in files:
            fetch(f"https://huggingface.co/datasets/{SEC_REPO}/resolve/{SEC_REVISION}/{p}", out / Path(p).name)
        print(f"SEC knowledge_year={y}: {len(files)} files")
    (paths.SEC_ROOT / "REVISION").write_text(SEC_REVISION)
    from lategraph.sec import load_sec_stream
    print(load_sec_stream().summary())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", choices=["jodie", "tgb", "coin", "sec"], default=None, help="download one source only")
    a = ap.parse_args()
    paths.ensure_dirs()
    for name, fn in (("jodie", jodie), ("tgb", tgb), ("coin", coin), ("sec", sec)):
        if a.only in (None, name):
            fn()
