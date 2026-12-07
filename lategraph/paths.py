"""Where files are kept.

Big files (downloaded data and model checkpoints) go under ``LATEGRAPH_HOME``, by default ``~/.cache/lategraph``,
which keeps the repository small; the results of the runs are small JSON files stored in the repository itself, under
``results/``.
"""
import os
from pathlib import Path

HOME = Path(os.environ.get("LATEGRAPH_HOME", Path.home() / ".cache" / "lategraph"))
DATA = HOME / "data"
JODIE_ROOT = DATA / "jodie"          # layout of PyG's JODIEDataset: <root>/<name>/raw/<name>.csv
SEC_ROOT = DATA / "sec_form4"        # parquet files of the point-in-time view: <root>/pit/knowledge_year=YYYY/*.parquet
CKPT = HOME / "checkpoints"
REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
REPORT = REPO / "report"             # numbers, LaTeX tables and figures produced by the scripts


def ensure_dirs():
    """Make the folders for data, checkpoints and results if they do not exist yet."""
    for folder in (DATA, JODIE_ROOT, SEC_ROOT, CKPT, RESULTS):
        folder.mkdir(parents=True, exist_ok=True)
