"""Two facts about the data quoted in the text: the duration of one evaluation step (200 test events) on each JODIE
dataset, and how late the SEC Form 4 filings of the test period come in. Writes results/step_lengths.json.

  python scripts/step_lengths.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lategraph import paths                         # noqa: E402
from lategraph.data import BatchGrid, load          # noqa: E402

out = {}
for name in ("wikipedia", "reddit", "mooc", "lastfm"):
    S = load(name)
    grid = BatchGrid(S.t, S.test0, 200)
    out[name] = dict(steps=grid.J, minutes_per_step=float((grid.T[-1] - grid.T[0]) / grid.J / 60))
    print(name, out[name])
sec = load("sec")
delay_days = (sec.arrival[sec.test0:] - sec.t[sec.test0:]).double() / 86400       # delay: filing date minus trade date
out["sec"] = dict(lag_median_days=float(delay_days.median()), lag_p99_days=float(delay_days.quantile(0.99)),
                  lag_over4_frac=float((delay_days > 4).double().mean()), test_events=int(sec.num_events - sec.test0))
print("sec", out["sec"])
json.dump(out, open(paths.RESULTS / "step_lengths.json", "w"), indent=1)
