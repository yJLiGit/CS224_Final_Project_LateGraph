"""The usage example in README.md runs unchanged and does what its comments claim (on the synthetic stream of the
unit tests): exact repair of the block-invariant memory matches, bit for bit, a memory that never saw the deleted
events."""
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from lategraph.blockinv import BlockInvariantTGNMemory                # noqa: E402 (after the path setup)
from test_core import build, synthetic_stream                         # noqa: E402 (after the path setup)


def readme_example() -> str:
    """The first Python code block in README.md."""
    return re.search(r"```python\n(.*?)```", (ROOT / "README.md").read_text(), re.S).group(1)


def test_readme_example_runs_and_repairs_exactly():
    """Execute the README block with a TGN, its event table and one step of test events, then check the repaired
    memory against one that processed the same history and step without the deleted events."""
    S = synthetic_stream(E=3000, seed=0)
    model, grid, table, step, test = build(S, steps=20, bq=30, seed=0)
    step_events = test[step[test] == 0]
    user = int(S.src[step_events[0]])
    user_events = step_events[S.src[step_events] == user]                 # all events of one user in that step
    ns = dict(tgn=model, events=table, stream=S, step_events=step_events, user_events=user_events,
              n_id=torch.arange(S.num_nodes))
    exec(readme_example(), ns)
    never = BlockInvariantTGNMemory.from_trained(model.memory, table)
    never.warmup(0, S.test0)
    never.advance(step_events[~torch.isin(step_events, user_events)])
    assert ns["stats"].changed_nodes >= 1            # some memory changed (no later step reads it)
    assert torch.equal(ns["memories"], never.memory) and torch.equal(ns["last_update"], never.last_update)
