"""Training (lategraph/train.py): recalibrating the decoder on the memories it will be used with, and the frozen time
encoder."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lategraph.model import TGNConfig                                # noqa: E402 (after the path setup)
from lategraph.train import train_tgn                                # noqa: E402 (after the path setup)
from test_core import synthetic_stream                               # noqa: E402 (after the path setup)


def quiet(message):
    """A training log that stays silent."""


def test_recalibration_trains_on_the_memories_of_use(tmp_path):
    """With freeze_memory, the decoder is trained on the memories as they are used (in eval order): after validation,
    the recalibrated checkpoint's memory (the 'carried' one) equals bit for bit the memory rebuilt from the history
    in eval order, and the memory updater keeps its weights (together with the time encoder it shares)."""
    S = synthetic_stream(E=2050, users=40, items=20)
    assert S.val0 % 200 != 0                         # the final training batch is shorter than the rest
    first, _ = train_tgn(S, TGNConfig(), epochs=1, seed=0, threads=1, log=quiet)
    start = {name: tensor.clone() for name, tensor in first.state_dict().items()}
    recalibrated, _ = train_tgn(S, TGNConfig(), epochs=2, seed=0, threads=1, log=quiet, init_state=start,
                                freeze_memory=True, ckpt_path=tmp_path / "recal.pt")
    saved = torch.load(tmp_path / "recal.pt", weights_only=False)["state"]
    for name, tensor in start.items():
        if name.startswith("memory.") and name.split(".")[1] in ("gru", "time_enc", "msg_s_module", "msg_d_module"):
            assert torch.equal(saved[name], tensor), name
    memory = recalibrated.memory
    memory.eval()
    memory.reset_state()
    batches = [(b, min(b + 200, S.val0)) for b in range(0, S.val0, 200)] + \
              [(b, min(b + 200, S.test0)) for b in range(S.val0, S.test0, 200)]
    with torch.no_grad():
        for lo, hi in batches:                       # training events, then validation events, in batches of 200
            events = torch.arange(lo, hi)
            memory.update_state(S.src[events], S.dst[events], S.t[events], S.msg[events])
    assert torch.equal(memory.memory, saved["memory.memory"])
    assert torch.equal(memory.last_update, saved["memory.last_update"])


def test_fixed_time_encoder_is_never_trained():
    """With time_enc='fixed' the geometric frequencies 10^(-9 i / (d - 1)) stay unchanged during training, while
    'geo' starts from them and trains them. In both cases the embedding shares the time encoder of the memory."""
    S = synthetic_stream(E=1500, users=30, items=15)
    for kind, frozen in (("fixed", True), ("geo", False)):
        model, _ = train_tgn(S, TGNConfig(time_enc=kind), epochs=1, seed=0, threads=1, log=quiet)
        weights = model.memory.time_enc.lin.weight.detach().view(-1)
        geometric = 1.0 / 10 ** torch.linspace(0, 9, weights.numel())
        assert torch.equal(weights, geometric) == frozen, kind
        assert model.gnn.time_enc is model.memory.time_enc
