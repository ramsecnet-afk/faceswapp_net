import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

import continuation
import runtime_p0 as rt


def test_runtime_rejects_shadow_and_drift(tmp_path, monkeypatch) -> None:
    before = list(sys.path)
    assert Path(rt.joint.__file__ or "").resolve() == rt.ROOT / "e5/train_joint.py"
    monkeypatch.setitem(sys.modules, "review_video", ModuleType("review_video"))
    with pytest.raises(ImportError, match="review_video"):
        rt.load_sources()
    assert sys.path == before
    path = tmp_path / "weights.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="weights.json"):
        rt.verify(path, "0" * 64)


@pytest.mark.parametrize("bad", [[-1], [7], [1, 1], [0.5], [[1]]])
def test_corrupt_pending_rejected_before_restore(tmp_path, bad) -> None:
    model = torch.nn.Linear(1, 1)
    path = tmp_path / "state.pt"
    stream = rt.joint.Stream(7, 2)
    continuation.save_state(path, {"g": model}, [stream], {})
    data = torch.load(path, weights_only=True)
    data["streams"] = [(7, 2, torch.tensor(bad))]
    torch.save(data, path)
    model.reset_parameters()
    before = model.weight.detach().clone()
    with pytest.raises(ValueError, match="pendientes"):
        continuation.restore_state(path, {"g": model}, [stream])
    assert torch.equal(before, model.weight)


def test_mismatched_stream_rejected(tmp_path) -> None:
    path = tmp_path / "state.pt"
    continuation.save_state(path, {}, [rt.joint.Stream(7, 2)], {})
    with pytest.raises(ValueError, match="incompatible"):
        continuation.restore_state(path, {}, [rt.joint.Stream(7, 4)])
