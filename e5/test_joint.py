import random

import torch


def test_probe_indices_are_unique_and_cover_ends() -> None:
    from train_joint import probe_indices

    indices = probe_indices(549)
    assert len(indices) == 52 and len(indices.unique()) == 52
    assert int(indices.min()) == 0 and int(indices.max()) == 548


def test_expression_calibration_ratio() -> None:
    from train_joint import calibrate_expression

    fake = torch.ones(1, 1, 4, 4, requires_grad=True)
    layer = torch.nn.Conv2d(1, 1, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    output = layer(fake)
    identity = output.sum()
    expression = (output * 1.0).sum()
    ratio = calibrate_expression(identity, expression, layer.weight, 0.2)
    assert abs(ratio - 0.2) < 1e-5


def test_flip_keeps_all_arrays_aligned(monkeypatch) -> None:
    from train_joint import make_flip

    t = torch.arange(2 * 1 * 2 * 3.0).reshape(2, 1, 2, 3)
    s = t + 100
    tm = t > 2
    sm = s > 105
    tr = t < 5
    sr = s > 110
    monkeypatch.setattr(random, "random", lambda: 0.25)
    *flipped, = make_flip(t, s, tm, sm, tr, sr)
    for original, result in zip((t, s, tm, sm, tr, sr), flipped, strict=True):
        assert torch.equal(result, original.flip(3))


def test_early_stop_requires_min_epochs_and_patience() -> None:
    from train_joint import MIN_EPOCHS, PATIENCE, should_stop

    assert not should_stop(MIN_EPOCHS - 1, PATIENCE)
    assert not should_stop(MIN_EPOCHS, PATIENCE - 1)
    assert should_stop(MIN_EPOCHS, PATIENCE)


def test_attenuate_only_reduces_oral_area() -> None:
    import numpy as np
    from render_final import attenuate

    base = np.full((64, 64), 0.8, np.float32)
    labels = np.zeros((64, 64), np.uint8)
    labels[20:40, 20:40] = 26
    result = attenuate(base, labels)
    assert result.shape == base.shape
    assert (result <= base + 1e-6).all()
    assert result[30, 30] < 0.1
    assert result[0, 0] == base[0, 0]


def test_encoder_keeps_audio_and_sets_size() -> None:
    from pathlib import Path

    from render_final import encoder_command

    command = encoder_command(Path("/tmp/x.mp4"), 640, 360, "30000/1001", Path("/tmp/in.mp4"))
    assert "640x360" in command
    assert command[command.index("-r") + 1] == "30000/1001"
    index = command.index("-c:a")
    assert command[index + 1] == "copy"
    assert command[command.index("-map") + 1] == "0:v:0"
    assert command[command.index("-map", command.index("-map") + 1) + 1] == "1:a:0"
    shifted = encoder_command(
        Path("/tmp/x.mp4"), 640, 360, "30000/1001", Path("/tmp/in.mp4"), 0.066
    )
    assert shifted[shifted.index("-itsoffset") + 1] == "0.066000"
