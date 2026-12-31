"""Regresiones sintéticas: ningún dato de los videos es necesario."""

import cv2
import numpy as np
import pytest
import torch

import apply_hybrid_swap as render
import review_video as review
import train_hybrid as t


def test_split_gaps_and_full_batches() -> None:
    assert hasattr(t, "partition")
    train, val, test = t.partition(378)
    assert [len(train), len(val), len(test)] == [242, 52, 52]
    assert val.start - train.stop == test.start - val.stop == 16
    assert test.stop == 378
    with pytest.raises(ValueError):
        t.partition(32)
    stream = t.batches(len(train), 8)
    indices = torch.cat([next(stream) for _ in range(820)])
    assert indices.max() == 241 and indices.min() == 0
    assert indices[:242].unique().numel() == 242


def test_canonical_geometry_and_translation() -> None:
    assert hasattr(t, "canonical")
    x = torch.zeros(1, 3, 256, 256)
    x[:, :, 142:144, 128:130] = 1
    view = t.canonical(x)
    reduced = torch.nn.functional.avg_pool2d(view, 2)
    assert reduced[0, 0, 71, 56] == 1 and reduced[0, 0].sum() == 1
    kp = torch.tensor([[0.5, 0.5]])
    shifted, points = t.translate(view, kp, 1, 9)
    assert shifted[0, 0, 138, 116] == 1
    torch.testing.assert_close(points[0, 0], torch.tensor([116.0, 108.0]) / 224)


def test_area_and_empty_mask() -> None:
    assert hasattr(t, "masked_mean")
    x = torch.full((2, 3, 10, 10), 0.5)
    mask = torch.zeros_like(x[:, :1])
    for n in (1, 5, 10):
        mask[0, :, :, :n] = 1
        assert t.masked_mean(x, mask).item() == 0.5
    assert t.masked_mean(x, mask * 0).item() == 0
    assert t.masked_mean(x, 1 - mask * 0).item() == 0.5


def test_background_gradient_after_flip() -> None:
    assert hasattr(t, "augment")
    x = torch.zeros(1, 3, 16, 16)
    x[..., :6] = 1
    image, _, mask = t.augment(x, x, x[:, :1], True)
    assert torch.equal(image[:, :1], mask) and mask[..., -6:].min() == 1
    fake = image.clone().requires_grad_(True)
    assert t.masked_mean(fake.abs(), 1 - mask) == 0
    t.masked_mean(fake + 1, 1 - mask).backward()
    assert fake.grad is not None and fake.grad[..., -6:].max() == 0
    assert fake.grad[..., :-6].min() > 0


def test_grad_diagnostics_preserve_backward_and_active_mean() -> None:
    assert hasattr(t, "diagnose")
    w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    for _ in range(2):
        w.grad = None
        terms = {"id": w.sum(), "dino": -2 * w.sum()}
        stats = t.diagnose(terms, w)
        assert stats["grad_cos/id_vs_dino"] == pytest.approx(-1)
        assert stats["grad_norm_w/dino"] == pytest.approx(8**0.5)
        (terms["id"] + terms["dino"]).backward()
        torch.testing.assert_close(w.grad, -torch.ones_like(w))
    assert t.averages({"dino": 4.0, "g": 8.0}, 4, 1) == {"dino": 4.0, "g": 2.0}


def test_ema_and_ramp() -> None:
    assert hasattr(t, "update_ema")
    a, b = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    with torch.no_grad():
        a.weight.zero_()
        b.weight.fill_(1)
    for step in range(50):
        t.update_ema(a, b, step)
    assert abs(a.weight.item() - 1) < 1e-5
    assert [t.ramp(i) for i in (0, 80, 140, 200, 820)] == [0.0, 0.0, 0.5, 1.0, 1.0]


def test_lab_feather_preserves_skin_and_exterior() -> None:
    assert hasattr(render, "compose_lab")
    frame = np.full((256, 256, 3), (130, 165, 220), np.uint8)
    mask = np.zeros((256, 256), np.float32)
    mask[40:216, 40:216] = 1
    mask = cv2.GaussianBlur(mask, (0, 0), 6)
    fake = (frame.astype(float) + 50).clip(0, 255).astype(np.uint8)
    out = render.compose_lab(frame.copy(), (np.eye(2, 3), mask, frame, fake))
    assert np.array_equal(out[:10], frame[:10]) and out[120, 120, 0] > 130
    assert np.abs(np.diff(out[120].astype(float), axis=0)).max() <= 3
    delta = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(float) - cv2.cvtColor(
        frame, cv2.COLOR_BGR2LAB
    )
    assert np.abs(delta[..., 1:]).max() < 5


def test_track_distractor_and_soft_gain() -> None:
    assert hasattr(render, "track")
    p = np.array([[0, 0], [60, 0], [30, 20], [10, 40], [50, 40]], np.float32)
    result = render.track([p * 0.3 + 100, p + 8], p)
    assert result is not None and np.all((result > p) & (result < p + 8))
    assert render.track([], p) is None
    assert render.track([p + 150], p) is None
    assert 0 < render.gain(0.11) < render.gain(0.15) == 1


def test_windows_include_skips_and_gaps() -> None:
    assert hasattr(review, "window")
    bounds = {"train": [0.0, 1.0], "val": [2.0, 3.0], "test": [4.0, 5.0]}
    assert [review.window(i / 2, bounds) for i in (1, 3, 5, 7, 9)] == [
        "train",
        "gap",
        "val",
        "gap",
        "test",
    ]
    assert review.counts([0, 1, 2, 1]) == {"attempted": 4, "skipped_frames": 2}


def test_selection_uses_validation_only_and_requires_completion() -> None:
    assert hasattr(review, "candidate")
    rows = [
        {
            "epoch": i,
            "step": 41 * i,
            "dino_steps": 11 if i % 4 == 1 else 10,
            "validation": {
                "raw": {"score": 0.1, "samples": 52},
                "ema": {"score": 0.6 if i == 4 else 0.2, "samples": 52},
            },
        }
        for i in range(1, 21)
    ]
    assert review.candidate(rows) == (0.6, 4, "ema")
    with pytest.raises(ValueError):
        review.candidate(rows[:-1])
    rows[0]["validation"]["raw"]["samples"] = 51
    with pytest.raises(ValueError):
        review.candidate(rows)


def test_balance_bounded_and_no_adversarial_change() -> None:
    assert hasattr(review, "balance")
    weights = {"dino": 1.5, "id": 2.2, "adv": 0.12, "self": 5.0, "color": 6.0}
    norms = {"dino": 0.01, "id": 1.0, "adv": 0.1, "self": 1.0, "color": 10.0}
    out = review.balance(weights, norms)
    assert out["adv"] == 0.12 and out["self"] == 5
    assert out["dino"] == 2.25 and out["color"] == 4.5 and out["id"] == 2.2


def test_robustness_perturbations_leave_input_intact() -> None:
    assert hasattr(review, "perturb")
    tile = np.zeros((160, 160, 3), np.uint8)
    tile[80, 80] = 255
    jpeg, blur = review.perturb(tile)
    assert jpeg.shape == blur.shape == tile.shape
    assert not np.array_equal(jpeg, tile) and blur.max() < 255 and tile.max() == 255


def test_summary_never_mixes_windows() -> None:
    assert hasattr(review, "segment_stats")
    rows = [
        {"window": k, "src": [s], "tgt": [0.3], "chroma": [3.0], "mouth": [0.1]}
        for k, s in [("train", 1.0), ("gap", 0.6), ("test", 0.2)]
    ]
    stats = review.segment_stats(rows, "test", 0)
    assert (
        stats["samples"] == 1
        and stats["src_median"] == 0.2
        and stats["closer_to_src"] == 0
    )
    assert stats["mouth_correlation"] is None


def test_lab_ignores_light_outside_mask() -> None:
    face = np.full((256, 256, 3), 110, np.uint8)
    mask = np.zeros((256, 256), np.float32)
    mask[80:176, 80:176] = 1
    fake = face.copy()
    fake[mask == 0] = 250
    out = render.compose_lab(face.copy(), (np.eye(2, 3), mask, face, fake))
    assert np.abs(out.astype(float) - face).max() <= 2


def test_selection_rejects_empty_epoch() -> None:
    rows = [
        {
            "epoch": i,
            "step": 41 * i,
            "dino_steps": 11 if i % 4 == 1 else 10,
            "validation": {"raw": {"samples": 52, "score": 0.8}},
        }
        for i in range(1, 21)
    ]
    rows[9]["validation"] = {}
    with pytest.raises(ValueError):
        review.candidate(rows)


def test_windows_real_frame_rate() -> None:
    assert hasattr(review, "timeline")
    assert review.timeline([0.0, 0.4, 1.2], 25.0) == [0, 10, 30]
    with pytest.raises(ValueError):
        review.timeline([0.4, 0.401], 25.0)


def test_render_binding_and_coverage() -> None:
    assert hasattr(review, "verify_manifest")
    m = {
        "checkpoint": "weight",
        "video": "target",
        "output": "out",
        "cache": "cache",
        "lab": True,
        "adaptive": False,
        "frames": 3,
        "skipped": [1],
    }
    assert review.verify_manifest(
        m, "weight", "target", "out", "cache", True, False, 3
    ) == {1}
    for key in ("checkpoint", "video", "output", "cache", "lab", "adaptive", "frames"):
        with pytest.raises(ValueError):
            review.verify_manifest(
                {**m, key: None}, "weight", "target", "out", "cache", True, False, 3
            )
