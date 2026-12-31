import numpy as np


def test_closed_eye_and_mouth() -> None:
    from expressions import ratios

    p = np.zeros((478, 2))
    p[133, 0] = p[362, 0] = 10
    p[263, 0] = 20
    p[291, 0] = 20
    assert ratios(p)[:3] == (0, 0, 0)
    p[14, 1] = 4
    assert ratios(p)[2] == 0.2


def test_tight_local() -> None:
    from tight import attenuate

    base = np.ones((64, 64), np.float32) * 0.6
    labels = np.full(base.shape, 24)
    assert np.array_equal(attenuate(base, labels), base)
    for label in (26, 27, 28):
        labels[22:42, 22:42] = label
        out = attenuate(base, labels)
        assert 0 <= out[32, 32] < 0.001
        assert out[32, 14] == base[32, 14]
        assert (out <= base).all()


def test_discriminator_boundary() -> None:
    from train_e4 import train_d

    assert not any(train_d(i) for i in range(65))
    assert all(train_d(i) for i in (65, 80, 819))


def test_local_expression_gradient() -> None:
    import torch
    from train_e4 import expression_loss

    fake = torch.zeros(1, 3, 32, 32, requires_grad=True)
    target = torch.zeros_like(fake)
    target[:, :, 16:] = 1
    region = torch.zeros(1, 1, 32, 32)
    region[:, :, 12:20, 12:20] = 1
    loss = expression_loss(fake, target, region)
    assert loss > 0
    loss.backward()
    assert fake.grad is not None and fake.grad.abs().sum() > 0
    assert fake.grad[:, :, :, :10].abs().sum() == 0
    assert expression_loss(target, target, region) == 0
    assert expression_loss(fake, target, region * 0) == 0


def test_temporal_compensation() -> None:
    from evaluate import temporal

    zero = np.zeros((64, 64), np.uint8)
    mask = np.ones_like(zero)
    assert temporal([zero, zero], [zero, zero + 12], mask, mask) == [0, 12]
