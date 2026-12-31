from itertools import pairwise

import torch


def test_regional_loss_requires_edges_and_grad() -> None:
    from train_refine import regional_loss

    fake = torch.zeros(1, 3, 32, 32, requires_grad=True)
    target = torch.zeros_like(fake)
    target[:, :, 16:] = 1
    region = torch.zeros(1, 1, 32, 32)
    region[:, :, 12:20, 12:20] = 1
    loss = regional_loss(fake, target, region)
    assert loss > 0
    loss.backward()
    assert fake.grad is not None and fake.grad.abs().sum() > 0
    assert regional_loss(target, target, region) == 0
    assert regional_loss(fake, target, region * 0) == 0


def test_cosine_schedule_starts_high_and_decays() -> None:
    from train_refine import MIN_LR_FACTOR, lr_factor

    values = [lr_factor(i, 100) for i in range(101)]
    assert abs(values[0] - 1.0) < 1e-9
    assert abs(values[-1] - MIN_LR_FACTOR) < 1e-9
    assert all(a >= b - 1e-12 for a, b in pairwise(values))


def test_ema_continues_from_trained_base() -> None:
    from train_refine import ema_step

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

    ema, gen = Tiny(), Tiny()
    with torch.no_grad():
        gen.weight.fill_(1.0)
    ema_step(ema, gen, 1932, 0)
    assert 0 < float(ema.weight) < 0.02
    for _ in range(200):
        ema_step(ema, gen, 1932, 1)
    assert float(ema.weight) > 0.5


def test_refine_weights_increase_identity_and_detail() -> None:
    from train_refine import weights_for_refine

    weights = weights_for_refine()
    assert weights["id"] == 4.0
    assert weights["dino"] == 2.4
    assert len(weights) == 8
