from itertools import pairwise

import torch


def test_combined_score_prioritizes_forward() -> None:
    from train_fidelity import combined_score

    result = {
        "forward_source": 0.8,
        "forward_target": 0.2,
        "self_forward": 0.01,
        "background_forward": 0.02,
        "reverse_target": 0.7,
        "reverse_source": 0.3,
        "self_reverse": 0.02,
        "background_reverse": 0.04,
    }
    expected_forward = 0.8 - 0.5 * (0.2 + 0.01 + 0.02)
    expected_reverse = 0.7 - 0.5 * (0.3 + 0.02 + 0.04)
    assert abs(combined_score(result, 0.7) - (0.7 * expected_forward + 0.3 * expected_reverse)) < 1e-12
    assert combined_score(result, 1.0) == expected_forward


def test_fidelity_weights_and_lr() -> None:
    from train_fidelity import MIN_LR_FACTOR, lr_factor, weights_for_fidelity

    weights = weights_for_fidelity()
    assert weights["id"] == 3.6
    assert weights["dino"] == 2.25
    values = [lr_factor(i, 100) for i in range(101)]
    assert abs(values[0] - 1.0) < 1e-9
    assert abs(values[-1] - MIN_LR_FACTOR) < 1e-9
    assert all(a >= b - 1e-12 for a, b in pairwise(values))


def test_vertical_expression_gradient_unchanged() -> None:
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
    assert expression_loss(target, target, region) == 0
