import torch


def test_forward_score_formula() -> None:
    from train_forward import forward_score

    result = {
        "forward_source": 0.8,
        "forward_target": 0.2,
        "self_forward": 0.01,
        "background_forward": 0.02,
    }
    assert abs(forward_score(result) - (0.8 - 0.5 * (0.2 + 0.01 + 0.02))) < 1e-12


def test_forward_weights_keep_e5_recipe() -> None:
    from train_forward import weights_for_forward

    weights = weights_for_forward()
    assert weights["id"] == 3.3
    assert weights["dino"] == 2.25
    assert len(weights) == 8


def test_expression_gradient_forward() -> None:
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
