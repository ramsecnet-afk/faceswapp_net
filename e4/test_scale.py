import torch


def test_attention_has_single_residual() -> None:
    from architecture22 import SpatialIdentityAttention

    block = SpatialIdentityAttention(8, 2, 4)
    x = torch.arange(8, dtype=torch.float32).view(1, 8, 1, 1)
    with torch.no_grad():
        for p in block.attention.parameters():
            p.zero_()
        for p in block.ffn.parameters():
            p.zero_()
        block.norm1.weight.zero_()
        out = block(x, torch.zeros(1, 4))
    assert not out.any()


def test_nonnegative_variance() -> None:
    from architecture22 import local_variance

    assert local_variance(torch.tensor([0.001]), torch.tensor([0.1])).item() == 0
    assert local_variance(torch.tensor([5.0]), torch.tensor([2.0])).item() == 1
