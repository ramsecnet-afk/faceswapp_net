"""Regresión numérica sin optimizadores ni muestras de personas."""

import pytest
import torch
from torch import nn

import contracts


class TinyTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3, 4, bias=False, dtype=torch.float64)

    def forward(self, x):
        t = nn.functional.normalize(self.layer(x), dim=-1)
        return [t @ t.transpose(-1, -2)]


def test_derivative_and_isolation():
    torch.manual_seed(31)
    teacher = TinyTeacher().eval().requires_grad_(False)
    x, y, a, b = [torch.randn(2, 5, 3, dtype=torch.double, requires_grad=True) for _ in range(4)]

    def objective(f, r):
        return contracts.paired_gram(teacher, f, r, a, b, 0.7)

    assert torch.autograd.gradcheck(objective, (x, y), eps=1e-6, atol=1e-6, rtol=1e-4)
    loss = objective(x, y)
    with torch.no_grad():
        expected = 0.7 * (teacher(x)[0] - teacher(a)[0]).abs().mean()
        expected += 0.3 * (teacher(y)[0] - teacher(b)[0]).abs().mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert x.grad is not None and y.grad is not None
    assert x.grad.norm() > 0 and y.grad.norm() > 0
    assert a.grad is None and b.grad is None
    assert all(p.grad is None for p in teacher.parameters())


def test_rejects_unfrozen_teacher():
    x = torch.ones(2, 3, 3, dtype=torch.double, requires_grad=True)
    with pytest.raises(ValueError, match="profesor"):
        contracts.paired_gram(TinyTeacher(), x, x, x, x)


def test_disconnected_zero_and_nonfinite_are_distinct():
    w = torch.tensor(3.0, requires_grad=True)
    other = torch.tensor(4.0, requires_grad=True)
    terms = {"detached": w.detach(), "unrelated": other**2, "zero": w * 0,
             "active": w**2, "bad": w * float("nan"), "infinite_grad": (w - 3).sqrt()}
    stats = contracts.gradients(terms, w)
    assert stats["detached"] == stats["unrelated"] == "disconnected"
    assert stats["bad"] == stats["infinite_grad"] == "nonfinite"
    assert stats["zero"] == "zero"
    active = stats["active"]
    assert isinstance(active, torch.Tensor) and active.item() == 6
    assert w.grad is None
    terms["active"].backward()
    assert isinstance(w.grad, torch.Tensor) and w.grad.item() == 6


def test_paired_denominators():
    result = contracts.paired_metrics([0.01, 0.02, 0.1, 0.2], {
        "A": [0.01, None, 0.03, 0.2], "B": [0.1, 0.02, 0.1, float("nan")]}, 0.04)
    assert result["indices"] == [0, 2]
    assert (result["total"], result["valid"], result["closed"], result["open"]) == (4, 2, 1, 1)
    assert result["models"]["A"]["true_closed"] == 1
    assert result["models"]["A"]["false_closed"] == 1
    assert result["models"]["A"]["mae"] == pytest.approx(0.035)
    assert result["models"]["B"]["true_closed"] == 0
    assert result["models"]["B"]["false_closed"] == 0


def test_undefined_metrics():
    out = contracts.paired_metrics([0.2, 0.2], {"A": [0.1, 0.1]}, 0.04)
    assert out["models"]["A"]["recall"] is None
    assert out["models"]["A"]["correlation"] is None
    with pytest.raises(ValueError):
        contracts.paired_metrics([0.1], {"A": [None]}, 0.04)
    with pytest.raises(ValueError):
        contracts.paired_metrics([0.1], {"A": []}, 0.04)
