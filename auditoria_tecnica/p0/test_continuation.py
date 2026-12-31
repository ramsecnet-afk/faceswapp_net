import random

import numpy as np
import torch
from torch import nn

import continuation as contracts
from runtime_p0 import joint


def test_active_schedule_preserves_both_branches() -> None:
    class Teacher(nn.Module):
        def forward(self, x):
            return [x.square()]

    teacher = Teacher().eval().requires_grad_(False)
    x, y = (torch.randn(3, 3, requires_grad=True) for _ in range(2))
    assert contracts.perceptual(201, teacher, x, y, y, x) is None
    loss = contracts.perceptual(200, teacher, x, y, y, x)
    assert loss is not None
    for grad in torch.autograd.grad(loss, (x, y)):
        assert grad[:2].norm() > 0 and grad[2].norm() == 0


def test_resume_matches_uninterrupted(tmp_path) -> None:
    streams = [joint.Stream(11, 4), joint.Stream(7, 4)]
    models = {key: nn.Linear(3, 2).cuda() for key in ("g", "d", "ema")}
    opt = torch.optim.Adam(models["g"].parameters(), lr=0.003)
    for param in models["g"].parameters():
        opt.state[param] = dict(step=torch.tensor(7.), exp_avg=torch.ones_like(param),
                                exp_avg_sq=torch.ones_like(param))
    components = {**models, "optimizer": opt}

    def sample():
        indices = [s.next().tolist() for s in streams]
        x = torch.rand(4, 3, device="cuda") + random.random() + np.random.rand()
        return indices, [m(x).square().mean().item() for m in models.values()]

    sample()
    path = tmp_path / "resume.pt"
    meta = {"step": 7, "best": 0.5, "patience": 3}
    contracts.save_state(path, components, streams, meta)
    expected = [sample() for _ in range(8)]
    for model in models.values():
        model.reset_parameters()
    opt.state.clear()
    opt.param_groups[0]["lr"] = 0.1
    assert contracts.restore_state(path, components, streams) == meta
    assert opt.param_groups[0]["lr"] == 0.003
    assert all(opt.state[p]["exp_avg"].eq(1).all() for p in models["g"].parameters())
    assert [sample() for _ in range(8)] == expected
