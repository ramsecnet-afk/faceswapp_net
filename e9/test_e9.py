import pytest
import torch

import train


def test_split_excludes_boundary_and_copies():
    rows = [(1, "a"), (25, "b"), (79, "c"), (84, "d"), (85, "b"), (90, "e")]
    assert train.split(rows, 100) == ([0, 2], [4, 5])
    with pytest.raises(ValueError):
        train.split([(0, "a"), (90, "a")], 100)


def test_warmup_and_dino():
    assert train.active(0) == (False, False, True)
    assert train.active(65) == (True, False, False)
    assert train.active(80) == (True, False, True)
    assert train.active(81) == (True, True, False)


def test_selection():
    assert train.select(0.6, 0.5, 4) == (0.6, 0, True)
    assert train.select(0.500001, 0.5, 4) == (0.5, 5, False)
    with pytest.raises(ValueError):
        train.select(float("nan"), 0.5, 4)


def test_real_loop_synthetic_inputs():
    from trainer import Trainer

    train.base.seed_all(20261231)
    t = Trainer(2)
    for key in ("opt_g", "opt_d"):
        t.components[key].state.clear()
    data = {}
    for role, n in zip(train.ROLES, [7, 11], strict=True):
        data[role + "_images"] = torch.rand(n, 3, 256, 256) * 1.8 - .9
        mask = torch.zeros(n, 1, 256, 256)
        mask[:, :, 30:210, 30:210] = 1
        data[role + "_masks"] = data[role + "_regions"] = mask
    ids = list(torch.nn.functional.normalize(torch.randn(2, 512, device="cuda"), dim=1))
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        for i in (0, 65, 84):
            row = train.update(i, t.components, t.streams, data, ids, t.ada, t.dino, t.weights)
            assert ("dino" in row["norms"]) == (i % 4 == 0)
            assert ("adv" in row["norms"]) == (i > 80)
            assert (row["grad_d"] > 0) == (i >= 65)
            assert row["grad_g"] > 0
