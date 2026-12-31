"""Objetivo bidireccional y estado entre lotes completos."""

import random
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

import contracts


def perceptual(step: int, teacher: nn.Module, f: Tensor, r: Tensor,
               target: Tensor, source: Tensor) -> Tensor | None:
    if step % 4:
        return None
    loss = contracts.paired_gram(teacher, f[:2], r[:2], target[:2], source[:2])
    if not loss.requires_grad:
        raise RuntimeError("DINO desconectado")
    return loss


def save_state(path: Path, components: dict, streams: list, meta: dict) -> None:
    name, keys, *tail = np.random.get_state()
    state = {
        "version": 1, "meta": meta,
        "components": {k: v.state_dict() for k, v in components.items()},
        "streams": [(s.size, s.batch, s.pending.clone()) for s in streams],
        "python": random.getstate(), "numpy": (name, keys.tolist(), tail),
        "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
    }
    with path.open("xb") as handle:
        torch.save(state, handle)


def restore_state(path: Path, components: dict, streams: list) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["version"] != 1 or state["components"].keys() != components.keys()
            or len(state["cuda"]) != torch.cuda.device_count()
            or [(s.size, s.batch) for s in streams] != [item[:2] for item in state["streams"]]):
        raise ValueError("Estado incompatible")
    for size, _, pending in state["streams"]:
        if (not isinstance(pending, Tensor) or pending.dtype != torch.long
                or pending.ndim != 1 or pending.numel() >= size
                or (pending < 0).any() or (pending >= size).any()
                or pending.unique().numel() != pending.numel()):
            raise ValueError("Índices pendientes inválidos")
    for key, component in components.items():
        component.load_state_dict(state["components"][key])
    for stream, (_, _, pending) in zip(streams, state["streams"], strict=True):
        stream.pending = pending
    name, keys, tail = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *tail))
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])
    return state["meta"]
