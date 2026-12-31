"""Coste pareado de dos remuestreos antialias con retorno de gradiente a CUDA."""

import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from torch import Tensor
from torch.nn import functional as F


def resize(x: Tensor, side: int, host: bool) -> tuple[Tensor, Tensor]:
    view = x.cpu() if host else x
    for size in (side, 112):
        view = F.interpolate(view, (size, size), mode="bilinear", align_corners=False, antialias=True)
    out = view.to(x.device)
    loss = out.square().mean()
    return out.detach(), torch.autograd.grad(loss, x)[0]


def measure(batch: int, side: int, bounded: bool = True) -> dict:
    x = torch.randn(batch, 3, 224, 224, device="cuda", requires_grad=True)
    if bounded:
        x = x.detach().tanh().requires_grad_(True)
    reference, grad = resize(x, side, False)
    result, cpu_grad = resize(x, side, True)
    mismatches = int((~torch.isclose(reference, result, rtol=1e-4, atol=1e-5)).sum())
    relative = ((cpu_grad - grad).norm() / grad.norm()).item()
    assert relative < 1e-4
    samples: list[list[float]] = [[], []]
    for i in range(26):
        for host in (bool(i % 2), not bool(i % 2)):
            torch.cuda.synchronize()
            start = perf_counter_ns()
            resize(x, side, host)
            torch.cuda.synchronize()
            if i >= 6:
                samples[int(host)].append((perf_counter_ns() - start) / 1e6)
    gpu, cpu = samples
    return {
        "batch": batch, "side": side, "bounded": bounded, "mismatches": mismatches,
        "elements": result.numel(), "gpu_ms": gpu, "cpu_roundtrip_ms": cpu,
        "gpu_median_ms": median(gpu), "cpu_median_ms": median(cpu),
        "paired_delta_ms": median(b - a for a, b in zip(gpu, cpu, strict=True)),
        "gradient_relative_error": relative, "max_output_error": (reference - result).abs().max().item(),
    }


if __name__ == "__main__":
    torch.manual_seed(37)
    torch.set_num_threads(2)
    rows = []
    for bounded in (False, True):
        torch.manual_seed(37)
        rows.extend(measure(batch, side, bounded) for batch in (2, 4, 8) for side in (80, 96, 128, 160))
    record = {"torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
              "threads": torch.get_num_threads(), "seed": 37, "rows": rows}
    with Path("resize.json").open("x") as stream:
        json.dump(record, stream, allow_nan=False, indent=2)
    for row in rows:
        print(row["bounded"], row["batch"], row["side"], row["mismatches"], *(round(row[k], 5) for k in
              ("gpu_median_ms", "cpu_median_ms", "paired_delta_ms")), row["gradient_relative_error"])
