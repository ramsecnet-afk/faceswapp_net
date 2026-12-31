"""Costo pareado de serializar Autograd en el paso sintético del diagnóstico."""

import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "p0"))

import runtime_p0 as rt  # noqa: E402  # pyright: ignore[reportMissingImports]
import trainer  # noqa: E402  # pyright: ignore[reportMissingImports]


def run(model, serialized: bool) -> dict:
    torch.cuda.synchronize()
    start = perf_counter_ns()
    autograd_mode = torch.autograd.grad_mode.set_multithreading_enabled(False)
    if serialized:
        with autograd_mode:
            result = model.step(200)
    else:
        result = model.step(200)
    torch.cuda.synchronize()
    return {"serialized": serialized, "ms": (perf_counter_ns() - start) / 1e6,
            "g_norm": result["g_norm"], "d_norm": result["d_norm"]}


def main() -> None:
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    rt.base.seed_all(20261231)
    model = trainer.Trainer(2)
    for _ in range(6):
        run(model, False)
        run(model, True)
    rows = []
    for pair in range(12):
        order = (False, True) if pair % 2 == 0 else (True, False)
        for serialized in order:
            row = run(model, serialized)
            row["pair"] = pair
            rows.append(row)
    plain = [r["ms"] for r in rows if not r["serialized"]]
    serial = [r["ms"] for r in rows if r["serialized"]]
    paired = []
    for pair in range(12):
        selected = {r["serialized"]: r["ms"] for r in rows if r["pair"] == pair}
        paired.append(selected[True] - selected[False])
    out = {
        "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
        "threads": torch.get_num_threads(), "pairs": 12, "warmups_per_mode": 6,
        "calendario": 200, "optimizer_steps": 0,
        "median_default_ms": median(plain), "median_serialized_ms": median(serial),
        "median_delta_ms": median(paired), "rows": rows,
        "source_sha256": {str(p.relative_to(BASE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__), BASE.parent / "p0/trainer.py",
                                    BASE.parent / "p0/runtime_p0.py")},
    }
    with Path("serialized_autograd.json").open("x") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
    print(out["median_default_ms"], out["median_serialized_ms"], out["median_delta_ms"])


if __name__ == "__main__":
    main()
