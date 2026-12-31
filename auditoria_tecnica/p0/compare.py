"""Misma semilla y datos, dos políticas de precisión."""

import json
from pathlib import Path

import probe

if __name__ == "__main__":
    results = {}
    for mode in ("fp32", "bf16", "bf16_head_fp32"):
        row = probe.check(mixed=mode != "fp32", head_fp32=mode == "bf16_head_fp32")
        results[mode] = row
        print(mode, row["generator_output"], row["relative_sum_error"],
              row["relative_ablation_error"], row["terms"]["dino"])
    with Path("precision.json").open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
    assert results["bf16_head_fp32"]["passes_ieee_limits"]
