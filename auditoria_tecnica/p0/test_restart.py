import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(("seed", "batch"), [(20261231, 2), (37, 4)])
def test_restart_replays_gradients(tmp_path: Path, seed: int, batch: int) -> None:
    script = Path(__file__).with_name("trainer.py")
    assert script.is_file(), "Falta el entrenador independiente"
    records = []
    for mode in ("continuous", "restored"):
        prefix = [sys.executable]
        if os.environ.get("P0_COVERAGE") == "1":
            prefix.extend(["-m", "coverage", "run"])
        subprocess.run([*prefix, str(script), mode, str(seed), str(batch)],
                       cwd=tmp_path, check=True)
        records.append(json.loads((tmp_path / f"{mode}.json").read_text()))
    first, second = records
    assert first["pid"] != second["pid"]
    assert first["state"] == second["state"]
    for step, (a, b) in enumerate(zip(first["rows"], second["rows"], strict=True), 200):
        assert a["step"] == b["step"] == step
        assert a["indices"] == b["indices"]
        assert a["draws"] == b["draws"]
        assert a["g_grad_sha256"] == b["g_grad_sha256"]
        assert a["d_grad_sha256"] == b["d_grad_sha256"]
        for name in ("g_norm", "d_norm"):
            assert a[name] == pytest.approx(b[name], rel=1e-5, abs=1e-7)
        assert a["losses"] == pytest.approx(b["losses"], rel=1e-5, abs=1e-7)
        assert a["norms"] == pytest.approx(b["norms"], rel=1e-5, abs=1e-7)
        for row in (a, b):
            assert len(row["norms"]) == (9 if step == 200 else 8)
            assert ("dino" in row["norms"]) == (step == 200)
            assert min(row["norms"].values()) > 0
            assert row["sum_error"] < 1e-4
            if step == 200:
                assert row["ablation_error"] < 1e-3
    assert len(first["rows"]) == 2
