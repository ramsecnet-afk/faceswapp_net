"""Detectar omisiones de Adam/EMA y divergencias tras restaurar en otro proceso."""

import json
import subprocess
import sys
from pathlib import Path


def test_eight_updates(tmp_path: Path) -> None:
    script = Path(__file__).with_name("trainer.py")
    runs = []
    for mode in ("continuous", "restored"):
        subprocess.run([sys.executable, str(script), mode, "20261231", "2"],
                       cwd=tmp_path, check=True)
        result = json.loads((tmp_path / f"{mode}.json").read_text())
        assert result["meta"]["optimizer_steps"] == 3
        assert result["state"]["g"] != result["state"]["ema"]
        previous = result["state"]
        assert len(result["rows"]) == 5
        for i, row in enumerate(result["rows"], 4):
            assert row["step"] == 196 + i
            assert row["norms"]["adv"] > 0
            assert ("dino" in row["norms"]) == (i % 4 == 0)
            assert row["sum_error"] < 1e-4
            if i % 4 == 0:
                assert row["ablation_error"] < 1e-3
            for name in ("g", "d", "ema", "opt_g", "opt_d"):
                assert previous[name] != row["after"][name], (i, name)
            assert row["after"]["counts"] == [i, i]
            previous = row["after"]
        runs.append(result)
    assert runs[0].pop("pid") != runs[1].pop("pid")
    assert runs[0] == runs[1]
