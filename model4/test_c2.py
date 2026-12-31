"""Controles sobre la salida real en model4/paired/diagnostico.json."""

import json
from pathlib import Path


def results() -> dict:
    path = Path(__file__).parent / "paired" / "diagnostico.json"
    return json.loads(path.read_text())


def test_no_oral_pixels_leave_mask_unchanged() -> None:
    rows = [r for r in results()["por_fila"] if r["oral_px"] == 0]
    assert rows
    for row in rows:
        assert row["modified_mask_mean"] == row["base_mask_mean"]


def test_same_pairs_including_luminance_reference() -> None:
    data = results()
    values = data["boca_valores"]
    assert "A" in values
    assert len(data["cuadros"]) == len(set(data["cuadros"])) == 13
    for key in ("A", "C", "C2a", "C2b", "C2ab"):
        pairs = [
            (a, b) for a, b in zip(values["original"], values[key], strict=True)
            if a is not None and b is not None
        ]
        assert len(pairs) == sum(x is not None for x in values["original"]) == 11
        mae = sum(abs(a - b) for a, b in pairs) / len(pairs)
        assert abs(data["boca_13"][key]["mae"] - mae) < 1e-8
