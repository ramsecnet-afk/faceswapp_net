"""Dependencias históricas verificadas y utilidades compartidas del diagnóstico."""

import hashlib
import sys
from importlib.metadata import version
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "model3/hybrid_faceswap.py": "0deb402b6833094f9aa9552e3eebb413691ade1aa9f792898e9c453c6949a5e3",
    "model3/review_video.py": "7db366285f9d2fbe79da7df93118443c5694f7641fe823f6cab5c0c3c31a2607",
    "e4/architecture22.py": "43499425386216226b18ad88b3ec28981a0c4d681ebf471dc96cb74adadb432b",
    "e4/train_e4.py": "af4af302b14f3f191d5bf53095afbad6401a5cea8a9c6ce43dfa4ac936eeb60f",
    "e5/train_joint.py": "b2f1f595530654ae8e98bda99ecea7afca11f9b132fa3119120d65002b58243b",
    "controlled/weights.json": "d5eb9661f8042907598777c9ba2b0cabe37a2976d4e3425d330a6c779e3655ed",
}


def verify(path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Contenido inesperado: {path}")


def check_modules() -> None:
    for relative in SOURCES:
        path = ROOT / relative
        if path.suffix == ".py" and path.stem in sys.modules:
            loaded = getattr(sys.modules[path.stem], "__file__", None)
            if not loaded or Path(loaded).resolve() != path:
                raise ImportError(f"Origen incorrecto para {path.stem}: {loaded}")


def load_sources():
    check_modules()
    for relative, expected in SOURCES.items():
        verify(ROOT / relative, expected)
    before = sys.path[:]
    try:
        sys.path[:0] = [str(ROOT / folder) for folder in ("model3", "e4", "e5")]
        import architecture22
        import train_e4
        import train_joint

        check_modules()
        return architecture22, train_e4, train_joint
    finally:
        sys.path[:] = before


def check_versions() -> None:
    for line in Path(__file__).with_name("constraints-pod.txt").read_text().splitlines():
        name, expected = line.split("==")
        actual = version(name)
        if actual != expected:
            raise RuntimeError(f"{name}: {actual}, se esperaba {expected}")


def norm(t: torch.Tensor) -> float:
    return t.detach().double().norm().item()


class FloatHead(torch.nn.Sequential):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            return super().forward(input.float())


check_versions()
net, base, joint = load_sources()
