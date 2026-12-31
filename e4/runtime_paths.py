"""Rutas configurables por línea de comandos para los experimentos E4-E9.

Los valores se calculan a partir de la raíz del repositorio y pueden
sobrescribirse con opciones comunes (``--root``, ``--pretrained-dir``,
``--arc-root``, ``--target-video``, ``--crop-root``, ``--inputs-dir``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def add_path_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Añade las opciones de rutas comunes a un parser existente."""
    group = parser.add_argument_group("rutas")
    group.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT,
        help="Directorio raíz con los datos y versiones (por defecto la raíz del repositorio).",
    )
    group.add_argument(
        "--pretrained-dir",
        type=Path,
        default=None,
        help="Carpeta con adaface/, dinov2-large/, seg/ y face_landmarker.task.",
    )
    group.add_argument(
        "--arc-root",
        type=Path,
        default=None,
        help="Carpeta de modelos insightface (por defecto ./models/insightface bajo --root).",
    )
    group.add_argument(
        "--target-video",
        type=Path,
        default=None,
        help="Video destino autorizado (por defecto ./inputs/target.mp4 bajo --root).",
    )
    group.add_argument(
        "--crop-root",
        type=Path,
        default=None,
        help="Carpeta con recortes source/ y target/ (por defecto ./inputs/crops).",
    )
    group.add_argument(
        "--inputs-dir",
        type=Path,
        default=None,
        help="Carpeta de insumos adicionales (por defecto ./inputs).",
    )
    return parser


def parse_common(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    add_path_arguments(parser)
    args, _ = parser.parse_known_args(argv)
    return args


def _resolve(value: Path | None, default: Path) -> Path:
    path = value.expanduser() if value is not None else default
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


COMMON = parse_common()
ROOT = _resolve(COMMON.root, PROJECT_ROOT)
PRETRAINED = _resolve(COMMON.pretrained_dir, ROOT / "pretrained")
TARGET_VIDEO = _resolve(COMMON.target_video, ROOT / "inputs" / "target.mp4")
CROP_ROOT = _resolve(COMMON.crop_root, ROOT / "inputs" / "crops")
INPUTS_DIR = _resolve(COMMON.inputs_dir, ROOT / "inputs")
ARC_ROOT = _resolve(COMMON.arc_root, ROOT / "models" / "insightface")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _configure_optional_modules() -> None:
    """Ajusta las rutas globales de módulos históricos congelados sin editarlos."""
    try:
        import review_video
    except ImportError:
        return
    review_video.ROOT = ROOT
    review_video.RUN = ROOT / "controlled"
    review_video.TARGET = str(TARGET_VIDEO)


def configure_train_joint() -> None:
    """Configura las rutas globales que usa ``e5/train_joint.py`` al importarse."""
    import train_joint

    train_joint.ROOT = ROOT
    train_joint.OUT = ROOT / "version5"
    train_joint.DATA = CROP_ROOT


_configure_optional_modules()
