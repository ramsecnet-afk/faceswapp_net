"""Utilidades compartidas por los handlers serverless de RunPod.

La configuración se lee de ``configs/config.yaml`` en la raíz del repositorio.
Las rutas relativas se resuelven respecto a esa raíz; en un pod se puede usar
``--config``/variable de configuración propia o editar el YAML para apuntar a
``/runpod-volume``.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import resolve_config_paths

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Carga la configuración YAML activa y resuelve sus rutas relativas."""
    config_path = pathlib.Path(path) if path is not None else CONFIG_PATH
    with open(config_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    return resolve_config_paths(cfg)


def reject_remote_downloads(payload: dict[str, Any]) -> None:
    """Rechaza descargas remotas antes de leer configuración o tocar el disco."""
    if payload.get("video_url") or payload.get("people_url"):
        raise ValueError("Descargas remotas deshabilitadas")


def validate_person(person: Any) -> str:
    """Valida que el identificador solo contenga letras, números y espacios."""
    if not isinstance(person, str) or not person.replace(" ", "").isalnum():
        raise ValueError("Identificador inválido")
    return person
