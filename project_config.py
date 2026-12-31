"""Configuración portable y resolución de rutas para Faceswapp Net.

Todas las rutas relativas de ``configs/config.yaml`` se resuelven respecto a la
raíz del repositorio. Cualquier persona puede sobrescribirlas con opciones de
línea de comandos (``--config``, ``--video``, ``--output-dir``, etc.).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
PATH_KEYS = (
    "people_dir",
    "video_input",
    "output_root",
    "dataset_root",
    "weights_dir",
)


def resolve_path(
    value: str | Path | None,
    default: str | Path | None = None,
    *,
    base: Path = PROJECT_ROOT,
) -> Path | None:
    """Convierte una ruta relativa en absoluta respecto de ``base``."""
    if value is None:
        value = default
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def resolve_config_path(path: str | Path | None = None) -> Path:
    """Devuelve la ruta de configuración indicada o la del repositorio."""
    if path is None:
        return DEFAULT_CONFIG_PATH
    cfg_path = Path(path).expanduser()
    if not cfg_path.is_absolute():
        cfg_path = (Path.cwd() / cfg_path).resolve()
    return cfg_path


def resolve_config_paths(cfg: dict[str, Any], *, base: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Resuelve las rutas conocidas de ``base_paths`` sin modificar el resto."""
    base_paths = cfg.get("base_paths")
    if not isinstance(base_paths, dict):
        return cfg
    for key in PATH_KEYS:
        if base_paths.get(key):
            base_paths[key] = str(resolve_path(base_paths[key], base=base))
    return cfg


def load_config(path: str | Path | None = None, *, base: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Carga un YAML y resuelve sus rutas relativas respecto de ``base``."""
    config_path = resolve_config_path(path)
    with config_path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    return resolve_config_paths(cfg, base=base)


def load_optional_config(path: str | Path | None = None) -> dict[str, Any]:
    """Carga la configuración si existe; si no, devuelve un diccionario vacío."""
    config_path = resolve_config_path(path)
    if not config_path.exists():
        return {}
    return load_config(config_path)
