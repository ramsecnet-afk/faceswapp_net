"""Carga de configuración compartida del pipeline de video."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import DEFAULT_CONFIG_PATH, resolve_path
from project_config import load_config as _load_config

CONFIG_PATH = DEFAULT_CONFIG_PATH


def load_base_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Lee la configuración del proyecto y resuelve sus rutas relativas."""
    return _load_config(config_path)


def load_runtime_config(
    *,
    config_path: str | Path | None = None,
    video_path: str | Path | None = None,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    """Aplica overrides explícitos de línea de comandos sobre la configuración."""
    cfg = load_base_config(config_path)
    base_paths = cfg.setdefault("base_paths", {})
    if video_path is not None:
        base_paths["video_input"] = str(resolve_path(video_path))
    if output_root is not None:
        base_paths["output_root"] = str(resolve_path(output_root))
    for key, default in (
        ("output_root", "./outputs"),
        ("dataset_root", "./outputs/dataset"),
        ("weights_dir", "./outputs/weights"),
        ("people_dir", "./inputs/people"),
        ("video_input", "./inputs/video.mp4"),
    ):
        if not base_paths.get(key):
            base_paths[key] = str(resolve_path(default))
    return cfg
