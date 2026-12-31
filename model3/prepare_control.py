"""Llevar las máscaras de video al sistema de coordenadas de cada JPG de train y val.

Uso:
    python model3/prepare_control.py --target-video ./inputs/target.mp4 \\
        --data-dir ./inputs/crops --controlled-dir ./controlled
"""

from __future__ import annotations

import argparse
import json
import pathlib

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.utils.face_align import estimate_norm
from review_video import timeline
from train_hybrid import metadata, partition

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "inputs" / "crops"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-video", required=True, type=pathlib.Path)
    parser.add_argument("--data-dir", type=pathlib.Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--controlled-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "controlled",
        help="Carpeta de salida para train_masks.npz y windows.json.",
    )
    parser.add_argument(
        "--classic-masks",
        type=pathlib.Path,
        default=PROJECT_ROOT / "masks.npz",
        help="Máscaras clásicas de entrada.",
    )
    parser.add_argument("--arc-root", default=None, help="Directorio de modelos de insightface.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    directory = args.controlled_dir
    directory.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir
    info = {}
    selected = {}
    stream = cv2.VideoCapture(str(args.target_video))
    fps = stream.get(cv2.CAP_PROP_FPS)
    for role in ("source", "target"):
        rows = metadata(data_dir / role)
        blocks = dict(zip(("train", "val", "test"), partition(len(rows)), strict=True))
        info[role] = {
            name: [rows[r.start]["time"], rows[r.stop - 1]["time"]]
            for name, r in blocks.items()
        }
        if role == "target":
            frames = timeline([r["time"] for r in rows], fps)
            selected = {
                frames[i]: (name, rows[i])
                for name in ("train", "val")
                for i in blocks[name]
            }
    kwargs = {
        "name": "buffalo_l",
        "allowed_modules": ["detection"],
        "providers": ["CUDAExecutionProvider"],
    }
    if args.arc_root is not None:
        kwargs["root"] = str(args.arc_root)
    app = FaceAnalysis(**kwargs)
    app.prepare(ctx_id=0, det_size=(640, 640))
    with np.load(args.classic_masks) as cache:
        old, masks = cache["matrices"], cache["masks"]
    result = {"train": [], "val": []}
    errors = []
    for i in range(max(selected) + 1):
        if not stream.grab():
            raise ValueError(i)
        if i not in selected:
            continue
        block, row = selected[i]
        ok, frame = stream.retrieve()
        if not ok:
            raise ValueError(i)
        (face,) = app.get(frame)
        if np.max(np.abs(face.bbox - row["bbox"])) > 3:
            raise ValueError(f"Detección distinta en {i}")
        matrix = estimate_norm(face.kps, 256)
        jpg = cv2.imread(str(data_dir / "target" / row["file"]))
        if jpg is None:
            raise ValueError(f"Recorte ilegible en {i}")
        errors.append(cv2.absdiff(jpg, cv2.warpAffine(frame, matrix, (256, 256))).mean())
        change = matrix @ np.vstack([cv2.invertAffineTransform(old[i]), [0.0, 0.0, 1.0]])
        aligned = cv2.warpAffine(masks[i], change, (256, 256))
        if aligned.mean() < 25.5:
            raise ValueError(f"Máscara vacía en {i}")
        result[block].append(aligned)
    stream.release()
    if max(errors) > 8:
        raise ValueError(f"Desalineación de recortes: {max(errors)}")
    np.savez_compressed(
        directory / "train_masks.npz",
        train=np.stack(result["train"]),
        val=np.stack(result["val"]),
    )
    (directory / "windows.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(
        info,
        {key: len(value) for key, value in result.items()},
        "máximo MAE del recorte",
        max(errors),
    )


if __name__ == "__main__":
    main()
