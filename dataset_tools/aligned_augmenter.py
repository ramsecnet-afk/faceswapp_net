"""Genera imágenes por persona usando versiones alineadas (face_aligned_512).

- Aumentación con landmarks consistente (rotación leve conserva alineación)
- PNG sin fondo con rembg
- Estadísticas en JSON

Uso:
    python dataset_tools/aligned_augmenter.py --dataset-dir ./outputs/dataset --target 200
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import shutil
import sys

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "dataset"
DEFAULT_TARGET = 200
DEFAULT_ALIGNED_SRC = "face_aligned_512"


def simple_augment_aligned(img):
    """Aumentación que respeta alineación facial."""
    height, width = img.shape[:2]
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
    angle = random.uniform(-12, 12)
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    img = cv2.warpAffine(img, matrix, (width, height), borderValue=0, flags=cv2.INTER_LINEAR)

    scale = random.uniform(0.9, 1.1)
    if scale != 1.0:
        nw = int(width * scale)
        nh = int(height * scale)
        resized = cv2.resize(img, (nw, nh))
        if scale > 1.0:
            x = (nw - width) // 2
            y = (nh - height) // 2
            img = resized[y : y + height, x : x + width]
        else:
            img_new = np.zeros_like(img)
            x = (width - nw) // 2
            y = (height - nh) // 2
            img_new[y : y + nh, x : x + nw] = resized
            img = img_new

    alpha = random.uniform(0.85, 1.15)
    beta = random.uniform(-15, 15)
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    if random.random() < 0.15:
        img = cv2.GaussianBlur(img, (3, 3), 0)

    if random.random() < 0.3:
        quality = random.randint(70, 95)
        _, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        img = cv2.imdecode(encoded, 1)

    return img


def augment_person_aligned(
    person_dir: pathlib.Path,
    target: int = DEFAULT_TARGET,
    aligned_src: str = DEFAULT_ALIGNED_SRC,
):
    crops = list((person_dir / aligned_src).glob("*.jpg"))
    if not crops:
        crops = list((person_dir / "face_crop").glob("*.jpg"))
    if not crops:
        print(f"[warn] sin base en {person_dir}")
        return

    aug_dir = person_dir / "augmented"
    aug_dir.mkdir(exist_ok=True)
    existing = list(aug_dir.glob("*.jpg"))
    if len(existing) < target:
        for crop in crops:
            dst = aug_dir / f"base_{crop.name}"
            if not dst.exists():
                shutil.copy(crop, dst)
    existing = list(aug_dir.glob("*.jpg"))
    current = len(existing)
    needed = target - current
    if needed <= 0:
        print(f"{person_dir.name}: ya tiene {current} >= {target} (alineadas)")
        return

    print(f"{person_dir.name}: generando {needed} aumentadas ALINEADAS desde {len(crops)} base")
    idx = current
    progress = tqdm(total=needed)
    while idx < target:
        src = random.choice(crops)
        img = cv2.imread(str(src))
        if img is None:
            continue
        out = simple_augment_aligned(img)
        cv2.imwrite(str(aug_dir / f"aligned_aug_{idx:05d}.jpg"), out)
        idx += 1
        progress.update(1)
    progress.close()


def remove_bg_aligned(
    output_root: str | pathlib.Path | None = None,
    target: int = DEFAULT_TARGET,
):
    """Genera PNG sin fondo usando rembg preservando alineación."""
    root = pathlib.Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    try:
        from PIL import Image
        from rembg import new_session, remove

        session = new_session("u2net")
    except Exception as exc:  # noqa: BLE001 - rembg es opcional
        print(f"rembg no disponible {exc}, fallback no hará png")
        return
    if not root.is_dir():
        raise FileNotFoundError(f"No existe el dataset: {root}")
    for person_dir in sorted(root.iterdir()):
        if not person_dir.is_dir():
            continue
        aug_dir = person_dir / "augmented"
        out_dir = person_dir / "png_no_bg"
        out_dir.mkdir(exist_ok=True)
        sources = list(aug_dir.glob("*.jpg"))[:target]
        print(f"bg removal {person_dir.name}: {len(sources)} imgs -> png")
        for img_path in tqdm(sources):
            try:
                out_path = out_dir / (img_path.stem + ".png")
                if out_path.exists():
                    continue
                inp = Image.open(img_path).resize((512, 512))
                output = remove(inp, session=session)
                output.save(out_path)
            except Exception as exc:  # noqa: BLE001 - se sigue con otra imagen
                print(f"bg fail {img_path}: {exc}")


def generate_review_json(output_root: str | pathlib.Path | None = None) -> dict:
    root = pathlib.Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    stats = {}
    if not root.is_dir():
        raise FileNotFoundError(f"No existe el dataset: {root}")
    for person_dir in sorted(root.iterdir()):
        if not person_dir.is_dir():
            continue
        stats[person_dir.name] = {
            "raw": len(list((person_dir / "raw").glob("*"))),
            "face_crop": len(list((person_dir / "face_crop").glob("*"))),
            "aligned_512": len(list((person_dir / "face_aligned_512").glob("*"))),
            "aligned_112": len(list((person_dir / "face_aligned_112").glob("*"))),
            "augmented": len(list((person_dir / "augmented").glob("*"))),
            "png_no_bg": len(list((person_dir / "png_no_bg").glob("*"))),
            "debug": len(list((person_dir / "debug_landmarks").glob("*"))),
        }
    out = root / "dataset_aligned_stats.json"
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
    print(f"Stats guardadas en {out}")
    print(json.dumps(stats, indent=2))
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directorio con una subcarpeta por persona.",
    )
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET, help="Imágenes por persona.")
    parser.add_argument("--skip-bg", action="store_true", help="No ejecutar rembg.")
    parser.add_argument("--skip-stats", action="store_true", help="No escribir estadísticas.")
    args = parser.parse_args(argv)
    if not args.dataset_dir.is_dir():
        raise SystemExit(f"No existe el dataset: {args.dataset_dir}")
    for person_dir in sorted(args.dataset_dir.iterdir()):
        if person_dir.is_dir():
            augment_person_aligned(person_dir, target=args.target)
    if not args.skip_bg:
        remove_bg_aligned(args.dataset_dir, target=args.target)
    if not args.skip_stats:
        generate_review_json(args.dataset_dir)


if __name__ == "__main__":
    sys.exit(main())
