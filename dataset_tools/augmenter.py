"""Amplía cada persona a un número objetivo de imágenes y genera PNG sin fondo.

Uso:
    python dataset_tools/augmenter.py --dataset-dir ./outputs/dataset --target 200
"""

from __future__ import annotations

import argparse
import pathlib
import random
import shutil
import sys

import cv2
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "dataset"
DEFAULT_TARGET = 200

try:
    import albumentations as A

    transform = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.6, border_mode=cv2.BORDER_REFLECT_101),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.4),
            A.Perspective(scale=(0.05, 0.1), p=0.2),
            A.GaussBlur(blur_limit=(3, 3), p=0.2),
            A.ImageCompression(quality_lower=70, quality_upper=100, p=0.3),
        ]
    )
    HAS_ALBU = True
except Exception as exc:  # noqa: BLE001 - albumentations es opcional
    print(f"[aug] albumentations no disponible ({exc}), usando fallback cv2")
    HAS_ALBU = False
    transform = None


def simple_augment_cv2(img):
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
    angle = random.uniform(-15, 15)
    height, width = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    img = cv2.warpAffine(img, matrix, (width, height), borderMode=cv2.BORDER_REFLECT_101)
    alpha = random.uniform(0.8, 1.2)
    beta = random.uniform(-20, 20)
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if random.random() < 0.2:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def augment_person(person_dir: pathlib.Path, target: int = DEFAULT_TARGET):
    crops = list((person_dir / "face_crop").glob("*.jpg"))
    if not crops:
        print(f"[warn] sin crops en {person_dir}")
        return
    aug_dir = person_dir / "augmented"
    aug_dir.mkdir(exist_ok=True)
    for crop in crops:
        shutil.copy(crop, aug_dir / crop.name)
    current = len(list(aug_dir.glob("*.jpg")))
    needed = target - current
    if needed <= 0:
        print(f"{person_dir.name}: ya tiene {current} >= {target}")
        return
    print(f"{person_dir.name}: generando {needed} aumentadas desde {len(crops)} base")
    idx = current
    progress = tqdm(total=needed)
    while idx < target:
        src = random.choice(crops)
        img = cv2.imread(str(src))
        if img is None:
            continue
        if HAS_ALBU:
            out = transform(image=img)["image"]
        else:
            out = simple_augment_cv2(img)
        cv2.imwrite(str(aug_dir / f"aug_{idx:05d}.jpg"), out)
        idx += 1
        progress.update(1)
    progress.close()


def remove_bg_all(output_root: str | pathlib.Path | None = None):
    """Genera PNG sin fondo usando rembg (u2net)."""
    root = pathlib.Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    try:
        from rembg import new_session, remove

        session = new_session("u2net")
    except Exception as exc:  # noqa: BLE001 - rembg es opcional
        print(f"rembg no instalado: {exc} -> pip install rembg[cpu]|gpu onnxruntime")
        return
    if not root.is_dir():
        raise FileNotFoundError(f"No existe el dataset: {root}")
    for person_dir in sorted(root.iterdir()):
        if not person_dir.is_dir():
            continue
        aug_dir = person_dir / "augmented"
        out_dir = person_dir / "png_no_bg"
        out_dir.mkdir(exist_ok=True)
        images = list(aug_dir.glob("*.jpg"))
        print(f"bg removal {person_dir.name}: {len(images)} imgs")
        for img_path in tqdm(images):
            try:
                out_path = out_dir / (img_path.stem + ".png")
                if out_path.exists():
                    continue
                inp = Image.open(img_path)
                inp = inp.resize((512, 512), Image.LANCZOS)
                output = remove(inp, session=session)
                output.save(out_path)
            except Exception as exc:  # noqa: BLE001 - se sigue con otra imagen
                print(f"bg fail {img_path}: {exc}")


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
    args = parser.parse_args(argv)
    if not args.dataset_dir.is_dir():
        raise SystemExit(f"No existe el dataset: {args.dataset_dir}")
    for person_dir in sorted(args.dataset_dir.iterdir()):
        if person_dir.is_dir():
            augment_person(person_dir, target=args.target)
    if not args.skip_bg:
        remove_bg_all(args.dataset_dir)
    print(f"Listo. Verifica {args.dataset_dir}/*/png_no_bg")


if __name__ == "__main__":
    sys.exit(main())
