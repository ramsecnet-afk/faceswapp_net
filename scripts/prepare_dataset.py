#!/usr/bin/env python3
"""Script maestro local: organiza, aumenta por persona y genera PNG sin fondo.

Uso:
    python scripts/prepare_dataset.py --people-dir ./inputs/people \\
        --output-dir ./outputs/dataset --target 200
"""

from __future__ import annotations

import argparse
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset_tools.augmenter import augment_person, remove_bg_all
from dataset_tools.organizer import detect_and_crop

DEFAULT_PEOPLE_DIR = PROJECT_ROOT / "inputs" / "people"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dataset"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--people-dir", type=pathlib.Path, default=DEFAULT_PEOPLE_DIR)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target", type=int, default=200, help="Imágenes aumentadas por persona.")
    parser.add_argument("--size", type=int, default=512, help="Tamaño de la cara alineada.")
    parser.add_argument("--min-face-size", type=int, default=80)
    parser.add_argument("--no-debug", action="store_true", help="No guardar imágenes de depuración.")
    parser.add_argument("--skip-bg", action="store_true", help="No ejecutar rembg.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    print("== Paso 1: detección y dedup ==")
    detect_and_crop(
        aligned_size=args.size,
        use_debug=not args.no_debug,
        min_face_size=args.min_face_size,
        people_root=args.people_dir,
        output_root=args.output_dir,
    )

    print("\n== Paso 2: augmentar ==")
    for person_dir in sorted(args.output_dir.iterdir()):
        if person_dir.is_dir():
            augment_person(person_dir, target=args.target)

    if not args.skip_bg:
        print("\n== Paso 3: PNG sin fondo ==")
        remove_bg_all(args.output_dir)

    print("\nResumen:")
    for person_dir in sorted(args.output_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        raw = len(list((person_dir / "raw").glob("*"))) if (person_dir / "raw").exists() else 0
        crop = len(list((person_dir / "face_crop").glob("*"))) if (person_dir / "face_crop").exists() else 0
        aug = len(list((person_dir / "augmented").glob("*"))) if (person_dir / "augmented").exists() else 0
        png = len(list((person_dir / "png_no_bg").glob("*"))) if (person_dir / "png_no_bg").exists() else 0
        print(f" {person_dir.name}: raw {raw} | crop {crop} | aug {aug} | png {png}")


if __name__ == "__main__":
    main()
