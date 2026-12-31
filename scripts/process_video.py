#!/usr/bin/env python3
"""Procesa un video con una persona del dataset mediante video_pipeline.processor.

Uso:
    python scripts/process_video.py --person "persona ejemplo" \\
        --video ./inputs/video.mp4 --dataset-dir ./outputs/dataset --output-dir ./outputs
"""

from __future__ import annotations

import argparse
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from video_pipeline.processor import process_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--person", default="persona ejemplo", help="Carpeta de persona en el dataset.")
    parser.add_argument("--config", type=pathlib.Path, default=None)
    parser.add_argument("--video", type=pathlib.Path, default=None)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    parser.add_argument("--dataset-dir", type=pathlib.Path, default=None)
    parser.add_argument("--weights-dir", type=pathlib.Path, default=None)
    parser.add_argument("--output-name", default="output_swapped.mp4")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = None if args.device == "auto" else args.device
    print(f"Procesando video con persona: {args.person}")
    process_video(
        source_person=args.person,
        output_name=args.output_name,
        config_path=args.config,
        video_path=args.video,
        output_root=args.output_dir,
        dataset_root=args.dataset_dir,
        weights_dir=args.weights_dir,
        device=device,
    )


if __name__ == "__main__":
    main()
