#!/usr/bin/env python3
"""Resume resultados locales descargados de RunPod.

Uso:
    python scripts/runpod_process_local_results.py --output-dir ./outputs

Espera que el directorio contenga:
  - dataset/<persona>/face_aligned_512/*.jpg
  - dataset/<persona>/augmented/*.jpg
  - dataset/<persona>/png_no_bg/*.png
  - *.mp4 (videos procesados)
  - tb_logs/** (logs TensorBoard)
  - weights/** (modelos)
"""

from __future__ import annotations

import argparse
import json
import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"


def summarize(output_root: str | pathlib.Path | None = None) -> dict:
    root = pathlib.Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    dataset = root / "dataset"
    print("=== Resumen resultados locales (provenientes de RunPod) ===")
    total = {}
    if dataset.is_dir():
        for person_dir in sorted(dataset.iterdir()):
            if not person_dir.is_dir():
                continue
            stats = {
                "raw": len(list((person_dir / "raw").glob("*"))),
                "face_crop": len(list((person_dir / "face_crop").glob("*"))),
                "aligned_512": len(list((person_dir / "face_aligned_512").glob("*"))),
                "aligned_112": len(list((person_dir / "face_aligned_112").glob("*"))),
                "augmented": len(list((person_dir / "augmented").glob("*"))),
                "png_no_bg": len(list((person_dir / "png_no_bg").glob("*"))),
                "debug": len(list((person_dir / "debug_landmarks").glob("*"))),
            }
            total[person_dir.name] = stats
            print(f"{person_dir.name}:")
            for key, value in stats.items():
                print(f"  {key}: {value}")
    else:
        print(f"No existe {dataset}")

    videos = sorted(root.glob("*.mp4"))
    print(f"\nVideos: {len(videos)}")
    for video in videos:
        print(f"  {video.name} {video.stat().st_size / 1e6:.1f} MB")

    weights = sorted((root / "weights").glob("*")) if (root / "weights").exists() else []
    print(f"\nModelos: {len(weights)}")
    for weight in weights[:10]:
        print(f"  {weight.name}")

    tb_logs = sorted((root / "tb_logs").rglob("events.out.tfevents*")) if (root / "tb_logs").exists() else []
    print(f"\nTensorBoard logs: {len(tb_logs)} event files")
    for log in tb_logs:
        print(f"  {log}")

    summary = {
        "dataset": total,
        "videos": [str(video) for video in videos],
        "weights": [str(weight) for weight in weights],
        "tb_logs": len(tb_logs),
    }
    root.mkdir(parents=True, exist_ok=True)
    summary_path = root / "local_results_summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"\nResumen guardado en {summary_path}")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)
    summarize(args.output_dir)


if __name__ == "__main__":
    main()
