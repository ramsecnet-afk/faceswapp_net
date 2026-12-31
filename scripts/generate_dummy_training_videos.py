#!/usr/bin/env python3
"""Genera videos de entrenamiento dummy usando caras alineadas existentes.

No requiere torch ni RunPod; sirve para mostrar el formato de los videos que se
generarán con datos reales.

Uso:
    python scripts/generate_dummy_training_videos.py --dataset-dir ./outputs/dataset \\
        --output-dir ./outputs
"""

from __future__ import annotations

import argparse
import pathlib
import random

import cv2
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "outputs" / "dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def load_random_face(faces: list[pathlib.Path]):
    if faces:
        img = cv2.imread(str(random.choice(faces)))
        if img is not None:
            return cv2.resize(img, (128, 128))
    return np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)


def frames_to_video(frames, out_path: pathlib.Path, fps: int) -> None:
    if not frames:
        return
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    for frame in frames:
        out.write(frame)
    out.release()
    print(f"Video {out_path} -> {len(frames)} frames")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=pathlib.Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    frames_dir = args.output_dir / "training_frames"
    (frames_dir / "steps").mkdir(parents=True, exist_ok=True)
    (frames_dir / "epochs").mkdir(parents=True, exist_ok=True)

    faces = sorted(args.dataset_dir.rglob("face_aligned_512/*.jpg"))[:8]
    if not faces:
        faces = sorted(args.dataset_dir.rglob("face_crop/*.jpg"))[:8]
    if not faces:
        print("No hay caras alineadas, usando fallback aleatorio")
    print(f"Usando {len(faces)} caras base para dummy videos")

    step_frames = []
    for step in range(args.steps):
        target = load_random_face(faces)
        swapped = cv2.GaussianBlur(target.copy(), (3, 3), 0.5)
        vis = np.hstack([target, swapped])
        vis = cv2.resize(vis, (512, 128))
        cv2.putText(
            vis,
            f"step {step} loss {random.uniform(0.05, 0.5):.4f}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )
        cv2.imwrite(str(frames_dir / f"steps/step_{step:06d}.jpg"), vis)
        step_frames.append(cv2.resize(vis, (512, 256)))

    epoch_frames = []
    for epoch in range(args.epochs):
        grid_imgs = []
        for i in range(8):
            img = load_random_face(faces)
            label = "target" if i % 2 == 0 else "swapped"
            cv2.putText(img, label, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            grid_imgs.append(img)
        rows = [np.hstack(grid_imgs[r * 4 : (r + 1) * 4]) for r in range(2)]
        grid = np.vstack(rows)
        cv2.putText(
            grid,
            f"EPOCH {epoch} loss {random.uniform(0.05, 0.3):.4f}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        cv2.imwrite(str(frames_dir / f"epochs/epoch_{epoch:04d}.jpg"), grid)
        epoch_frames.append(cv2.resize(grid, (512, 256)))

    frames_to_video(step_frames, args.output_dir / "training_video_steps.mp4", fps=10)
    frames_to_video(epoch_frames, args.output_dir / "training_video_epochs.mp4", fps=2)
    print("Dummy training videos generados:")
    print(f" - {args.output_dir / 'training_video_steps.mp4'}")
    print(f" - {args.output_dir / 'training_video_epochs.mp4'}")
    print(f"Frames en {frames_dir}")


if __name__ == "__main__":
    main()
