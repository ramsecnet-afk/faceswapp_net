"""Procesa video base con tracking de caras y swapping con InsightFaceWrapper.

- Tracking de caras
- Swapping con modelo InsightFaceWrapper
- Mejora rendering (GFPGAN, blending, face parsing)
- Genera video revisado + métricas

Uso:
    python -m video_pipeline.processor --person "persona ejemplo" \\
        --video ./inputs/video.mp4 --dataset-dir ./outputs/dataset --output-dir ./outputs
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
import tqdm

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __package__:
    from .config import load_runtime_config
    from .tracking import FaceTracker
else:
    from config import load_runtime_config
    from tracking import FaceTracker

load_config = load_runtime_config


def process_video(
    source_person="persona ejemplo",
    target_identity_path=None,
    output_name="output_swapped.mp4",
    *,
    config_path=None,
    video_path=None,
    output_root=None,
    dataset_root=None,
    weights_dir=None,
    device=None,
):
    del target_identity_path  # Se conserva la firma histórica.
    cfg = load_config(config_path=config_path, video_path=video_path, output_root=output_root)
    base_paths = cfg["base_paths"]
    output_root = pathlib.Path(base_paths["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    out_path = output_root / output_name

    dataset_dir = pathlib.Path(dataset_root or base_paths["dataset_root"])
    weights = pathlib.Path(weights_dir or base_paths["weights_dir"])
    weights.mkdir(parents=True, exist_ok=True)

    # Cargar modelo
    from model.faceswap_torch import InsightFaceSwap

    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    swapper = InsightFaceSwap(
        model_path=str(weights / "inswapper_128.onnx"),
        device=selected_device,
    )

    # Cargar cara fuente (persona seleccionada)
    person_crop_dir = dataset_dir / source_person / "face_crop"
    if not person_crop_dir.exists():
        candidates = sorted(dataset_dir.rglob("face_crop/*.jpg"))
        if not candidates:
            print(f"No hay dataset en {dataset_dir}. Corre organizer primero")
            return None
        src_img_path = candidates[0]
    else:
        src_imgs = sorted(person_crop_dir.glob("*.jpg"))
        fallback = sorted(dataset_dir.rglob("*.jpg"))
        if not src_imgs and not fallback:
            print(f"No hay imágenes para {source_person} en {dataset_dir}")
            return None
        src_img_path = src_imgs[0] if src_imgs else fallback[0]

    src_img = cv2.imread(str(src_img_path))
    src_faces = swapper.get_faces(src_img)
    if not src_faces:
        print(f"No se detectó cara en fuente {src_img_path}")
        return None
    source_face = max(src_faces, key=lambda f: f.det_score)

    video_path = base_paths["video_input"]
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {width}x{height} {fps}fps {total} frames {video_path}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    tracker = FaceTracker()
    metrics = {"frames": 0, "faces_detected": 0, "swap_time": []}

    from torch.utils.tensorboard import SummaryWriter

    tb_base = pathlib.Path(cfg["tensorboard"]["log_dir"])
    if not tb_base.is_absolute():
        tb_base = PROJECT_ROOT / tb_base
    tb_logdir = str(tb_base / "video_process")
    writer = SummaryWriter(log_dir=tb_logdir)

    progress = tqdm.tqdm(total=total)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        metrics["frames"] += 1
        t0 = time.time()
        faces = swapper.get_faces(frame)
        metrics["faces_detected"] += len(faces)
        if faces:
            if cfg["video"]["target_faces"] == "largest":
                faces = [
                    max(
                        faces,
                        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                    )
                ]
            bboxes = [f.bbox.tolist() for f in faces]
            tracker.update(bboxes)

            for face in faces:
                try:
                    frame = swapper.swap(
                        frame,
                        source_face,
                        face,
                        enhance=cfg["video"]["enhancement"]["gfpgan"],
                    )
                except Exception as exc:  # noqa: BLE001 - un fotograma fallido no detiene el video
                    print(f"swap fail frame {metrics['frames']}: {exc}")

        elapsed = time.time() - t0
        metrics["swap_time"].append(elapsed)
        writer.add_scalar("video/time_per_frame", elapsed, metrics["frames"])
        writer.add_scalar("video/faces_per_frame", len(faces), metrics["frames"])

        out.write(frame)
        progress.update(1)
        if metrics["frames"] % 100 == 0:
            print(
                f"frame {metrics['frames']}/{total} "
                f"avg time {np.mean(metrics['swap_time'][-100:]):.3f}s"
            )

    cap.release()
    out.release()
    progress.close()

    avg_time = np.mean(metrics["swap_time"]) if metrics["swap_time"] else 0
    total_time_sec = sum(metrics["swap_time"])
    writer.add_scalar("video/avg_time", avg_time, 0)
    writer.close()

    frames = metrics["frames"]
    cost_est = {}
    for gpu, price_per_hr in [("RTX4090", 0.44), ("A100", 1.5), ("A4000", 0.45)]:
        hours = (frames * avg_time) / 3600
        cost_est[gpu] = hours * price_per_hr

    print(
        f"""
=== VIDEO REVISADO ===
Output: {out_path}
Frames: {frames}
Avg sec/frame: {avg_time:.4f}
Total proc time: {total_time_sec/60:.2f} min
Faces detected total: {metrics['faces_detected']}
Cost estimado:
  RTX4090: ${cost_est['RTX4090']:.4f}
  A100: ${cost_est['A100']:.4f}
  A4000: ${cost_est['A4000']:.4f}
TensorBoard logs: {tb_logdir}
    """
    )

    review = {
        "output": str(out_path),
        "frames": frames,
        "avg_time": avg_time,
        "total_time_sec": total_time_sec,
        "faces_detected": metrics["faces_detected"],
        "cost_estimate": cost_est,
        "source_person": source_person,
        "source_image": str(src_img_path),
        "config": cfg,
    }
    with open(output_root / f"review_{source_person.replace(' ', '_')}.json", "w", encoding="utf-8") as handle:
        json.dump(review, handle, indent=2)

    return str(out_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("person", nargs="?", default="persona ejemplo", help="Persona del dataset.")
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
