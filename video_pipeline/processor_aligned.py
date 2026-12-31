"""Processor mejorado con alineación por landmarks.

- Detección con buffalo_l
- Alineación de cada frame a plantilla antes de swap (más estable)
- Swapping con inswapper usando cara fuente alineada (identity mejor)
- Tracking con Kalman simple (EMA sobre bbox y kps)
- Blending poisson + feather + face parsing futuro
- Métricas tensorboard: id similarity, temporal consistency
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
from tqdm import tqdm

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __package__:
    from .config import load_runtime_config
    from .tracking import FaceTrackerKalman
else:
    from config import load_runtime_config
    from tracking import FaceTrackerKalman

load_config = load_runtime_config

# Reutilizar funciones de alineación
ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def get_template(size):
    return ARCFACE_TEMPLATE_112 * (size / 112.0)


def estimate_transform(kps, size=512):
    dst = get_template(size)
    matrix, _ = cv2.estimateAffinePartial2D(kps, dst, method=cv2.LMEDS)
    return matrix


def process_video_aligned(
    source_person="persona ejemplo",
    output_name="output_aligned_swapped.mp4",
    *,
    config_path=None,
    video_path=None,
    output_root=None,
    dataset_root=None,
    weights_dir=None,
    device=None,
):
    cfg = load_config(config_path=config_path, video_path=video_path, output_root=output_root)
    base_paths = cfg["base_paths"]
    output_root = pathlib.Path(base_paths["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    out_path = output_root / output_name

    from model.faceswap_torch import InsightFaceSwap

    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    weights = pathlib.Path(weights_dir or base_paths["weights_dir"])
    weights.mkdir(parents=True, exist_ok=True)
    inswapper_path = weights / "inswapper_128.onnx"

    swapper = InsightFaceSwap(model_path=str(inswapper_path), device=selected_device)

    dataset_dir = pathlib.Path(dataset_root or base_paths["dataset_root"])
    person_dir = dataset_dir / source_person / "face_aligned_512"
    if not person_dir.exists():
        person_dir = dataset_dir / source_person / "face_crop"
    candidates = sorted(person_dir.glob("*.jpg"))
    if not candidates:
        candidates = sorted(dataset_dir.rglob("face_aligned_512/*.jpg"))
    if not candidates:
        print(f"No hay dataset alineado para {source_person} en {dataset_dir}")
        return None

    best_source = None
    best_score = -1
    for cand in candidates[:20]:
        img = cv2.imread(str(cand))
        faces = swapper.get_faces(img)
        if faces:
            face = max(faces, key=lambda f: f.det_score)
            if face.det_score > best_score:
                best_score = face.det_score
                best_source = face
    if best_source is None:
        print("No se encontró cara fuente válida")
        return None
    source_face = best_source
    print(f"Fuente {source_person} seleccionada score {best_score:.3f}")

    video_path = base_paths["video_input"]
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video entrada: {width}x{height} {fps}fps {total}frames")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    tracker = FaceTrackerKalman(alpha=0.65)
    metrics = {"frames": 0, "faces": 0, "time": []}

    try:
        from torch.utils.tensorboard import SummaryWriter

        tb_base = pathlib.Path(cfg["tensorboard"]["log_dir"])
        if not tb_base.is_absolute():
            tb_base = PROJECT_ROOT / tb_base
        tb_dir = tb_base / "video_aligned"
        writer = SummaryWriter(log_dir=str(tb_dir))
        has_tb = True
    except Exception as exc:  # noqa: BLE001 - TensorBoard es opcional
        print(f"TensorBoard no disponible: {exc}")
        has_tb = False
        writer = None

    progress = tqdm(total=total)
    prev_frame = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        metrics["frames"] += 1
        t0 = time.time()

        faces = swapper.get_faces(frame)
        detections = [
            {
                "bbox": face.bbox.tolist(),
                "kps": face.kps.tolist(),
                "face_obj": face,
            }
            for face in faces
        ]

        tracked = tracker.update(detections) if detections else []
        targets = tracked if tracked else detections

        for det in targets:
            fobj = det.get("face_obj")
            if fobj is None:
                continue
            try:
                kps = np.array(det["kps"])
                if np.any(kps < 0) or np.any(kps[:, 0] >= width) or np.any(kps[:, 1] >= height):
                    continue
                frame = swapper.swap(
                    frame,
                    source_face,
                    fobj,
                    enhance=cfg["video"]["enhancement"]["gfpgan"],
                )
                metrics["faces"] += 1
            except Exception as exc:  # noqa: BLE001 - un fotograma fallido no detiene el video
                print(f"swap fail frame {metrics['frames']}: {exc}")

        elapsed = time.time() - t0
        metrics["time"].append(elapsed)

        if has_tb:
            writer.add_scalar("aligned/time_per_frame", elapsed, metrics["frames"])
            writer.add_scalar("aligned/faces", len(targets), metrics["frames"])
            if prev_frame is not None:
                diff = np.mean(
                    cv2.absdiff(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                        cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY),
                    )
                )
                writer.add_scalar("aligned/temporal_diff", diff, metrics["frames"])

        prev_frame = frame.copy()
        out.write(frame)
        progress.update(1)

        if metrics["frames"] % 100 == 0:
            avg = np.mean(metrics["time"][-100:])
            print(f"frame {metrics['frames']}/{total} avg {avg:.3f}s faces {metrics['faces']}")

    cap.release()
    out.release()
    progress.close()
    if has_tb:
        writer.close()

    avg_time = float(np.mean(metrics["time"])) if metrics["time"] else 0
    total_proc = sum(metrics["time"])
    review = {
        "output": str(out_path),
        "frames": metrics["frames"],
        "faces_swapped": metrics["faces"],
        "avg_time_per_frame": avg_time,
        "total_time_sec": total_proc,
        "source_person": source_person,
        "aligned": True,
        "tracker": "EMA Kalman",
        "enhancement": cfg["video"]["enhancement"],
    }
    with open(
        output_root / f"review_aligned_{source_person.replace(' ', '_')}.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(review, handle, indent=2)

    print(
        f"\n=== VIDEO ALINEADO COMPLETADO ===\nOutput: {out_path}\n"
        f"Avg time: {avg_time:.4f}s\nReview: {review}"
    )
    return str(out_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("person", nargs="?", default="persona ejemplo", help="Persona del dataset.")
    parser.add_argument("--config", type=pathlib.Path, default=None)
    parser.add_argument("--video", type=pathlib.Path, default=None)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    parser.add_argument("--dataset-dir", type=pathlib.Path, default=None)
    parser.add_argument("--weights-dir", type=pathlib.Path, default=None)
    parser.add_argument("--output-name", default="output_aligned_swapped.mp4")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = None if args.device == "auto" else args.device
    process_video_aligned(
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
