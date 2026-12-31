"""Aplica el generador híbrido propio a un video, sin modelos de faceswap externos."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from hybrid_faceswap import Generator
from insightface.app import FaceAnalysis
from insightface.utils.face_align import estimate_norm
from review_video import digest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRETRAINED = PROJECT_ROOT / "pretrained"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out")
    parser.add_argument("--checkpoint")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--lab", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    parser.add_argument("--arc-root", default=None, help="Directorio de modelos de insightface.")
    parser.add_argument("--pretrained-dir", type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument("--seg", type=Path, default=None)
    parser.add_argument("--landmarker", type=Path, default=None)
    args = parser.parse_args()
    if not args.prepare and (not args.out or not args.checkpoint):
        parser.error("Faltan --out y --checkpoint para renderizar")
    return args


def to_tensor(crop_bgr: np.ndarray) -> torch.Tensor:
    image = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return (
        torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0).cuda() / 127.5 - 1
    )


def to_bgr(tensor: torch.Tensor) -> np.ndarray:
    image = (
        ((tensor[0].detach().clamp(-1, 1) + 1) * 127.5)
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    return image[..., ::-1].copy()


def semantic_mask(labels: np.ndarray, points: np.ndarray | None) -> np.ndarray:
    # Sapiens2: cara/cuello, labios, dientes y lengua. Excluir pelo, manos y ropa.
    skin = np.isin(labels, [3, 24, 25, 26, 27, 28]).astype(np.float32)
    contour = np.zeros_like(skin)
    if points is not None:
        cv2.fillConvexPoly(contour, cv2.convexHull(points.astype(np.int32)), 1)
    else:
        cv2.ellipse(contour, (128, 138), (92, 110), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(contour * skin, (0, 0), 5)
    # Anular el borde rectangular del recorte incluso con una cara de perfil.
    ramp = np.clip(np.minimum(np.arange(256), np.arange(255, -1, -1)) / 20, 0, 1)
    return (mask * ramp[:, None] * ramp[None, :]).astype(np.float32)


def compose(frame: np.ndarray, patch: tuple | None) -> np.ndarray:
    if patch is None:
        return frame
    matrix, mask, crop, fake = patch
    # Mantener crominancia de la toma y limitar cambios bruscos de luminosidad.
    y = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    delta = cv2.cvtColor(fake, cv2.COLOR_BGR2GRAY).astype(np.float32) - y
    delta -= 0.55 * cv2.GaussianBlur(delta, (0, 0), 18)
    delta = 90 * np.tanh(delta / 90)
    inverse = cv2.invertAffineTransform(matrix)
    square = np.array([[[0, 0], [256, 0], [256, 256], [0, 256]]], dtype=np.float32)
    corners = cv2.transform(square, inverse)[0]
    x, y0 = np.maximum(0, np.floor(corners.min(0)).astype(int))
    x2, y2 = np.minimum(frame.shape[1::-1], np.ceil(corners.max(0)).astype(int))
    if x2 <= x or y2 <= y0:
        return frame
    inverse[:, 2] -= (x, y0)
    shift = cv2.warpAffine(delta * mask, inverse, (x2 - x, y2 - y0))
    roi = frame[y0:y2, x:x2]
    roi[:] = (
        np.rint(roi.astype(np.float32) + shift[..., None]).clip(0, 255).astype(np.uint8)
    )
    return frame


def compose_lab(frame: np.ndarray, patch: tuple | None) -> np.ndarray:
    if patch is None:
        return frame
    matrix, mask, crop, fake = patch
    valid = mask > 0.2
    if valid.sum() < 50:
        return frame
    a, b = [cv2.cvtColor(x, cv2.COLOR_BGR2LAB).astype(np.float32) for x in (crop, fake)]
    for c in (1, 2):
        ref, raw = a[..., c][valid], b[..., c][valid]
        scale = np.clip((ref.std() + 1e-4) / (raw.std() + 1e-4), 0.7, 1.3)
        b[..., c] = (b[..., c] - raw.mean()) * scale + ref.mean()
    mass = cv2.GaussianBlur(mask, (0, 0), 21)
    diff = cv2.GaussianBlur((a[..., 0] - b[..., 0]) * mask, (0, 0), 21) / np.maximum(
        mass, 1e-5
    )
    b[..., 0] += 0.75 * diff
    matched = cv2.cvtColor(np.rint(b).clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    inv = cv2.invertAffineTransform(matrix)
    corners = cv2.transform(
        np.array([[[0, 0], [256, 0], [256, 256], [0, 256]]], dtype=np.float32), inv
    )[0]
    x, y = np.maximum(0, np.floor(corners.min(0)).astype(int))
    u, v = np.minimum(frame.shape[1::-1], np.ceil(corners.max(0)).astype(int))
    if x >= u or y >= v:
        return frame
    inv[:, 2] -= (x, y)
    size = (u - x, v - y)
    rgb = cv2.warpAffine(matched, inv, size, borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpAffine(mask, inv, size)[..., None]
    roi = frame[y:v, x:u]
    roi[:] = np.rint(roi * (1 - alpha) + rgb * alpha).clip(0, 255).astype(np.uint8)
    return frame


def track(
    candidates: list[np.ndarray], previous: np.ndarray | None
) -> np.ndarray | None:
    if not candidates:
        return None
    if previous is None:
        return candidates[0] if len(candidates) == 1 else None
    points = min(candidates, key=lambda p: np.linalg.norm(p - previous))
    delta = float(np.max(np.abs(points - previous)))
    if delta > max(25.0, float(np.linalg.norm(previous[1] - previous[0]))):
        return None
    alpha = np.clip(delta / 25, 0.35, 0.90)
    return (previous + alpha * (points - previous)).astype(np.float32)


def gain(area: float) -> float:
    return float(np.clip((area - 0.06) / 0.08, 0, 1))


def prepare(
    capture: cv2.VideoCapture,
    total: int,
    cache: Path,
    adaptive: bool = False,
    *,
    arc_root: str | Path | None = None,
    seg_path: str | Path | None = None,
    landmarker_path: str | Path | None = None,
) -> None:
    import mediapipe as mp
    from transformers import Sapiens2ForSemanticSegmentation

    seg = Path(seg_path) if seg_path is not None else DEFAULT_PRETRAINED / "seg"
    landmarker_file = (
        Path(landmarker_path)
        if landmarker_path is not None
        else DEFAULT_PRETRAINED / "face_landmarker.task"
    )
    kwargs = {
        "name": "buffalo_l",
        "allowed_modules": ["detection"],
        "providers": ["CUDAExecutionProvider"],
    }
    if arc_root is not None:
        kwargs["root"] = str(arc_root)
    app = FaceAnalysis(**kwargs)
    app.prepare(ctx_id=0, det_size=(640, 640))
    model: torch.nn.Module = Sapiens2ForSemanticSegmentation.from_pretrained(
        str(seg), local_files_only=True
    )
    torch.nn.Module.to(
        model.eval().requires_grad_(False), device="cuda", dtype=torch.bfloat16
    )
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(landmarker_file))
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
    matrices = np.zeros((total, 2, 3), np.float32)
    masks = np.zeros((total, 256, 256), np.uint8)
    previous = None
    mesh_count = 0
    detections = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for i in range(total):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Lectura incompleta en {i}")
            faces = app.get(frame)
            detections.append(len(faces))
            if adaptive:
                points = track([f.kps for f in faces], previous)
            else:
                points = faces[0].kps if len(faces) == 1 else None
            if points is None:
                previous = None
                continue
            if (
                not adaptive
                and previous is not None
                and np.max(np.abs(points - previous)) < 10
            ):
                points = 0.65 * points + 0.35 * previous
            previous = points
            matrix = estimate_norm(points, 256)
            expanded = matrix.copy()
            expanded[:, 2] += (64, 128)
            rgb = cv2.cvtColor(
                cv2.warpAffine(frame, expanded, (384, 512)), cv2.COLOR_BGR2RGB
            )
            result = landmarker.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            )
            mesh = None
            if result.face_landmarks:
                mesh = np.array(
                    [
                        (p.x * 384 - 64, p.y * 512 - 128)
                        for p in result.face_landmarks[0]
                    ]
                )
                mesh_count += 1
            data = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float()[None] / 255
            data = torch.nn.functional.interpolate(
                data, scale_factor=2, mode="bilinear"
            )
            logits = model(((data - mean) / std).bfloat16()).logits
            labels = logits[0, :, 256:768:2, 128:640:2].argmax(0).byte().cpu().numpy()
            mask = semantic_mask(labels, mesh)
            opacity = (
                gain(float(mask.mean())) if adaptive else float(mask.mean() > 0.12)
            )
            if opacity > 0:
                matrices[i] = matrix
                masks[i] = np.rint(mask * 255 * opacity).astype(np.uint8)
            if i % 300 == 0:
                print(
                    "segmentación",
                    i,
                    "mallas",
                    mesh_count,
                    "área",
                    round(float(mask.mean()), 3),
                    flush=True,
                )
    stats = {
        "frames": total,
        "mesh": mesh_count,
        "masked": int(np.count_nonzero(masks.max((1, 2)))),
    }
    np.savez_compressed(cache, matrices=matrices, masks=masks, detections=detections)
    cache.with_suffix(".json").write_text(json.dumps(stats))
    print(stats)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    cv2.setNumThreads(2)
    capture = cv2.VideoCapture(args.video)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    end = args.end if args.end > 0 else total
    if not capture.isOpened() or not 0 <= args.start < end <= total or fps <= 0:
        raise ValueError("Video o intervalo inválido")
    video_hash = digest(Path(args.video))
    if args.prepare:
        seg = args.seg or args.pretrained_dir / "seg"
        landmarker = args.landmarker or args.pretrained_dir / "face_landmarker.task"
        prepare(
            capture,
            total,
            Path(args.cache),
            args.adaptive,
            arc_root=args.arc_root,
            seg_path=seg,
            landmarker_path=landmarker,
        )
        capture.release()
        Path(args.cache).with_suffix(".origin.json").write_text(
            json.dumps(
                {
                    "video": video_hash,
                    "adaptive": args.adaptive,
                    "cache": digest(Path(args.cache)),
                }
            )
        )
        return
    cache_hash = digest(Path(args.cache))
    origin_path = Path(args.cache).with_suffix(".origin.json")
    if origin_path.exists():
        origin = json.loads(origin_path.read_text())
    else:
        # Caché V2 original, verificada y congelada antes de E0.
        origin = {
            "adaptive": False,
            "video": "31da842aae875be7d15e0fe0a9fb551775e61294230ff57d041d75e2fcd8fba5",
            "cache": "527d1fd9d26330881de6f34f5ad3ae6da83c444678b2100af4ed2f9541d996b1",
        }
    if origin != {"video": video_hash, "adaptive": args.adaptive, "cache": cache_hash}:
        raise ValueError("Máscaras sin procedencia válida para esta toma")
    checkpoint_hash = digest(Path(args.checkpoint))
    with np.load(args.cache) as cache:
        matrices, masks = cache["matrices"], cache["masks"]
    if len(matrices) != total or len(masks) != total:
        raise ValueError("Las máscaras no corresponden a la duración")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    generator = Generator(image_size=256, embedding_dim=512).cuda().eval()
    generator.load_state_dict(checkpoint["generator"])
    identity = checkpoint["identity"]["source"].cuda()
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        *(["-ss", str(args.start / fps)] if args.start else []),
        "-i",
        args.video,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
    ]
    if end < total:
        command.extend(["-t", str((end - args.start) / fps)])
    command.append(args.out)
    skipped = []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        if encoder.stdin is None:
            raise RuntimeError("FFmpeg sin entrada")
        for i in range(end):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Fotograma ilegible: {i}")
            if i < args.start:
                continue
            patch = None
            if masks[i].any():
                crop = cv2.warpAffine(frame, matrices[i], (256, 256))
                fake = to_bgr(generator(to_tensor(crop), identity))
                patch = matrices[i], masks[i].astype(np.float32) / 255, crop, fake
            before = frame.copy()
            composed = (compose_lab if args.lab else compose)(frame, patch)
            if patch is None or np.array_equal(before, composed):
                skipped.append(i)
            encoder.stdin.write(composed.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Falló la codificación")
    capture.release()
    output = Path(args.out)
    output.with_suffix(".render.json").write_text(
        json.dumps(
            {
                **origin,
                "lab": args.lab,
                "checkpoint": checkpoint_hash,
                "output": digest(output),
                "frames": end - args.start,
                "skipped": skipped,
            },
            indent=2,
        )
    )
    processed = end - args.start - len(skipped)
    print(
        "terminado",
        args.out,
        "procesados",
        processed,
        "sin cambio",
        end - args.start - processed,
    )


if __name__ == "__main__":
    main()
