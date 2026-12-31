"""Renderiza 1→2 con caché adaptativa y 2→1 con seguimiento adaptativo en una sola pasada."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from fractions import Fraction
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from apply_hybrid_swap import gain, to_bgr, to_tensor, track
from architecture22 import Generator
from c2_experiment import (
    CACHE,
    ORAL_CLASSES,
    SEG,
    TARGET,
    compose_lab_mode,
    semantic_mask_mode,
)
from insightface.app import FaceAnalysis
from insightface.utils.face_align import estimate_norm
from review_video import digest
from runtime_paths import ARC_ROOT, PRETRAINED, ROOT, add_path_arguments
from transformers import Sapiens2ForSemanticSegmentation

OUT = ROOT / "version5"
FINAL = OUT / "final"
VIDEO1 = OUT / "inputs/video1.mp4"
CHECKPOINT = OUT / "model/checkpoints/best.pt"
SELECTION = OUT / "selection.json"
ORAL = ROOT / "version4/oral.npz"
LANDMARKER = PRETRAINED / "face_landmarker.task"
SIGMA = 1.8


def attenuate(base: np.ndarray, labels: np.ndarray) -> np.ndarray:
    oral = np.isin(labels, ORAL_CLASSES).astype(np.float32)
    return np.clip(base * (1 - cv2.GaussianBlur(oral, (0, 0), SIGMA)), 0, 1)


def load_generator() -> tuple[Generator, dict, torch.Tensor, torch.Tensor]:
    selected = json.loads(SELECTION.read_text())
    if selected.get("stage") != "F" or digest(CHECKPOINT) != selected["sha256"]:
        raise ValueError("Pesos finales no verificados")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if checkpoint.get("stage") != "F":
        raise ValueError("Etapa de pesos incorrecta")
    generator = Generator(image_size=256, embedding_dim=512).cuda().eval()
    generator.load_state_dict(checkpoint["generator"])
    identity = checkpoint["identity"]["source"].cuda()
    reverse_identity = checkpoint["identity"]["target"].cuda()
    return generator, checkpoint, identity, reverse_identity


def video_start(path: Path) -> float:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=start_time", "-of", "default=nk=1:nw=1", str(path)]
    ).decode().strip()
    return max(0.0, float(raw or 0.0))


def encoder_command(
    out: Path, width: int, height: int, rate: str, input_video: Path,
    offset: float = 0.0,
) -> list[str]:
    shift = ["-itsoffset", f"{offset:.6f}"] if offset > 0 else []
    return [
        "ffmpeg", "-nostdin", "-v", "error", "-n", *shift, "-f", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", rate, "-i", "pipe:0",
        "-i", str(input_video), "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(out),
    ]


@torch.inference_mode()
def detail_luma(fake: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Refuerza solo el contraste local de la predicción, sin textura del destino."""
    y = cv2.cvtColor(fake, cv2.COLOR_BGR2GRAY).astype(np.float32)
    high = y - cv2.GaussianBlur(y, (0, 0), 1.1)
    delta = np.clip(0.35 * high, -5, 5) * np.clip(mask, 0, 1)
    return np.clip(fake + np.rint(delta[..., None]), 0, 255).astype(np.uint8)


@torch.inference_mode()
def render_song(out: Path, *, detail: bool = False) -> None:
    if out.exists():
        raise FileExistsError(out)
    origin = json.loads((CACHE.parent / "adaptive.origin.json").read_text())
    if origin != {"adaptive": True, "video": digest(TARGET), "cache": digest(CACHE)}:
        raise ValueError("Caché adaptativa incompatible")
    e3 = json.loads((ROOT / "version4/E3_tight.render.json").read_text())
    if digest(ORAL) != e3["oral"] or e3["cache"] != origin["cache"]:
        raise ValueError("Caché oral incompatible")
    generator, _, identity, _ = load_generator()
    with np.load(CACHE) as cache:
        matrices, masks = cache["matrices"], cache["masks"]
    with np.load(ORAL) as cache:
        oral = cache["oral"]
    video = cv2.VideoCapture(str(TARGET))
    n = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if (
        n != 4624
        or video.get(cv2.CAP_PROP_FPS) != 30
        or len(masks) != n
        or len(matrices) != n
        or len(oral) != n
    ):
        raise ValueError("Toma incompatible")
    command = encoder_command(out, 1920, 1080, "30", TARGET)
    started = time.time()
    skipped = 0
    oral_pixels = 0
    reduced_pixels = 0
    detail_energy = 0.0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        if encoder.stdin is None:
            raise RuntimeError("FFmpeg sin entrada")
        for i in range(n):
            ok, frame = video.read()
            if not ok or frame.shape != (1080, 1920, 3):
                raise RuntimeError(f"Fotograma ilegible: {i}")
            matrix = matrices[i]
            base = masks[i].astype(np.float32) / 255
            blend = attenuate(base, oral[i])
            crop = cv2.warpAffine(frame, matrix, (256, 256))
            fake = to_bgr(generator(to_tensor(crop), identity))
            if detail:
                enhanced = detail_luma(fake, blend)
                detail_energy += float(cv2.absdiff(fake, enhanced).mean())
                fake = enhanced
            result = compose_lab_mode(
                frame.copy(), matrix, crop, fake, blend, base > 0.2, base
            )
            if np.array_equal(frame, result):
                skipped += 1
            oral_pixels += int((oral[i] > 0).sum())
            reduced_pixels += int(((base - blend) > 0.5 / 255).sum())
            encoder.stdin.write(result.tobytes())
            if i % 500 == 0:
                print("1→2", i, round(time.time() - started, 1), flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Falló FFmpeg")
    video.release()
    manifest = {
        **origin, "direction": "video1_to_video2", "frames": n, "skipped": skipped,
        "oral_pixels": oral_pixels, "reduced_pixels": reduced_pixels, "sigma": SIGMA,
        "checkpoint": digest(CHECKPOINT), "oral": digest(ORAL), "output": digest(out),
        "elapsed": time.time() - started, "audio": "copy",
    }
    if detail:
        manifest["detail"] = {
            "sigma": 1.1, "gain": 0.35, "limit": 5, "mean_abs_delta": detail_energy / n,
            "code_sha256": digest(Path(__file__)),
        }
    out.with_suffix(".render.json").write_text(json.dumps(manifest, indent=2))
    print("terminado 1→2", out, "omitidos", skipped, round(time.time() - started, 1),
          flush=True)


@torch.inference_mode()
def render_reverse(out: Path, limit: int = 0) -> None:
    if out.exists():
        raise FileExistsError(out)
    input_hash = digest(VIDEO1)
    generator, _, _, identity = load_generator()
    cv2.setNumThreads(2)
    capture = cv2.VideoCapture(str(VIDEO1))
    if not capture.isOpened():
        raise RuntimeError("No se abrió el video 1")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    n = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width != 1280 or height != 720 or n <= 0 or fps <= 0:
        raise ValueError("Geometría inesperada del video 1")
    total = min(n, limit) if limit > 0 else n
    rate = str(Fraction(fps).limit_denominator(1001))
    app = FaceAnalysis(
        name="buffalo_l", root=str(ARC_ROOT),
        allowed_modules=["detection"], providers=["CUDAExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    segmenter = Sapiens2ForSemanticSegmentation.from_pretrained(
        str(SEG), local_files_only=True
    )
    segmenter = torch.nn.Module.to(
        segmenter.eval().requires_grad_(False), device="cuda", dtype=torch.bfloat16
    )
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER))
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
    command = encoder_command(out, width, height, rate, VIDEO1, video_start(VIDEO1))
    started = time.time()
    previous = None
    skipped = 0
    masked = 0
    meshes = 0
    with (
        mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker,
        subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
    ):
        if encoder.stdin is None:
            raise RuntimeError("FFmpeg sin entrada")
        for i in range(total):
            ok, frame = capture.read()
            if not ok or frame.shape != (height, width, 3):
                raise RuntimeError(f"Fotograma ilegible: {i}")
            faces = app.get(frame)
            points = track([f.kps for f in faces], previous)
            result_frame = frame
            if points is None:
                previous = None
            else:
                previous = points
                matrix = estimate_norm(points, 256)
                expanded = matrix.copy()
                expanded[:, 2] += (64, 128)
                rgb = cv2.cvtColor(
                    cv2.warpAffine(frame, expanded, (384, 512)), cv2.COLOR_BGR2RGB
                )
                mesh_result = landmarker.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                )
                mesh = None
                if mesh_result.face_landmarks:
                    mesh = np.array(
                        [(p.x * 384 - 64, p.y * 512 - 128)
                         for p in mesh_result.face_landmarks[0]],
                        dtype=np.float32,
                    )
                    meshes += 1
                data = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float()[None] / 255
                data = torch.nn.functional.interpolate(
                    data, scale_factor=2, mode="bilinear"
                )
                labels = (
                    segmenter(((data - mean) / std).bfloat16())
                    .logits[:, :, 256:768:2, 128:640:2]
                    .argmax(1)[0]
                    .byte()
                    .cpu()
                    .numpy()
                )
                base = semantic_mask_mode(labels, mesh, True)
                opacity = gain(float(base.mean()))
                base = base * opacity
                if opacity > 0 and int((base > 0.2).sum()) >= 50:
                    blend = attenuate(base, labels)
                    crop = cv2.warpAffine(frame, matrix, (256, 256))
                    fake = to_bgr(generator(to_tensor(crop), identity))
                    result_frame = compose_lab_mode(
                        frame.copy(), matrix, crop, fake, blend, base > 0.2, base
                    )
                    masked += 1
            if np.array_equal(frame, result_frame):
                skipped += 1
            encoder.stdin.write(result_frame.tobytes())
            if i % 250 == 0:
                print("2→1", i, total, "mallas", meshes, "aplicados", masked,
                      "omitidos", skipped, round(time.time() - started, 1),
                      flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Falló FFmpeg")
    if limit == 0 and capture.read()[0]:
        raise ValueError("Fotogramas adicionales en el video 1")
    capture.release()
    if digest(VIDEO1) != input_hash:
        raise ValueError("El video 1 cambió durante el render")
    manifest = {
        "direction": "video2_to_video1", "input": input_hash, "frames": total,
        "source_frames": n, "masked": masked, "meshes": meshes, "skipped": skipped,
        "checkpoint": digest(CHECKPOINT), "output": digest(out), "sigma": SIGMA,
        "adaptive": True, "fps": rate, "width": width, "height": height,
        "elapsed": time.time() - started, "audio": "copy", "limit": limit,
    }
    out.with_suffix(".render.json").write_text(json.dumps(manifest, indent=2))
    print("terminado 2→1", out, "aplicados", masked, "omitidos", skipped,
          round(time.time() - started, 1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.add_argument("mode", choices=["song", "reverse"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    if args.detail:
        if args.mode != "song" or not args.out or args.out.with_suffix(".render.json").exists():
            parser.error("--detail requiere song y --out nuevo")
        render_song(args.out, detail=True)
        return
    FINAL.mkdir(parents=True, exist_ok=True)
    if args.mode == "song":
        render_song(args.out or FINAL / "video1_to_2.mp4")
    else:
        render_reverse(args.out or FINAL / "video2_to_1.mp4", args.limit)


if __name__ == "__main__":
    main()
