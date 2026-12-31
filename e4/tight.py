"""Una sola codificación por ejecución. Reutiliza las máscaras faciales adaptativas."""

import argparse
import json
import subprocess

import cv2
import numpy as np
import torch
from apply_hybrid_swap import to_bgr, to_tensor
from c2_experiment import CACHE, CHECKPOINT, ORAL_CLASSES, SEG, TARGET, compose_lab_mode
from expressions import OUT
from hybrid_faceswap import Generator
from review_video import digest
from runtime_paths import add_path_arguments
from transformers import Sapiens2ForSemanticSegmentation


def attenuate(base: np.ndarray, labels: np.ndarray) -> np.ndarray:
    oral = np.isin(labels, ORAL_CLASSES).astype(np.float32)
    return np.clip(base * (1 - cv2.GaussianBlur(oral, (0, 0), 1.8)), 0, 1)


def segment(model, frames, matrices):
    rgbs = []
    for frame, matrix in zip(frames, matrices, strict=True):
        expanded = matrix.copy()
        expanded[:, 2] += (64, 128)
        rgbs.append(cv2.cvtColor(cv2.warpAffine(frame, expanded, (384, 512)), cv2.COLOR_BGR2RGB))
    data = torch.from_numpy(np.stack(rgbs)).cuda().permute(0, 3, 1, 2).float() / 255
    data = torch.nn.functional.interpolate(data, scale_factor=2, mode="bilinear")
    mean = data.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = data.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    logits = model(((data - mean) / std).bfloat16()).logits
    return logits[:, :, 256:768:2, 128:640:2].argmax(1).byte().cpu().numpy()


@torch.inference_mode()
def render(stage: str) -> None:
    cv2.setNumThreads(2)
    checkpoint = CHECKPOINT if stage == "E3" else OUT / "E4/checkpoints/best.pt"
    output = OUT / f"{stage}_tight.mp4"
    if output.exists():
        raise FileExistsError(output)
    origin = json.loads(CACHE.with_suffix(".origin.json").read_text())
    if origin != {"adaptive": True, "video": digest(TARGET), "cache": digest(CACHE)}:
        raise ValueError("Caché incompatible")
    selected = json.loads((CACHE.parent / "selection.json").read_text())["runs"]["E3"]
    if stage == "E4":
        selected = json.loads((OUT / "selection.json").read_text())
    if digest(checkpoint) != selected["sha256"]:
        raise ValueError("Checkpoint distinto al seleccionado")
    with np.load(CACHE) as cache:
        matrices, masks = cache["matrices"], cache["masks"]
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    generator = Generator(image_size=256, embedding_dim=512).cuda().eval()
    generator.load_state_dict(ck["generator"])
    identity = ck["identity"]["source"].cuda()
    video = cv2.VideoCapture(str(TARGET))
    n = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if n != 4624 or video.get(cv2.CAP_PROP_FPS) != 30 or len(masks) != n or len(matrices) != n:
        raise ValueError("Toma incompatible")
    path = OUT / "oral.npz"
    model = None
    if stage == "E3":
        model = Sapiens2ForSemanticSegmentation.from_pretrained(str(SEG), local_files_only=True)
        torch.nn.Module.to(model.eval().requires_grad_(False), device="cuda", dtype=torch.bfloat16)
        oral = np.zeros_like(masks)
    else:
        base = json.loads((OUT / "E3_tight.render.json").read_text())
        if base["oral"] != digest(path) or base["cache"] != origin["cache"]:
            raise ValueError("Caché oral incompatible")
        with np.load(path) as saved:
            oral = saved["oral"]
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "1920x1080", "-r", "30", "-i", "pipe:0", "-i", str(TARGET),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(output),
    ]
    counts = []
    skipped = []
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        if encoder.stdin is None:
            raise RuntimeError("FFmpeg sin entrada")
        for i in range(0, n, 4):
            block = [video.read()[1] for _ in range(min(4, n-i))]
            if any(x is None or x.shape != (1080, 1920, 3) for x in block):
                raise RuntimeError(f"Video truncado: {i}")
            if model is not None:
                labels = segment(model, block, matrices[i:i+len(block)])
                oral[i:i+len(block)] = np.where(np.isin(labels, ORAL_CLASSES), labels, 0)
            for j, frame in enumerate(block, i):
                base_mask = masks[j].astype(np.float32) / 255
                blend = attenuate(base_mask, oral[j])
                matrix = matrices[j]
                crop = cv2.warpAffine(frame, matrix, (256, 256))
                fake = to_bgr(generator(to_tensor(crop), identity))
                result = compose_lab_mode(frame.copy(), matrix, crop, fake, blend, base_mask > 0.2, base_mask)
                if np.array_equal(frame, result):
                    skipped.append(j)
                counts.append([int((oral[j] > 0).sum()), int(((base_mask - blend) > 0.5 / 255).sum())])
                encoder.stdin.write(result.tobytes())
            if i % 400 == 0:
                print(stage, i, flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Falló FFmpeg")
    video.release()
    if stage == "E3":
        with path.open("xb") as f:
            np.savez_compressed(f, oral=oral)
    manifest = dict(**origin, stage=stage, frames=n, skipped=skipped, output=digest(output),
                    checkpoint=digest(checkpoint), oral=digest(path), sigma=1.8, counts=counts)
    output.with_suffix(".render.json").write_text(json.dumps(manifest))
    print("OK", stage, n, "omitidos", len(skipped), "64.5s", counts[1935])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.add_argument("stage", choices=["E3", "E4"])
    render(parser.parse_args().stage)
