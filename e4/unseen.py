"""Prueba interna antes de codificar, sin audio ni exportación de fotogramas."""

import json
import math

import cv2
import numpy as np
import torch
from apply_hybrid_swap import prepare, to_bgr, to_tensor
from c2_experiment import CACHE, SEG, compose_lab_mode
from evaluate import temporal
from expressions import OUT
from hybrid_faceswap import Generator
from insightface.app import FaceAnalysis
from review_video import digest, face_features, judge_model, references
from runtime_paths import ARC_ROOT, add_path_arguments
from tight import attenuate, segment
from transformers import Sapiens2ForSemanticSegmentation


def check_clip(frames: int, fps: float, same: bool) -> None:
    if same or not math.isfinite(fps) or fps <= 0 or not 15 <= frames / fps <= 30:
        raise ValueError("Se requiere otra toma autorizada, de 15 a 30 segundos")


def verdict(total: int, measured: int, margin: float) -> bool:
    return total > 0 and measured / total >= 0.95 and margin > 0.20


@torch.inference_mode()
def main() -> None:
    cv2.setNumThreads(2)
    clip = OUT / "unseen/target.mp4"
    run = OUT / "unseen/e4"
    if not clip.is_file() or clip.is_symlink():
        raise ValueError("Falta el segundo clip destino autorizado")
    song_hash = json.loads(CACHE.with_suffix(".origin.json").read_text())["video"]
    sha = digest(clip)
    stream = cv2.VideoCapture(str(clip))
    n = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = stream.get(cv2.CAP_PROP_FPS)
    check_clip(n, fps, sha == song_hash)
    checkpoint = OUT / "E4/checkpoints/best.pt"
    selected = json.loads((OUT / "selection.json").read_text())
    if selected["stage"] != "E4" or digest(checkpoint) != selected["sha256"]:
        raise ValueError("Pesos distintos de E4")
    run.mkdir(exist_ok=False)
    cache = run / "clip.npz"
    prepare(stream, n, cache, adaptive=True)
    stream.release()
    with np.load(cache) as data:
        matrices, masks, detections = data["matrices"], data["masks"], data["detections"]
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    generator = Generator(image_size=256, embedding_dim=512).cuda().eval()
    generator.load_state_dict(ck["generator"])
    identity = ck["identity"]["source"].cuda()
    parser = Sapiens2ForSemanticSegmentation.from_pretrained(str(SEG), local_files_only=True)
    torch.nn.Module.to(parser.eval().requires_grad_(False), device="cuda", dtype=torch.bfloat16)
    bounds = json.loads((CACHE.parent / "windows.json").read_text())
    app = FaceAnalysis(name="buffalo_l", root=str(ARC_ROOT),
                       allowed_modules=["recognition", "detection"], providers=["CUDAExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    judge = judge_model()
    arc = app.models["recognition"]
    _, source = references(arc, judge, "source", bounds["source"]["test"])
    _, target = references(arc, judge, "target", bounds["target"]["val"])
    stream = cv2.VideoCapture(str(clip))
    previous = None
    old_mask = None
    scores, flows = [], []
    for i in range(n):
        ok, frame = stream.read()
        if not ok:
            raise ValueError(f"Clip truncado: {i}")
        matrix = matrices[i]
        base = masks[i].astype(np.float32) / 255
        if detections[i] != 1 or (base > 0.2).sum() < 50:
            previous = None
            continue
        labels = segment(parser, [frame], [matrix])[0]
        crop = cv2.warpAffine(frame, matrix, (256, 256))
        fake = to_bgr(generator(to_tensor(crop), identity))
        result = compose_lab_mode(frame.copy(), matrix, crop, fake, attenuate(base, labels), base > 0.2, base)
        if np.array_equal(frame, result):
            previous = None
            continue
        pair = [crop, cv2.warpAffine(result, matrix, (256, 256))]
        tiles = [cv2.resize(x[:224, 16:240], (160, 160), interpolation=cv2.INTER_AREA) for x in pair]
        feats = face_features(judge, tiles)
        scores.append((feats @ (source - target)).tolist())
        current = [cv2.cvtColor(cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY) for x in pair]
        mask = cv2.resize(base, (128, 128))
        if previous is not None:
            flows.append(temporal(previous, current, old_mask, mask))
        previous, old_mask = current, mask
    if stream.read()[0] or digest(clip) != sha:
        raise ValueError("Cambió la toma o difiere la duración")
    stream.release()
    if not scores or not flows:
        raise ValueError("No hay pares comparables")
    original, margin = np.mean(scores, axis=0).tolist()
    report = {"n": n, "measured": len(scores), "original_margin": original, "margin": margin,
              "flow_pairs": len(flows), "flow_mean": np.mean(flows, axis=0).tolist(),
              "passes": verdict(n, len(scores), margin) and original < 0, "encoded": False}
    with (run / "summary.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(report)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.parse_args()
    main()
