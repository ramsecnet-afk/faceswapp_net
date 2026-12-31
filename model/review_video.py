"""Control independiente de videos terminados. Nunca exporta recortes fuente."""
import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from insightface.app import FaceAnalysis
from insightface.utils.face_align import estimate_norm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "inputs" / "crops"


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def prototype(features: np.ndarray) -> np.ndarray:
    return normalize(normalize(features).mean(0))


def chroma_error(original: np.ndarray, output: np.ndarray) -> float:
    diff = output.astype(np.float32) - original.astype(np.float32)
    return float(np.percentile(np.ptp(diff, axis=2), 99))


def frozen(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    return bool(cv2.absdiff(a, b).mean() > 1 and cv2.absdiff(c, d).mean() < 0.2)


def reference(model, folder: str, count: int, data_dir: str | Path | None = None) -> np.ndarray:
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    paths = sorted((root / folder).glob("*.jpg"))[-count:]
    if len(paths) != count:
        raise ValueError("Faltan ejemplos reservados")
    # Invertir el margen horizontal de la alineación InsightFace 128 x 2.
    images = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (256, 256):
            raise ValueError("Recorte de referencia inválido")
        images.append(cv2.resize(image[:224, 16:240], (112, 112)))
    return prototype(np.concatenate([model.get_feat(images[i:i+8]) for i in range(0, count, 8)]))


def mouth(landmarker, image: np.ndarray) -> float | None:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        return None
    points = np.array([(p.x, p.y) for p in result.face_landmarks[0]])
    return float(np.linalg.norm(points[13]-points[14]) / max(np.linalg.norm(points[33]-points[263]), 1e-6))


def evaluate(
    paths: list[Path],
    out: Path,
    landmarker,
    *,
    target_video: str | Path,
    arc_root: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> None:
    kwargs = {
        "name": "buffalo_l",
        "allowed_modules": ["detection", "recognition"],
        "providers": ["CUDAExecutionProvider"],
    }
    if arc_root is not None:
        kwargs["root"] = str(arc_root)
    app = FaceAnalysis(**kwargs)
    app.prepare(ctx_id=0, det_size=(640, 640))
    recognition = app.models["recognition"]
    source = reference(recognition, "source", 54, data_dir=data_dir)
    target = reference(recognition, "target", 37, data_dir=data_dir)
    streams = [cv2.VideoCapture(path) for path in [str(target_video), *map(str, paths)]]
    expected = int(streams[0].get(cv2.CAP_PROP_FRAME_COUNT))
    if not expected or any(not s.isOpened() for s in streams):
        raise ValueError("No se abrió la comparación")
    pauses = [0] * len(streams)
    previous = []
    rows = []
    sheet = []
    for i in range(expected):
        frames = [s.read()[1] for s in streams]
        if any(f is None or f.shape != frames[0].shape for f in frames):
            raise RuntimeError(f"Flujos de distinto tamaño o truncados en {i}")
        small = [cv2.resize(f, (240, 135)) for f in frames]
        if previous:
            for j in range(1, len(streams)):
                pauses[j] += int(frozen(previous[0], small[0], previous[j], small[j]))
        previous = small
        if i % 30 != 15:
            continue
        faces = app.get(frames[0])
        if len(faces) != 1:
            continue
        matrix = estimate_norm(faces[0].kps, 112)
        aligned = [cv2.warpAffine(f, matrix, (112, 112)) for f in frames]
        features = normalize(recognition.get_feat(aligned))
        large = estimate_norm(faces[0].kps, 256)
        large[:, 2] += 48
        crops = [cv2.warpAffine(f, large, (352, 352)) for f in frames]
        if i // 30 in (3, 7, 19, 33, 46, 64, 74, 86, 99, 112, 129, 148):
            sheet.append(np.hstack([cv2.resize(f, (220, 220)) for f in crops]))
        rows.append({"frame": i, "src": (features @ source).tolist(), "tgt": (features @ target).tolist(),
                     "mouth": [mouth(landmarker, f) for f in crops],
                     "chroma": [chroma_error(aligned[0], f) for f in aligned]})
    for stream in streams:
        if stream.read()[0]:
            raise RuntimeError("Sobran fotogramas")
        stream.release()
    summary = {}
    for j, name in enumerate(["original", *[p.stem for p in paths]]):
        source_scores = np.array([r["src"][j] for r in rows])
        target_scores = np.array([r["tgt"][j] for r in rows])
        pairs = np.array([(r["mouth"][0], r["mouth"][j]) for r in rows
                          if r["mouth"][0] is not None and r["mouth"][j] is not None])
        if len(pairs) < 3:
            raise RuntimeError("Mediciones de boca insuficientes")
        summary[name] = {
            "frames": expected, "samples": len(rows), "new_freezes": pauses[j],
            "src_median": float(np.median(source_scores)), "tgt_median": float(np.median(target_scores)),
            "closer_to_src": int((source_scores > target_scores).sum()),
            "mouth_samples": len(pairs), "mouth_correlation": float(np.corrcoef(pairs.T)[0, 1]),
            "mouth_mae": float(np.abs(pairs[:, 0]-pairs[:, 1]).mean()),
            "chroma_p99_median": float(np.median([r["chroma"][j] for r in rows])),
        }
    out.with_suffix(".json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    if sheet:
        cv2.imwrite(str(out.with_suffix(".png")), np.vstack(sheet))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--target-video", required=True, type=Path)
    parser.add_argument("--arc-root", default=None, help="Directorio de modelos de insightface.")
    parser.add_argument("--crops-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--landmarker",
        type=Path,
        default=PROJECT_ROOT / "pretrained" / "face_landmarker.task",
    )
    parser.add_argument("videos", type=Path, nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.landmarker))
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        evaluate(
            args.videos,
            args.out,
            detector,
            target_video=args.target_video,
            arc_root=args.arc_root,
            data_dir=args.crops_dir,
        )
