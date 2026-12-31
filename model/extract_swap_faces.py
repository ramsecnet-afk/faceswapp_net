"""Prepara recortes alineados para entrenar el modelo de intercambio facial.

El detector se usa solo para localizar y alinear rostros; no forma parte de la
red generadora, discriminadora ni del modelo que se guarda.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.utils.face_align import norm_crop

IMAGE_SIZE = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--every-seconds", type=float, default=1.0)
    parser.add_argument("--references", help="Carpeta de fotos de la persona fuente")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--arc-root", default=None, help="Directorio de modelos de insightface.")
    return parser.parse_args()


def reference_embeddings(app: FaceAnalysis, folder: str | None) -> np.ndarray | None:
    if not folder:
        return None
    vectors: list[np.ndarray] = []
    for image_path in sorted(Path(folder).iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        faces = app.get(image)
        if faces:
            faces.sort(key=lambda f: float(np.prod(f.bbox[2:] - f.bbox[:2])), reverse=True)
            vectors.append(faces[0].normed_embedding)
    return np.stack(vectors) if vectors else None


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    kwargs = {"name": "buffalo_l", "providers": ["CPUExecutionProvider"]}
    if args.arc_root is not None:
        kwargs["root"] = args.arc_root
    app = FaceAnalysis(**kwargs)
    app.prepare(ctx_id=-1, det_size=(640, 640))
    references = reference_embeddings(app, args.references)

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise SystemExit(f"No se pudo abrir {args.video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_step = max(1, round(fps * args.every_seconds))
    frame_index = 0
    saved = 0
    rows = []
    previous_thumbs: list[np.ndarray] = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if frame_index % frame_step != 0:
            frame_index += 1
            continue
        faces = app.get(image)
        if len(faces) == 0:
            frame_index += 1
            continue
        faces.sort(key=lambda f: float(np.prod(f.bbox[2:] - f.bbox[:2])), reverse=True)
        face = faces[0]
        x1, y1, x2, y2 = face.bbox
        if x2 - x1 < 96 or y2 - y1 < 96 or face.det_score < 0.45:
            frame_index += 1
            continue
        if references is not None:
            identity_score = float(np.max(references @ face.normed_embedding))
            if identity_score < 0.30:
                frame_index += 1
                continue
        else:
            identity_score = None
        crop = norm_crop(image, landmark=face.kps, image_size=IMAGE_SIZE)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        thumbnail = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        if any(float(np.mean(np.abs(thumbnail - previous))) < 4.0 for previous in previous_thumbs):
            frame_index += 1
            continue
        filename = f"{args.label}_{saved:05d}.jpg"
        cv2.imwrite(str(output / filename), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({
            "file": filename, "time": round(frame_index / fps, 3), "faces": len(faces),
            "det_score": round(float(face.det_score), 4),
            "identity_score": None if identity_score is None else round(identity_score, 4),
            "bbox": [round(float(value), 1) for value in face.bbox],
        })
        previous_thumbs.append(thumbnail)
        if len(previous_thumbs) > 80:
            previous_thumbs = previous_thumbs[-80:]
        saved += 1
        if args.max_frames and saved >= args.max_frames:
            break
        if saved % 100 == 0:
            print(args.label, "recortes:", saved, flush=True)
        frame_index += 1
    capture.release()
    (output / f"{args.label}.json").write_text(json.dumps(rows, indent=2))
    print(args.label, "guardados:", saved, "de", frame_index + 1, "fotogramas")


if __name__ == "__main__":
    main()
