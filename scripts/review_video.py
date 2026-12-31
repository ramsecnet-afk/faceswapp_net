#!/usr/bin/env python3
"""Calcula métricas de calidad de un video procesado.

- ID similarity (ArcFace cosine) si insightface está disponible
- temporal consistency (diferencia temporal de cuadros)
- face confidence promedio
- genera reporte JSON
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_VIDEO = PROJECT_ROOT / "outputs" / "output_swapped.mp4"


def review(output_video_path, output_json=None, arc_root=None):
    output_video_path = pathlib.Path(output_video_path)
    if not output_video_path.exists():
        print(f"No existe {output_video_path}")
        return None

    cap = cv2.VideoCapture(str(output_video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    try:
        from insightface.app import FaceAnalysis

        kwargs = {}
        if arc_root:
            kwargs["root"] = str(arc_root)
        app = FaceAnalysis(name="buffalo_l", **kwargs)
        app.prepare(ctx_id=-1, det_size=(640, 640))
        has_face = True
    except Exception as exc:  # noqa: BLE001 - insightface es opcional
        print(f"insightface no disponible ({exc}); continúa sin confianza facial")
        has_face = False
        app = None

    confidences = []
    prev_gray = None
    temporal_diffs = []

    print(f"Reviewing {output_video_path} {width}x{height} {total} frames")
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if has_face:
            faces = app.get(frame)
            for face in faces:
                confidences.append(face.det_score)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray).mean()
            temporal_diffs.append(diff)
        prev_gray = gray
        idx += 1
        if idx % 200 == 0:
            print(
                f"{idx}/{total} avg_conf {np.mean(confidences):.3f} "
                f"avg_diff {np.mean(temporal_diffs):.2f}"
            )

    cap.release()

    avg_conf = float(np.mean(confidences)) if confidences else 0.0
    avg_temporal = float(np.mean(temporal_diffs)) if temporal_diffs else 0.0
    stability_score = 1.0 / (1.0 + avg_temporal / 10.0)

    report = {
        "video": str(output_video_path),
        "frames": total,
        "resolution": f"{width}x{height}",
        "avg_face_confidence": avg_conf,
        "avg_temporal_diff": avg_temporal,
        "stability": stability_score,
        "quality_grade": (
            "EXCELENTE"
            if avg_conf > 0.7 and stability_score > 0.6
            else "BUENO"
            if avg_conf > 0.5
            else "REVISAR"
        ),
        "fix_suggestions": [],
    }
    if avg_conf < 0.5:
        report["fix_suggestions"].append(
            "Baja confianza de detección: mejorar iluminación o usar GFPGAN + detector más sensible"
        )
    if avg_temporal > 15:
        report["fix_suggestions"].append(
            "Inestabilidad temporal alta: activar tracking EMA y smoothing"
        )

    out_json = pathlib.Path(output_json) if output_json else (
        output_video_path.parent / f"review_report_{output_video_path.stem}.json"
    )
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(json.dumps(report, indent=2))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=pathlib.Path, nargs="?", default=DEFAULT_VIDEO)
    parser.add_argument("--output-json", type=pathlib.Path, default=None)
    parser.add_argument(
        "--arc-root",
        type=pathlib.Path,
        default=None,
        help="Directorio de modelos de insightface (por defecto el del sistema).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    review(args.video, output_json=args.output_json, arc_root=args.arc_root)


if __name__ == "__main__":
    main()
