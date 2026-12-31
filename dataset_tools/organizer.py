"""Organiza un directorio de fotos por persona y genera recortes alineados.

- Deduplica por pHash
- Detecta caras con landmarks (insightface buffalo_l)
- Alineación por similitud a plantilla ArcFace de 5 puntos
- Genera outputs/dataset/<persona>/{raw,face_crop,face_aligned_512,debug_landmarks}

Ejemplo:
    python dataset_tools/organizer.py --people-dir ./inputs/people --output-dir ./outputs/dataset
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import cv2
import imagehash
import numpy as np
from PIL import Image

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PEOPLE_DIR = PROJECT_ROOT / "inputs" / "people"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "dataset"

# Plantilla ArcFace 112x112 (réplica InsightFace)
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


def get_template(image_size: int):
    """Escala template 112 a tamaño deseado."""
    scale = image_size / 112.0
    return ARCFACE_TEMPLATE_112 * scale


def estimate_similarity_transform(src_pts, dst_pts):
    """Estima transformación de similitud (rotación+escala+traslación) con 5 puntos."""
    matrix, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
    if matrix is None:
        matrix = umeyama(src_pts, dst_pts)
    return matrix


def umeyama(src, dst):
    """Implementación simple de Umeyama para similitud."""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean
    cov = (dst_centered.T @ src_centered) / src.shape[0]
    u, _, vt = np.linalg.svd(cov)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    scale = np.trace(rotation @ cov) / (np.mean(np.sum(src_centered**2, axis=1)))
    scale = np.clip(scale, 0.2, 5.0)
    translation = dst_mean - scale * rotation @ src_mean
    matrix = np.zeros((2, 3), dtype=np.float32)
    matrix[:2, :2] = rotation * scale
    matrix[:, 2] = translation
    return matrix


def align_face(img, kps, image_size=512):
    """Alinea cara usando 5 landmarks y devuelve imagen alineada y matriz."""
    template = get_template(image_size)
    matrix = estimate_similarity_transform(kps, template)
    aligned = cv2.warpAffine(
        img,
        matrix,
        (image_size, image_size),
        borderValue=0.0,
        flags=cv2.INTER_LINEAR,
    )
    return aligned, matrix


def draw_landmarks(img, kps, bbox=None):
    dbg = img.copy()
    if bbox is not None:
        x1, y1, x2, y2 = bbox.astype(int)
        cv2.rectangle(dbg, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for x, y in kps.astype(int):
        cv2.circle(dbg, (int(x), int(y)), 3, (0, 0, 255), -1)
    return dbg


def phash_dedup(image_paths, thresh=6):
    seen = {}
    keep = []
    for path in image_paths:
        try:
            digest = imagehash.phash(Image.open(path))
            duplicate = any(abs(digest - previous) < thresh for previous in seen)
            if not duplicate:
                seen[digest] = path
                keep.append(path)
        except Exception as exc:  # noqa: BLE001 - se omite una imagen ilegible
            print(f"[skip phash] {path}: {exc}")
    return keep


def scan_people(people_root: pathlib.Path) -> dict[str, list[str]]:
    result = {}
    if not people_root.is_dir():
        raise FileNotFoundError(f"No existe el directorio de personas: {people_root}")
    for person in sorted(os.listdir(people_root)):
        person_dir = people_root / person
        if not person_dir.is_dir():
            continue
        result[person] = [
            str(person_dir / name)
            for name in sorted(os.listdir(person_dir))
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]
    return result


def detect_and_crop(
    aligned_size=512,
    use_debug=True,
    min_face_size=80,
    people_root: str | pathlib.Path | None = None,
    output_root: str | pathlib.Path | None = None,
):
    people_dir = pathlib.Path(people_root) if people_root is not None else DEFAULT_PEOPLE_DIR
    out_dir = pathlib.Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    data = scan_people(people_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        has_insight = True
        print("[organizer] insightface buffalo_l cargado CPU")
    except Exception as exc:  # noqa: BLE001 - se usa el respaldo sin detección
        print(f"[organizer] insightface no disponible: {exc} -> fallback sin detección")
        app = None
        has_insight = False

    for person, files in data.items():
        print(f"\n== {person}: {len(files)} origen")
        unique = phash_dedup(files)
        print(f" -> tras dedup: {len(unique)}")

        person_root = out_dir / person
        for sub in (
            "raw",
            "face_crop",
            "face_aligned_512",
            "face_aligned_112",
            "debug_landmarks",
            "augmented",
            "png_no_bg",
        ):
            (person_root / sub).mkdir(parents=True, exist_ok=True)

        count = 0
        metadata = []
        for src in unique:
            try:
                img = cv2.imread(src)
                if img is None:
                    print(f"[skip] no pudo leer {src}")
                    continue
                ext = pathlib.Path(src).suffix
                dst_raw = person_root / "raw" / f"{count:04d}{ext}"
                if not dst_raw.exists():
                    cv2.imwrite(str(dst_raw), img)

                if has_insight:
                    faces = app.get(img)
                    if not faces:
                        print(f"[no-face] {src}")
                        continue
                    face = max(
                        faces,
                        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                    )
                    bbox = face.bbox
                    kps = face.kps
                    width = bbox[2] - bbox[0]
                    height = bbox[3] - bbox[1]
                    if min(width, height) < min_face_size:
                        print(f"[small] {src} bbox {width}x{height}")
                        continue

                    x1, y1, x2, y2 = bbox.astype(int)
                    margin_ratio = 0.35
                    box_width = x2 - x1
                    box_height = y2 - y1
                    x1m = max(0, int(x1 - box_width * margin_ratio))
                    y1m = max(0, int(y1 - box_height * margin_ratio * 0.6))
                    x2m = min(img.shape[1], int(x2 + box_width * margin_ratio))
                    y2m = min(img.shape[0], int(y2 + box_height * margin_ratio * 0.6))
                    crop_margin = img[y1m:y2m, x1m:x2m]

                    aligned_512, matrix_512 = align_face(img, kps, image_size=aligned_size)
                    aligned_112, matrix_112 = align_face(img, kps, image_size=112)

                    if use_debug:
                        dbg = draw_landmarks(img, kps, bbox)
                        cv2.imwrite(
                            str(person_root / "debug_landmarks" / f"{count:04d}_landmarks.jpg"),
                            dbg,
                        )

                    cv2.imwrite(
                        str(person_root / "face_crop" / f"{count:04d}.jpg"), crop_margin
                    )
                    cv2.imwrite(
                        str(person_root / f"face_aligned_{aligned_size}" / f"{count:04d}.jpg"),
                        aligned_512,
                    )
                    cv2.imwrite(
                        str(person_root / "face_aligned_112" / f"{count:04d}.jpg"), aligned_112
                    )

                    metadata.append(
                        {
                            "src": src,
                            "bbox": bbox.tolist(),
                            "kps": kps.tolist(),
                            f"M_{aligned_size}": matrix_512.tolist(),
                            "M_112": matrix_112.tolist(),
                            "count": count,
                        }
                    )
                else:
                    cv2.imwrite(
                        str(person_root / "face_crop" / f"{count:04d}.jpg"), img
                    )
                    resized = cv2.resize(img, (aligned_size, aligned_size))
                    cv2.imwrite(
                        str(person_root / f"face_aligned_{aligned_size}" / f"{count:04d}.jpg"),
                        resized,
                    )
                    cv2.imwrite(
                        str(person_root / "face_aligned_112" / f"{count:04d}.jpg"),
                        cv2.resize(img, (112, 112)),
                    )

                count += 1
            except Exception as exc:  # noqa: BLE001 - se informa y se sigue con otra foto
                import traceback

                print(f"error {src}: {exc}\n{traceback.format_exc()}")
        with open(person_root / "alignment_meta.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        print(f" -> {person}: {count} caras alineadas guardadas (512 + 112 + crop)")
    return out_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--people-dir",
        type=pathlib.Path,
        default=DEFAULT_PEOPLE_DIR,
        help="Directorio con una subcarpeta de fotos por persona.",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directorio de salida del dataset.",
    )
    parser.add_argument("--size", type=int, default=512, help="Tamaño de la cara alineada.")
    parser.add_argument("--min-face-size", type=int, default=80)
    parser.add_argument("--no-debug", action="store_true", help="No guardar imágenes de depuración.")
    args = parser.parse_args(argv)
    detect_and_crop(
        aligned_size=args.size,
        use_debug=not args.no_debug,
        min_face_size=args.min_face_size,
        people_root=args.people_dir,
        output_root=args.output_dir,
    )


if __name__ == "__main__":
    sys.exit(main())
