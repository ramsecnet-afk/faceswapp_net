"""Prueba experimental C2 sobre 13 instantes.

No modifica model3 ni los resultados controlados. Evalúa por separado:
- C2a: estadísticas de crominancia sobre cara/cuello (Sapiens2 clase 3).
- C2b: se reduce la mezcla en dientes y lengua (clases 26-28).
- C2ab: ambas modificaciones.
Usa --root/--target-video/--pretrained-dir o las rutas por defecto del repositorio. A se reconstruye como referencia.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for subdir in ("e4", "model3"):
    path = str(PROJECT_ROOT / subdir)
    if path not in sys.path:
        sys.path.insert(0, path)

from apply_hybrid_swap import compose, compose_lab, gain, to_bgr, to_tensor
from hybrid_faceswap import Generator
from runtime_paths import PRETRAINED, ROOT, TARGET_VIDEO, add_path_arguments
from transformers import Sapiens2ForSemanticSegmentation

TARGET = TARGET_VIDEO
CACHE = ROOT / "controlled/adaptive.npz"
CHECKPOINT = ROOT / "controlled/E3/checkpoints/best.pt"
SEG = PRETRAINED / "seg"
LANDMARKER = PRETRAINED / "face_landmarker.task"
ROWS = (1, 6, 19, 33, 46, 64, 86, 112, 128, 139, 143, 148, 153)
DETAIL_ROWS = (6, 19, 64, 139, 148)
ORAL_CLASSES = (26, 27, 28)
LIPS_CLASSES = (24, 25)
SKIN_CLASS = 3


def semantic_mask_mode(labels: np.ndarray, points: np.ndarray | None, include_oral: bool) -> np.ndarray:
    classes = [SKIN_CLASS, *LIPS_CLASSES] + (list(ORAL_CLASSES) if include_oral else [])
    skin = np.isin(labels, classes).astype(np.float32)
    contour = np.zeros_like(skin)
    if points is not None:
        cv2.fillConvexPoly(contour, cv2.convexHull(points.astype(np.int32)), 1)
    else:
        cv2.ellipse(contour, (128, 138), (92, 110), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(contour * skin, (0, 0), 5)
    ramp = np.clip(np.minimum(np.arange(256), np.arange(255, -1, -1)) / 20, 0, 1)
    return (mask * ramp[:, None] * ramp[None, :]).astype(np.float32)


def compose_lab_mode(
    frame: np.ndarray,
    matrix: np.ndarray,
    crop: np.ndarray,
    fake: np.ndarray,
    blend_mask: np.ndarray,
    valid: np.ndarray,
    correction_mask: np.ndarray,
) -> np.ndarray:
    if int(valid.sum()) < 50:
        raise ValueError("Región de estadísticas Lab insuficiente")
    a = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(fake, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in (1, 2):
        ref, raw = a[..., c][valid], b[..., c][valid]
        scale = np.clip((ref.std() + 1e-4) / (raw.std() + 1e-4), 0.7, 1.3)
        b[..., c] = (b[..., c] - raw.mean()) * scale + ref.mean()
    mass = cv2.GaussianBlur(correction_mask, (0, 0), 21)
    diff = cv2.GaussianBlur((a[..., 0] - b[..., 0]) * correction_mask, (0, 0), 21) / np.maximum(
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
    alpha = cv2.warpAffine(blend_mask, inv, size)[..., None]
    roi = frame[y:v, x:u]
    roi[:] = np.rint(roi * (1 - alpha) + rgb * alpha).clip(0, 255).astype(np.uint8)
    return frame


def mouth_ratio(landmarker, image: np.ndarray) -> float | None:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        return None
    points = np.array([(p.x, p.y) for p in result.face_landmarks[0]])
    return float(
        np.linalg.norm(points[13] - points[14])
        / max(np.linalg.norm(points[33] - points[263]), 1e-6)
    )


def stats_for_variant(values: list[float | None], baseline: list[float | None]) -> dict:
    pairs = [(a, b) for a, b in zip(values, baseline) if a is not None and b is not None]
    if len(pairs) < 3:
        return {"samples": len(pairs), "correlation": None, "mae": None}
    xs = np.array([p[0] for p in pairs])
    ys = np.array([p[1] for p in pairs])
    corr = (
        float(np.corrcoef(xs, ys)[0, 1])
        if xs.std() > 0 and ys.std() > 0
        else None
    )
    return {
        "samples": len(pairs),
        "correlation": corr,
        "mae": float(np.abs(xs - ys).mean()),
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.add_argument("--out", type=Path, default=ROOT / "model4/paired")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    torch.cuda.empty_cache()

    capture = cv2.VideoCapture(str(TARGET))
    if not capture.isOpened():
        raise RuntimeError("No se abrió el video destino")
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = [round((s + 0.5) * fps) for s in ROWS]
    if any(not 0 <= i < total for i in indices):
        raise ValueError("Índice fuera del video")
    wanted = set(indices)
    frames: dict[int, np.ndarray] = {}
    for i in range(max(indices) + 1):
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Fotograma ilegible: {i}")
        if i in wanted:
            frames[i] = frame.copy()
    capture.release()

    with np.load(CACHE) as cache:
        matrices = cache["matrices"]
        saved_masks = cache["masks"]
    with np.load(ROOT / "masks.npz") as classic:
        classic_matrices = classic["matrices"]
        classic_masks = classic["masks"]

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    generator = Generator(image_size=256, embedding_dim=512).cuda().eval()
    generator.load_state_dict(checkpoint["generator"])
    identity = checkpoint["identity"]["source"].cuda()

    seg_model: torch.nn.Module = Sapiens2ForSemanticSegmentation.from_pretrained(
        str(SEG), local_files_only=True
    )
    torch.nn.Module.to(
        seg_model.eval().requires_grad_(False), device="cuda", dtype=torch.bfloat16
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER))
    )

    variants = ("A", "C", "C2a", "C2b", "C2ab")
    sheet_rows: list[np.ndarray] = []
    detail_rows: list[np.ndarray] = []
    mouth_values: dict[str, list[float | None]] = {k: [] for k in ("original", *variants)}
    oral_diff: dict[str, list[float]] = {k: [] for k in variants}
    oral_ratio: dict[str, list[float]] = {k: [] for k in variants}
    per_frame: list[dict] = []
    label_totals: dict[str, int] = {}

    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for s, frame_index in zip(ROWS, indices):
            frame = frames[frame_index]
            matrix = matrices[frame_index]
            mask_base_float = saved_masks[frame_index].astype(np.float32) / 255.0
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
            data = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float()[None] / 255
            data = torch.nn.functional.interpolate(
                data, scale_factor=2, mode="bilinear"
            )
            logits = seg_model(((data - mean) / std).bfloat16()).logits
            labels = (
                logits[0, :, 256:768:2, 128:640:2]
                .argmax(0)
                .byte()
                .cpu()
                .numpy()
            )
            total_px = int(labels.size)
            for name, ids in (
                ("skin", (SKIN_CLASS,)),
                ("lips", LIPS_CLASSES),
                ("oral", ORAL_CLASSES),
            ):
                label_totals[name] = label_totals.get(name, 0) + int(
                    np.isin(labels, ids).sum()
                )
            label_totals["pixels"] = label_totals.get("pixels", 0) + total_px

            base_sem = semantic_mask_mode(labels, mesh, include_oral=True)
            modified_sem = semantic_mask_mode(labels, mesh, include_oral=False)
            base_opacity = gain(float(base_sem.mean()))
            modified_opacity = gain(float(modified_sem.mean()))
            if base_opacity != 1.0 or modified_opacity != 1.0:
                raise ValueError("Opacidad adaptativa distinta de 1 en la prueba")
            base_u8 = np.rint(base_sem * 255 * base_opacity).astype(np.uint8)
            modified_u8 = np.rint(modified_sem * 255 * modified_opacity).astype(np.uint8)
            saved_u8 = saved_masks[frame_index]
            mask_diff = np.abs(base_u8.astype(np.int16) - saved_u8.astype(np.int16))
            mask_diff_max = int(mask_diff.max())
            mask_diff_mean = float(mask_diff.mean())

            crop = cv2.warpAffine(frame, matrix, (256, 256))
            fake = to_bgr(generator(to_tensor(crop), identity))
            patch = (matrix, mask_base_float, crop, fake)
            base_valid = mask_base_float > 0.2
            skin_valid = (labels == SKIN_CLASS) & base_valid
            if int(skin_valid.sum()) < 50:
                raise ValueError(f"Piel insuficiente en {s}: {int(skin_valid.sum())}")
            # Restar únicamente el aporte oral suavizado, preservando la caché de C.
            reduction = base_u8.astype(np.int16) - modified_u8.astype(np.int16)
            if reduction.min() < 0:
                raise ValueError("La exclusión oral aumentó la máscara")
            paired = np.maximum(saved_u8.astype(np.int16) - reduction, 0)
            modified_mask_float = paired.astype(np.float32) / 255.0

            outputs: dict[str, np.ndarray] = {}
            classic_matrix = classic_matrices[frame_index]
            classic_mask = classic_masks[frame_index].astype(np.float32) / 255.0
            classic_crop = cv2.warpAffine(frame, classic_matrix, (256, 256))
            classic_fake = to_bgr(generator(to_tensor(classic_crop), identity))
            outputs["A"] = compose(
                frame.copy(), (classic_matrix, classic_mask, classic_crop, classic_fake)
            )
            outputs["C"] = compose_lab(frame.copy(), patch)
            direct_base = compose_lab_mode(
                frame.copy(), matrix, crop, fake, mask_base_float, base_valid, mask_base_float
            )
            if not np.array_equal(direct_base, outputs["C"]):
                raise AssertionError("La composición base no reproduce compose_lab")
            outputs["C2a"] = compose_lab_mode(
                frame.copy(), matrix, crop, fake, mask_base_float, skin_valid, mask_base_float
            )
            outputs["C2b"] = compose_lab_mode(
                frame.copy(), matrix, crop, fake, modified_mask_float, base_valid, mask_base_float
            )
            outputs["C2ab"] = compose_lab_mode(
                frame.copy(), matrix, crop, fake, modified_mask_float, skin_valid, mask_base_float
            )
            if not reduction.any() and (
                not np.array_equal(outputs["C"], outputs["C2b"])
                or not np.array_equal(outputs["C2a"], outputs["C2ab"])
            ):
                raise AssertionError("Cambió la composición sin reducción oral")

            large = matrix.copy()
            large[:, 2] += 48

            def panel(image: np.ndarray, size: int, transform: np.ndarray = large) -> np.ndarray:
                warped = cv2.warpAffine(image, transform, (352, 352))
                return cv2.resize(warped, (size, size), interpolation=cv2.INTER_AREA)

            sheet_rows.append(
                np.hstack(
                    [panel(frame, 220)]
                    + [panel(outputs[v], 220) for v in variants]
                )
            )
            if s in DETAIL_ROWS:
                detail_rows.append(
                    np.hstack(
                        [panel(frame, 352)]
                        + [panel(outputs[v], 352) for v in variants]
                    )
                )

            # Métricas diagnósticas: boca y cambio de luminancia dentro del interior bucal.
            full_crop = cv2.warpAffine(frame, large, (352, 352))
            mouth_values["original"].append(mouth_ratio(landmarker, full_crop))
            original_gray = cv2.cvtColor(
                cv2.warpAffine(frame, matrix, (256, 256)), cv2.COLOR_BGR2GRAY
            ).astype(np.float32)
            oral = np.isin(labels, ORAL_CLASSES)
            for v in variants:
                mouth_values[v].append(
                    mouth_ratio(landmarker, cv2.warpAffine(outputs[v], large, (352, 352)))
                )
                out_gray = cv2.cvtColor(
                    cv2.warpAffine(outputs[v], matrix, (256, 256)), cv2.COLOR_BGR2GRAY
                ).astype(np.float32)
                if int(oral.sum()):
                    oral_diff[v].append(
                        float(np.abs(out_gray[oral] - original_gray[oral]).mean())
                    )
                    denom = float(original_gray[oral].std())
                    if denom > 1e-6:
                        oral_ratio[v].append(float(out_gray[oral].std() / denom))
            per_frame.append(
                {
                    "s": s,
                    "frame": int(frame_index),
                    "mesh": bool(mesh is not None),
                    "skin_px": int((labels == SKIN_CLASS).sum()),
                    "skin_in_mask_px": int(skin_valid.sum()),
                    "lips_px": int(np.isin(labels, LIPS_CLASSES).sum()),
                    "oral_px": int(oral.sum()),
                    "reduced_px": int((paired < saved_u8).sum()),
                    "base_mask_max_diff": mask_diff_max,
                    "base_mask_mean_diff": mask_diff_mean,
                    "modified_mask_mean": float(modified_mask_float.mean()),
                    "base_mask_mean": float(mask_base_float.mean()),
                }
            )
            print(
                "fila",
                s,
                "cuadro",
                frame_index,
                "malla",
                mesh is not None,
                "piel",
                int(skin_valid.sum()),
                "oral",
                int(oral.sum()),
                "diff_mascara",
                mask_diff_max,
                flush=True,
            )

    for name, panels in (("c2_revision", sheet_rows), ("c2_detalle", detail_rows)):
        if not cv2.imwrite(str(args.out / f"{name}.png"), np.vstack(panels)):
            raise OSError(f"No se pudo escribir {name}")
    baseline_mouth = mouth_values["original"]
    metrics = {
        "filas": list(ROWS),
        "cuadros": indices,
        "variantes": list(variants),
        "contraste_n": len(oral_ratio["C"]),
        "boca_13": {
            k: stats_for_variant(v, baseline_mouth)
            for k, v in mouth_values.items()
            if k != "original"
        },
        "interior_bucal_dif_luma_media": {
            k: float(np.mean(v)) if v else None for k, v in oral_diff.items()
        },
        "interior_bucal_contraste_relativo": {
            k: float(np.mean(v)) if v else None for k, v in oral_ratio.items()
        },
        "etiquetas": label_totals,
        "por_fila": per_frame,
        "boca_valores": mouth_values,
    }
    (args.out / "diagnostico.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(json.dumps({k: metrics[k] for k in ("boca_13", "interior_bucal_dif_luma_media", "interior_bucal_contraste_relativo", "etiquetas")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
