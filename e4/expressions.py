"""Informe agregado; las regiones y los pesos individuales permanecen en el pod."""

import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from runtime_paths import CROP_ROOT, PRETRAINED, ROOT, add_path_arguments

OUT = ROOT / "version4"
LANDMARKER = PRETRAINED / "face_landmarker.task"


def detector(model_path=None):
    landmarker = Path(model_path) if model_path is not None else LANDMARKER
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(landmarker))
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def points(model, image: np.ndarray) -> np.ndarray | None:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        return None
    return np.array([(p.x, p.y) for p in result.face_landmarks[0]]) * image.shape[1::-1]


def ratios(p: np.ndarray) -> tuple[float, float, float, float, float]:
    def d(i: int, j: int) -> float:
        return float(np.linalg.norm(p[i] - p[j]))

    left, right = max(1e-6, d(33, 133)), max(1e-6, d(362, 263))
    return (
        (d(160, 144) + d(158, 153)) / (2 * left),
        (d(385, 380) + d(387, 373)) / (2 * right),
        d(13, 14) / max(1e-6, d(61, 291)),
        d(13, 14) / max(1e-6, d(33, 263)),
        (d(105, 159) + d(334, 386)) / (left + right),
    )


def regions(p: np.ndarray) -> np.ndarray:
    mask = np.zeros((256, 256), np.uint8)
    for ids, padding in (
        ([33, 133, 159, 145], 6), ([362, 263, 386, 374], 6),
        ([70, 105, 107], 5), ([300, 334, 336], 5), ([61, 291, 13, 14], 7),
    ):
        x, y = np.floor(p[ids].min(0)).astype(int) - padding
        u, v = np.ceil(p[ids].max(0)).astype(int) + padding
        cv2.rectangle(mask, (int(x), int(y)), (int(u), int(v)), 1, -1)
    return mask


def audit() -> None:
    from train_hybrid import metadata, partition

    windows = json.loads((ROOT / "controlled/windows.json").read_text())
    summary = {}
    weights = np.ones(361, np.float32)
    masks = np.zeros((242, 256, 256), np.uint8)
    cv2.setNumThreads(2)
    with detector() as model:
        for role, expected in (("source", 361), ("target", 242)):
            folder = CROP_ROOT / role
            rows = metadata(folder)
            indices = partition(len(rows))[0]
            if list(indices) != [i for i, r in enumerate(rows)
                                 if windows[role]["train"][0] <= r["time"] <= windows[role]["train"][1]] or len(indices) != expected:
                raise ValueError("Partición incompatible")
            values = []
            for i in indices:
                image = cv2.imread(str(folder / rows[i]["file"]))
                if image is None or image.shape[:2] != (256, 256):
                    raise ValueError("Recorte incompatible")
                p = points(model, image)
                if p is None:
                    continue
                a, b, mar, _, _ = ratios(p)
                values.append((i, (a + b) / 2, mar))
                if role == "target":
                    masks[i] = regions(p)
            if len(values) < 0.85 * expected:
                raise ValueError("Cobertura insuficiente")
            closed = [i for i, ear, _ in values if ear < 0.16]
            half = [i for i, ear, _ in values if 0.16 <= ear < 0.23]
            sealed = [i for i, _, mar in values if mar <= 0.04]
            if role == "source" and 0 < len(closed) < len(values) * 0.10:
                weights[closed] = min(5.0, (expected - len(closed)) / (9 * len(closed)))
            summary[role] = {"total": expected, "valid": len(values), "closed": len(closed),
                             "half": len(half), "sealed": len(sealed), "open": len(values)-len(sealed),
                             "percent": [round(100 * len(k) / len(values), 2) for k in (closed, half, sealed)]}
    summary["thresholds"] = {"EAR_closed_lt": 0.16, "EAR_half_lt": 0.23, "MAR_sealed_le": 0.04}
    summary["max_weight"] = float(weights.max())
    with (OUT / "regions.npz").open("xb") as f:
        np.savez_compressed(f, weights=weights, regions=masks)
    with (OUT / "audit.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(summary)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.parse_args()
    audit()
