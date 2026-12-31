"""Prepara máscaras, regiones y auditoría de todos los recortes. No exporta imágenes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from c2_experiment import semantic_mask_mode
from expressions import ratios, regions
from runtime_paths import CROP_ROOT, PRETRAINED, ROOT, add_path_arguments
from train_hybrid import metadata
from transformers import Sapiens2ForSemanticSegmentation

OUT = ROOT / "version5"
SEG = PRETRAINED / "seg"
LANDMARKER = PRETRAINED / "face_landmarker.task"
ORAL_LIMIT = 0.04
EAR_CLOSED = 0.16
EAR_HALF = 0.23
BATCH = 8


def gain(area: float) -> float:
    return float(np.clip((area - 0.06) / 0.08, 0, 1))


def load_crops(folder: Path) -> tuple[list[dict], list[np.ndarray]]:
    rows = metadata(folder)
    images = []
    for row in rows:
        image = cv2.imread(str(folder / row["file"]))
        if image is None or image.shape[:2] != (256, 256):
            raise ValueError(f"Recorte incompatible: {row['file']}")
        images.append(image)
    return rows, images


def canvases(images: list[np.ndarray]) -> torch.Tensor:
    """Coloca cada recorte en el lienzo 384×512 usado por la preparación adaptativa."""
    data = np.zeros((len(images), 512, 384, 3), np.uint8)
    for i, image in enumerate(images):
        data[i, 128:384, 64:320] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(data)


@torch.inference_mode()
def labels_for(model: torch.nn.Module, block: torch.Tensor) -> np.ndarray:
    data = block.cuda().permute(0, 3, 1, 2).float() / 255
    data = torch.nn.functional.interpolate(data, scale_factor=2, mode="bilinear")
    mean = data.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = data.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    logits = model(((data - mean) / std).bfloat16()).logits
    return logits[:, :, 256:768:2, 128:640:2].argmax(1).byte().cpu().numpy()


def landmarks(landmarker, rgb: np.ndarray) -> np.ndarray | None:
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        return None
    return np.array(
        [(p.x * 384 - 64, p.y * 512 - 128) for p in result.face_landmarks[0]],
        dtype=np.float32,
    )


def summarize(measurements: list[tuple[float, float]], masks: np.ndarray, found: int) -> dict:
    ears = [ear for ear, _ in measurements]
    mars = [mar for _, mar in measurements]
    areas = masks.reshape(len(masks), -1).mean(1)
    return {
        "total": len(masks),
        "landmarks": found,
        "nonempty_masks": int((masks.max((1, 2)) > 0).sum()),
        "area_mean": float(areas.mean()),
        "area_min": float(areas.min()),
        "area_max": float(areas.max()),
        "closed": sum(ear < EAR_CLOSED for ear in ears),
        "half": sum(EAR_CLOSED <= ear < EAR_HALF for ear in ears),
        "sealed": sum(mar <= ORAL_LIMIT for mar in mars),
        "valid": len(measurements),
    }


def main() -> None:
    if (OUT / "all_data.npz").exists() or (OUT / "audit_all.json").exists():
        raise FileExistsError(OUT / "all_data.npz")
    cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = False
    segmenter = Sapiens2ForSemanticSegmentation.from_pretrained(
        str(SEG), local_files_only=True
    )
    model = torch.nn.Module.to(
        segmenter.eval().requires_grad_(False), device="cuda", dtype=torch.bfloat16
    )
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER))
    )
    result: dict[str, np.ndarray] = {}
    audit: dict[str, dict] = {}
    root = CROP_ROOT
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for role in ("source", "target"):
            rows, images = load_crops(root / role)
            masks = np.zeros((len(images), 256, 256), np.uint8)
            boxes = np.zeros((len(images), 256, 256), np.uint8)
            measures: list[tuple[float, float]] = []
            missing_mesh = []
            missing_mask = []
            for start in range(0, len(images), BATCH):
                block = images[start : start + BATCH]
                labels = labels_for(model, canvases(block))
                for j, image in enumerate(block):
                    index = start + j
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    canvas = np.zeros((512, 384, 3), np.uint8)
                    canvas[128:384, 64:320] = rgb
                    p = landmarks(landmarker, canvas)
                    if p is None:
                        missing_mesh.append(index)
                    else:
                        a, b, mar, _, _ = ratios(p)
                        measures.append(((a + b) / 2, mar))
                        boxes[index] = regions(p)
                    base = semantic_mask_mode(labels[j], p, True)
                    opacity = gain(float(base.mean()))
                    mask = np.rint(base * 255 * opacity).clip(0, 255).astype(np.uint8)
                    masks[index] = mask
                    if not mask.any():
                        missing_mask.append(index)
                if start % 80 == 0:
                    print(role, start, len(images), flush=True)
            if len(rows) != len(images):
                raise ValueError("Índice y recortes no coinciden")
            result[f"masks_{role}"] = masks
            result[f"regions_{role}"] = boxes
            audit[role] = summarize(measures, masks, len(images) - len(missing_mesh))
            audit[role]["missing_landmarks"] = missing_mesh
            audit[role]["empty_masks"] = missing_mask
            audit[role]["percent"] = [
                round(100 * audit[role][key] / max(1, len(measures)), 2)
                for key in ("closed", "half", "sealed")
            ]
    audit["thresholds"] = {"EAR_closed_lt": EAR_CLOSED, "EAR_half_lt": EAR_HALF,
                           "MAR_sealed_le": ORAL_LIMIT}
    with (OUT / "all_data.npz").open("xb") as stream:
        np.savez_compressed(
            stream,
            masks_source=result["masks_source"],
            masks_target=result["masks_target"],
            regions_source=result["regions_source"],
            regions_target=result["regions_target"],
        )
    with (OUT / "audit_all.json").open("x") as stream:
        json.dump(audit, stream, indent=2)
    print(json.dumps({k: {x: y for x, y in v.items() if not isinstance(y, list)}
                      for k, v in audit.items() if k != "thresholds"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.parse_args()
    main()
