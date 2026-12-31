"""Handler Full Pipeline para Serverless (alternativa a Pods).

Todo el procesamiento pesado en RunPod Serverless:
- people dataset + video input definidos en ``configs/config.yaml``
- organizer con landmarks (buffalo_l) + augmentación + rembg + video swap
- resultados en el ``output_root`` configurado

Input ejemplo:
{
  "input": {
    "mode": "full_pipeline",
    "person": "persona ejemplo",
    "target_per_person": 200,
    "do_video": true,
    "do_train": false
  }
}
Output: rutas en el volumen configurado + costo estimado.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil

import cv2

import runpod

if __package__:
    from .handler_common import load_config, reject_remote_downloads, validate_person
else:
    from handler_common import load_config, reject_remote_downloads, validate_person

load_cfg = load_config


def ensure_output_root(cfg) -> pathlib.Path:
    out = pathlib.Path(cfg["base_paths"]["output_root"])
    out.mkdir(parents=True, exist_ok=True)
    return out


def handler(event):
    inp = event.get("input", {})
    mode = inp.get("mode", "full_pipeline")
    reject_remote_downloads(inp)
    if mode in ("full_pipeline", "swap", "batch") and inp.get("do_video", True) and inp.get("batch", True):
        raise ValueError("Batch suspendido: falta presupuesto agregado")
    cfg = load_cfg()
    target = inp.get("target_per_person", 200)
    person = validate_person(inp.get("person", "persona ejemplo"))
    max_budget = cfg["runpod"]["max_budget_dollars"]

    base_paths = cfg["base_paths"]
    out_root = ensure_output_root(cfg)
    (out_root / "tb_logs").mkdir(exist_ok=True)
    dataset_root = pathlib.Path(base_paths["dataset_root"])

    def estimate(frames, spf=0.12, price=0.44):
        return frames * spf / 3600 * price

    if mode in ("full_pipeline", "prepare_dataset"):
        print("=== Paso 1: Organización con landmarks ===")
        from dataset_tools.organizer import detect_and_crop

        detect_and_crop(aligned_size=512, people_root=base_paths["people_dir"], output_root=dataset_root)

        print(f"=== Paso 2: Augmentación a {target} ===")
        from dataset_tools.aligned_augmenter import (
            augment_person_aligned,
            generate_review_json,
            remove_bg_aligned,
        )

        for person_dir in sorted(dataset_root.iterdir()):
            if person_dir.is_dir():
                augment_person_aligned(person_dir, target=target)
        remove_bg_aligned(dataset_root, target=target)
        generate_review_json(dataset_root)

    if mode in ("full_pipeline", "train") and inp.get("do_train", True):
        print("=== Paso 3: Entrenamiento con video por step/epoch ===")
        from model.train_with_video import train_with_video

        train_with_video(dataset_root=dataset_root, output_root=out_root)

    if mode in ("full_pipeline", "swap", "batch") and inp.get("do_video", True):
        print("=== Paso 4: Video swap con landmarks (single) ===")
        cap = cv2.VideoCapture(base_paths["video_input"])
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        est = estimate(frames)
        print(f"Frames {frames} costo estimado ${est:.4f} / max ${max_budget}")
        if frames <= 0 or est > max_budget:
            raise ValueError("Duración inválida o presupuesto excedido")
        from video_pipeline.processor_aligned import process_video_aligned

        out_video = process_video_aligned(
            source_person=person,
            output_name=f"swapped_{person.replace(' ', '_')}_runpod.mp4",
            video_path=base_paths["video_input"],
            output_root=out_root,
            dataset_root=dataset_root,
            weights_dir=base_paths["weights_dir"],
        )
        if out_video and pathlib.Path(out_video).exists():
            dest = out_root / pathlib.Path(out_video).name
            if pathlib.Path(out_video) != dest:
                shutil.copy(out_video, dest)
            out_video = str(dest)

    print("=== Empaquetando logs y resultados ===")
    result_manifest = {
        "output_root": str(out_root),
        "dataset": str(out_root / "dataset" if (out_root / "dataset").exists() else "outputs/dataset"),
        "videos": [str(p) for p in out_root.glob("*.mp4")],
        "models": [str(p) for p in (out_root / "weights").glob("*")] if (out_root / "weights").exists() else [],
        "logs": [str(p) for p in out_root.glob("*.log")] + [str(p) for p in out_root.glob("*.json")],
        "tb_logs": str(out_root / "tb_logs"),
        "estimated_cost": est if "est" in locals() else 0,
    }
    with open(out_root / "runpod_result_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(result_manifest, handle, indent=2)

    print(f"Manifest: {json.dumps(result_manifest, indent=2)}")
    return result_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=pathlib.Path, default=None)
    args = parser.parse_args()
    global load_cfg
    load_cfg = lambda: load_config(args.config)
    runpod.serverless.start({"handler": handler})


if __name__ == "__main__":
    main()
