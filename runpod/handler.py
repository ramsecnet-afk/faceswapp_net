"""RunPod Serverless Handler para Faceswapp Net.

Entrada: {"input": {"person": "persona ejemplo", "mode": "swap"}}
Soporta preparación de dataset, video swap y entrenamiento con control de costo.

La configuración se toma de ``configs/config.yaml``; las rutas pueden ajustarse
en ese archivo o mediante ``--config`` al invocar este módulo como script.
"""

from __future__ import annotations

import argparse
import pathlib

import cv2

import runpod

if __package__:
    from .handler_common import load_config, reject_remote_downloads, validate_person
else:
    from handler_common import load_config, reject_remote_downloads, validate_person

load_cfg = load_config


def estimator(cfg, frames):
    sec_per_frame = cfg["runpod"]["estimator"]["seconds_per_frame"]
    # precio por hora asumido para estimación: 0.44 USD (4090)
    price = 0.44
    hrs = (frames * sec_per_frame) / 3600
    return hrs * price, sec_per_frame


def handler(event):
    inp = event.get("input", {})
    mode = inp.get("mode", "swap")  # swap | prepare_dataset | bg_remove | train
    reject_remote_downloads(inp)
    cfg = load_cfg()
    person = validate_person(inp.get("person", "persona ejemplo"))
    max_budget = cfg["runpod"]["max_budget_dollars"]

    base_paths = cfg["base_paths"]
    output_root = pathlib.Path(base_paths["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_root = pathlib.Path(base_paths["dataset_root"])
    weights_dir = pathlib.Path(base_paths["weights_dir"])

    if mode == "prepare_dataset":
        from dataset_tools.augmenter import augment_person, remove_bg_all

        print("Preparando dataset...")
        for person_dir in sorted(dataset_root.iterdir()):
            if person_dir.is_dir():
                augment_person(person_dir)
        remove_bg_all(dataset_root)
        return {"status": "done", "mode": mode, "person": person}

    if mode == "swap":
        video_local = base_paths["video_input"]

        cap = cv2.VideoCapture(video_local)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        est_cost, spf = estimator(cfg, frames)
        print(f"Estimado costo: ${est_cost:.4f} (max ${max_budget}) para {frames} frames @ {spf}s/f")
        if frames <= 0 or est_cost > max_budget:
            raise ValueError("Duración inválida o presupuesto excedido")

        from video_pipeline.processor import process_video

        out = process_video(
            source_person=person,
            output_name=f"swapped_{person.replace(' ', '_')}.mp4",
            video_path=video_local,
            output_root=output_root,
            dataset_root=dataset_root,
            weights_dir=weights_dir,
        )
        return {"status": "done", "output": out, "estimated_cost": est_cost, "frames": frames}

    if mode == "train":
        from model.train import train

        train(dataset_root=dataset_root, weights_dir=weights_dir)
        return {"status": "done", "mode": "train"}

    return {"status": "error", "msg": f"mode desconocido {mode}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=pathlib.Path, default=None)
    args = parser.parse_args()
    global load_cfg
    load_cfg = lambda: load_config(args.config)
    runpod.serverless.start({"handler": handler})


if __name__ == "__main__":
    main()
