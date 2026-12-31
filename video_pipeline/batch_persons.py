"""Genera videos swappados para cada persona disponible.

- Usa processor_aligned con landmarks
- Un video por persona: swapped_<persona>.mp4
- Además video comparativo grid (personas en mosaico)
- Todo pensado para RunPod GPU, pero funciona local con CPU lento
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

if __package__:
    from .config import load_runtime_config
else:
    from config import load_runtime_config


def load_config(
    config_path=None,
    video_path=None,
    output_root=None,
):
    return load_runtime_config(
        config_path=config_path,
        video_path=video_path,
        output_root=output_root,
    )


def get_person_list(
    *,
    dataset_root: pathlib.Path,
    people_dir: pathlib.Path,
) -> list[str]:
    if dataset_root.is_dir():
        persons = sorted(d.name for d in dataset_root.iterdir() if d.is_dir())
        if persons:
            return persons
    if people_dir.is_dir():
        return sorted(d.name for d in people_dir.iterdir() if d.is_dir())
    return []


def batch_process(
    *,
    config_path=None,
    video_path=None,
    output_root=None,
    dataset_root=None,
    people_dir=None,
    weights_dir=None,
    device=None,
) -> dict:
    cfg = load_config(config_path=config_path, video_path=video_path, output_root=output_root)
    base_paths = cfg["base_paths"]
    output_root = pathlib.Path(base_paths["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_dir = pathlib.Path(dataset_root or base_paths["dataset_root"])
    people_path = pathlib.Path(people_dir or base_paths["people_dir"])

    persons = get_person_list(dataset_root=dataset_dir, people_dir=people_path)
    print(f"Personas encontradas: {persons}")
    results: dict[str, str] = {}

    for person in persons:
        print(f"\n=== Procesando video para {person} ===")
        safe_name = person.replace(" ", "_")
        try:
            if __package__:
                from .processor_aligned import process_video_aligned
            else:
                from processor_aligned import process_video_aligned

            out = process_video_aligned(
                source_person=person,
                output_name=f"swapped_{safe_name}.mp4",
                config_path=config_path,
                video_path=video_path,
                output_root=output_root,
                dataset_root=dataset_dir,
                weights_dir=weights_dir,
                device=device,
            )
            if out:
                results[person] = out
        except Exception as exc:  # noqa: BLE001 - se intenta el procesador de respaldo
            print(f"Fallo {person}: {exc}")
            import traceback

            traceback.print_exc()
            try:
                if __package__:
                    from .processor import process_video
                else:
                    from processor import process_video

                out = process_video(
                    source_person=person,
                    output_name=f"swapped_{safe_name}_fallback.mp4",
                    config_path=config_path,
                    video_path=video_path,
                    output_root=output_root,
                    dataset_root=dataset_dir,
                    weights_dir=weights_dir,
                    device=device,
                )
                if out:
                    results[person] = out
            except Exception as exc2:  # noqa: BLE001 - se informa el fallo del respaldo
                print(f"Fallback también falló {person}: {exc2}")

    video_files = [v for v in results.values() if v and pathlib.Path(v).exists()]
    if len(video_files) >= 2:
        print(f"\n=== Generando video mosaico comparativo de {len(video_files)} personas ===")
        caps = [cv2.VideoCapture(vf) for vf in video_files]
        fps = caps[0].get(cv2.CAP_PROP_FPS) or 30
        width = int(caps[0].get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(caps[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
        if len(video_files) == 4:
            out_w, out_h, cols = width * 2, height * 2, 2
        elif len(video_files) == 3:
            out_w, out_h, cols = width * 3, height, 3
        else:
            out_w, out_h, cols = width * len(video_files), height, len(video_files)

        mosaic_path = output_root / "swapped_mosaic.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(mosaic_path), fourcc, fps, (out_w, out_h))
        while True:
            frames = []
            for cap in caps:
                ret, frame = cap.read()
                if not ret:
                    frame = np.zeros((height, width, 3), dtype=np.uint8)
                frames.append(frame)
            if len(frames) == 4:
                top = np.hstack([frames[0], frames[1]])
                bottom = np.hstack([frames[2], frames[3]])
                mosaic = np.vstack([top, bottom])
            elif len(frames) in (2, 3):
                mosaic = np.hstack(frames)
            else:
                mosaic = frames[0] if frames else None

            if mosaic is None:
                break
            labeled = list(results.keys())
            for idx, person in enumerate(labeled[: len(frames)]):
                x = (idx % cols) * width + 10
                y = (idx // cols) * height + 30
                cv2.putText(
                    mosaic, person, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
                )
            writer.write(mosaic)
            if all(
                cap.get(cv2.CAP_PROP_POS_FRAMES) >= cap.get(cv2.CAP_PROP_FRAME_COUNT)
                for cap in caps
            ):
                break
        for cap in caps:
            cap.release()
        writer.release()
        print(f"Mosaico generado: {mosaic_path}")
        results["mosaic"] = str(mosaic_path)

    manifest_path = output_root / "batch_videos_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nManifest batch videos: {manifest_path}")
    print(json.dumps(results, indent=2))
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=pathlib.Path, default=None)
    parser.add_argument("--video", type=pathlib.Path, default=None)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    parser.add_argument("--dataset-dir", type=pathlib.Path, default=None)
    parser.add_argument("--people-dir", type=pathlib.Path, default=None)
    parser.add_argument("--weights-dir", type=pathlib.Path, default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = None if args.device == "auto" else args.device
    batch_process(
        config_path=args.config,
        video_path=args.video,
        output_root=args.output_dir,
        dataset_root=args.dataset_dir,
        people_dir=args.people_dir,
        weights_dir=args.weights_dir,
        device=device,
    )


if __name__ == "__main__":
    main()
