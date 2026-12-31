"""Control independiente de videos terminados. Nunca exporta recortes fuente."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

import cv2
import mediapipe as mp
import numpy as np
import torch
from insightface.app import FaceAnalysis
from insightface.utils.face_align import estimate_norm

ROOT = Path("/workspace/custom_swap")
RUN = ROOT / "controlled"
TARGET = "/workspace/gabbie_job/yeshua_target.mp4"


def window(seconds: float, bounds: dict) -> str:
    return next((k for k, (a, b) in bounds.items() if a <= seconds <= b), "gap")


def counts(detections: list[int]) -> dict[str, int]:
    return {
        "attempted": len(detections),
        "skipped_frames": sum(n != 1 for n in detections),
    }


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def prototype(features: np.ndarray) -> np.ndarray:
    return normalize(normalize(features).mean(0))


def chroma_error(original: np.ndarray, output: np.ndarray) -> float:
    diff = output.astype(np.float32) - original.astype(np.float32)
    return float(np.percentile(np.ptp(diff, axis=2), 99))


def frozen(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    return bool(cv2.absdiff(a, b).mean() > 1 and cv2.absdiff(c, d).mean() < 0.2)


def timeline(times: list[float], fps: float) -> list[int]:
    if fps <= 0:
        raise ValueError("FPS inválidos")
    frames = [round(t * fps) for t in times]
    if frames != sorted(set(frames)):
        raise ValueError("Índices duplicados o desordenados")
    return frames


def verify_manifest(
    m: dict,
    checkpoint: str,
    video: str,
    output: str,
    cache: str,
    lab: bool,
    adaptive: bool,
    frames: int,
) -> set[int]:
    expected = {
        "checkpoint": checkpoint,
        "video": video,
        "output": output,
        "cache": cache,
        "lab": lab,
        "adaptive": adaptive,
        "frames": frames,
    }
    if any(m.get(k) != v for k, v in expected.items()):
        raise ValueError("Video, pesos, máscaras o modo de render incompatibles")
    skipped = set(m["skipped"])
    if len(skipped) != len(m["skipped"]) or not skipped.issubset(range(frames)):
        raise ValueError("Omisiones inválidas")
    return skipped


def candidate(rows: list[dict], ema: bool | None = None) -> tuple[float, int, str]:
    if [r["step"] for r in rows] != list(range(41, 821, 41)) or sum(
        r["dino_steps"] for r in rows
    ) != 205:
        raise ValueError("Ejecución incompleta")
    scores = []
    if ema is None:
        ema = "ema" in rows[0]["validation"]
    for i, row in enumerate(rows, 1):
        if set(row["validation"]) != ({"raw", "ema"} if ema else {"raw"}) or row[
            "dino_steps"
        ] != 10 + int(i % 4 == 1):
            raise ValueError("Faltan estados o pasos con DINO")
        for kind, values in row["validation"].items():
            if (
                values["samples"] != 52
                or not np.isfinite(values["score"])
                or row["epoch"] != i
            ):
                raise ValueError("Validación incompleta")
            scores.append((values["score"], i, kind))
    return max(scores, key=lambda v: v[0])


def balance(weights: dict, norms: dict) -> dict:
    center = median(norms.values())
    return {
        k: w
        if k in {"adv", "self"}
        else round(w * min(1.5, max(0.75, (center / max(norms[k], 1e-10)) ** 0.5)), 6)
        for k, w in weights.items()
    }


def diagnostics(data: dict) -> dict:
    rows = [row for row in data["diagnostics"] if row["step"] >= 200]
    names = sorted(
        {k for row in rows for k in row if k.startswith(("grad_", "d/", "id/"))}
    )
    return {k: median(r[k] for r in rows if k in r) for k in names}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select(adjust: bool) -> None:
    reports = {}
    for stage in ["E2"] if adjust else ["E0", "E1", "E2", "E3"]:
        data = json.loads((RUN / stage / "metrics.json").read_text())
        score, epoch, kind = candidate(data["history"], stage == "E3")
        if (
            data["stage"] != stage
            or data["seed"] != 20261231
            or data["validation_counts"] != [78, 52]
        ):
            raise ValueError("Corrida incompatible")
        path = RUN / stage / "checkpoints/best.pt"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if (ck["score"], ck["epoch"] + 1, ck["kind"], ck["stage"]) != (
            score,
            epoch,
            kind,
            stage,
        ):
            raise ValueError("Los pesos difieren de la mejor validación")
        stats = diagnostics(data)
        if adjust:
            norms = {k: stats["grad_norm_w/" + k] for k in data["weights"]}
            weights = balance(data["weights"], norms)
            with (RUN / "weights.json").open("x") as f:
                json.dump(weights, f, indent=2, allow_nan=False)
            print("E2", stats, "E3", weights)
            return
        reports[stage] = {
            "epoch": epoch,
            "kind": kind,
            "sha256": digest(path),
            "validation": data["history"][epoch - 1]["validation"][kind],
            "medians_after_200": stats,
        }
    winner = max(reports, key=lambda s: reports[s]["validation"]["score"])
    with (RUN / "selection.json").open("x") as f:
        json.dump({"winner": winner, "runs": reports}, f, indent=2, allow_nan=False)
    print(winner)


def perturb(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise ValueError("JPEG inválido")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("No se pudo decodificar JPEG")
    return decoded, cv2.GaussianBlur(image, (0, 0), 1.0)


def judge_model() -> torch.nn.Module:
    sys.path.insert(0, str(ROOT / "judge_lib"))
    from facenet_pytorch import InceptionResnetV1

    path = ROOT / "judge_lib/vggface2.pt"
    if (
        digest(path)
        != "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b"
    ):
        raise ValueError("Pesos del juez inesperados")
    model = InceptionResnetV1(classify=True, num_classes=8631)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.classify = False
    return model.eval().requires_grad_(False).cuda()


@torch.inference_mode()
def face_features(model: torch.nn.Module, images: list[np.ndarray]) -> np.ndarray:
    batch = (
        torch.from_numpy(np.stack(images)[..., ::-1].copy()).permute(0, 3, 1, 2).cuda()
    )
    return normalize(
        torch.cat([model((x.float() - 127.5) / 128) for x in batch.split(16)])
        .cpu()
        .numpy()
    )


def index(folder: str, bounds: list[float]) -> list[dict]:
    (path,) = (ROOT / "input_faces_gabbie" / folder).glob("*.json")
    return [
        row
        for row in json.loads(path.read_text())
        if bounds[0] <= row["time"] <= bounds[1]
    ]


def references(
    arc, judge: torch.nn.Module, folder: str, bounds: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    images = []
    for row in index(folder, bounds):
        path = ROOT / "input_faces_gabbie" / folder / row["file"]
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (256, 256):
            raise ValueError("Recorte de referencia inválido")
        images.append(image[:224, 16:240])
    small = [cv2.resize(x, (112, 112), interpolation=cv2.INTER_AREA) for x in images]
    large = [cv2.resize(x, (160, 160), interpolation=cv2.INTER_AREA) for x in images]
    return prototype(
        np.vstack([arc.get_feat(small[i : i + 8]) for i in range(0, len(small), 8)])
    ), prototype(face_features(judge, large))


def segment_stats(rows: list[dict], block: str, j: int) -> dict:
    selected = [r for r in rows if r["window"] == block]
    if not selected:
        return {"samples": 0}
    src, tgt = [np.array([r[key][j] for r in selected]) for key in ("src", "tgt")]
    pairs = np.array(
        [
            (r["mouth"][0], r["mouth"][j])
            for r in selected
            if r["mouth"][0] is not None and r["mouth"][j] is not None
        ]
    )
    corr = None
    if len(pairs) >= 3 and pairs.std(0).min() > 0:
        corr = float(np.corrcoef(pairs.T)[0, 1])
    return {
        "samples": len(selected),
        "src_median": float(np.median(src)),
        "tgt_median": float(np.median(tgt)),
        "closer_to_src": int((src > tgt).sum()),
        "mouth_samples": len(pairs),
        "mouth_correlation": corr,
        "mouth_mae": float(np.abs(pairs[:, 0] - pairs[:, 1]).mean())
        if len(pairs)
        else None,
        "chroma_p99_median": float(np.median([r["chroma"][j] for r in selected])),
    }


def mouth(landmarker, image: np.ndarray) -> float | None:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        return None
    points = np.array([(p.x, p.y) for p in result.face_landmarks[0]])
    return float(
        np.linalg.norm(points[13] - points[14])
        / max(np.linalg.norm(points[33] - points[263]), 1e-6)
    )


def evaluate(paths: list[Path], out: Path, landmarker) -> None:
    selection = json.loads((RUN / "selection.json").read_text())
    stage = selection["winner"]
    if (
        digest(RUN / stage / "checkpoints/best.pt")
        != selection["runs"][stage]["sha256"]
    ):
        raise ValueError("Se modificaron los pesos tras la selección")
    bounds = json.loads((RUN / "windows.json").read_text())
    if len(paths) != 3 or len({p.stem for p in paths}) != 3:
        raise ValueError("Se requieren los tres renders A, B y C, en orden")
    streams = [cv2.VideoCapture(path) for path in [TARGET, *map(str, paths)]]
    expected = int(streams[0].get(cv2.CAP_PROP_FRAME_COUNT))
    fps = streams[0].get(cv2.CAP_PROP_FPS)
    if (
        not expected
        or fps <= 0
        or any(
            not s.isOpened() or abs(s.get(cv2.CAP_PROP_FPS) - fps) > 0.001
            for s in streams
        )
    ):
        raise ValueError("No se abrió la comparación o difieren los fps")
    video_hash = digest(Path(TARGET))
    classic = digest(ROOT / "masks.npz")
    adaptive = digest(RUN / "adaptive.npz")
    skipped: list[set[int]] = [set()]
    for j, p in enumerate(paths):
        m = json.loads(p.with_suffix(".render.json").read_text())
        skipped.append(
            verify_manifest(
                m,
                selection["runs"][stage]["sha256"],
                video_hash,
                digest(p),
                adaptive if j == 2 else classic,
                j != 0,
                j == 2,
                expected,
            )
        )
    test_frames = set(
        timeline([r["time"] for r in index("target", bounds["target"]["test"])], fps)
    )
    sampled = {
        round((s + 0.5) * fps): s
        for s in range(round(expected / fps))
        if round((s + 0.5) * fps) < expected
    }
    limits = {k: timeline(t, fps) for k, t in bounds["target"].items()}
    if len(test_frames) != 52:
        raise ValueError("La reserva final debe tener 52 recortes")
    judge = judge_model()
    app = FaceAnalysis(
        name="buffalo_l",
        root="/home/ramnet/.insightface",
        allowed_modules=["detection", "recognition"],
        providers=["CUDAExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    recognition = app.models["recognition"]
    source, src_face = references(
        recognition, judge, "source", bounds["source"]["test"]
    )
    target, tgt_face = references(recognition, judge, "target", bounds["target"]["val"])
    pauses = [0] * len(streams)
    previous = []
    rows = []
    detections = {k: [] for k in ("train", "gap", "val", "test")}
    held = []
    attempts = []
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
        if i not in sampled and i not in test_frames:
            continue
        faces = app.get(frames[0])
        block = window(i, limits)
        if i in sampled:
            detections[block].append(len(faces))
        if i in test_frames:
            attempts.append(len(faces))
        if len(faces) != 1:
            continue
        large = estimate_norm(faces[0].kps, 256)
        canonical = [cv2.warpAffine(f, large, (256, 256))[:224, 16:240] for f in frames]
        if i in test_frames:
            tiles = [
                cv2.resize(x, (160, 160), interpolation=cv2.INTER_AREA)
                for x in canonical
            ]
            variants = [item for tile in tiles for item in (tile, *perturb(tile))]
            feats = face_features(judge, variants)
            held.append(
                {
                    "frame": i,
                    "source": (feats @ src_face).reshape(-1, 3).tolist(),
                    "target": (feats @ tgt_face).reshape(-1, 3).tolist(),
                }
            )
        if i not in sampled:
            continue
        aligned = [
            cv2.resize(x, (112, 112), interpolation=cv2.INTER_AREA) for x in canonical
        ]
        features = normalize(recognition.get_feat(aligned))
        large[:, 2] += 48
        crops = [cv2.warpAffine(f, large, (352, 352)) for f in frames]
        if sampled[i] in (1, 6, 19, 33, 46, 64, 86, 112, 128, 139, 143, 148, 153):
            sheet.append(np.hstack([cv2.resize(f, (220, 220)) for f in crops]))
        rows.append(
            {
                "frame": i,
                "window": block,
                "src": (features @ source).tolist(),
                "tgt": (features @ target).tolist(),
                "mouth": [mouth(landmarker, f) for f in crops],
                "chroma": [chroma_error(aligned[0], f) for f in aligned],
            }
        )
    for stream in streams:
        if stream.read()[0]:
            raise RuntimeError("Sobran fotogramas")
        stream.release()
    if not held:
        raise ValueError("Ninguna detección en la reserva")
    summary = {}
    for j, name in enumerate(["original", *[p.stem for p in paths]]):
        src, tgt = [np.array([r[k][j] for r in held]) for k in ("source", "target")]
        summary[name] = {
            "frames": expected,
            "new_freezes": pauses[j],
            "swap_skipped_frames": len(skipped[j]) if j else None,
            "swap_skipped_test": len(skipped[j] & test_frames) if j else None,
            "arcface_1hz": {
                k: {**counts(v), **segment_stats(rows, k, j)}
                for k, v in detections.items()
            },
            "facenet_test": {
                **counts(attempts),
                "samples": len(held),
                "src_mean": float(src[:, 0].mean()),
                "tgt_mean": float(tgt[:, 0].mean()),
                "closer_to_src": int((src[:, 0] > tgt[:, 0]).sum()),
                "drop_jpeg75": float((src[:, 0] - src[:, 1]).mean()),
                "drop_blur1": float((src[:, 0] - src[:, 2]).mean()),
            },
        }
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "stage": stage,
                "summary": summary,
                "fps": fps,
                "reserve_indices": sorted(test_frames),
                "recovered_by_adaptive": sorted(skipped[2] - skipped[3]),
                "lost_by_adaptive": sorted(skipped[3] - skipped[2]),
                "rows": rows,
                "facenet_clean_jpeg_blur": held,
            },
            indent=2,
            allow_nan=False,
        )
    )
    if sheet and not cv2.imwrite(str(out.with_suffix(".png")), np.vstack(sheet)):
        raise OSError("No se pudo guardar la hoja")
    for name, result in summary.items():
        print(name, result["facenet_test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--mode", choices=("balance", "select", "evaluate"), default="evaluate"
    )
    parser.add_argument("videos", type=Path, nargs="*")
    args = parser.parse_args()
    if args.mode != "evaluate":
        select(args.mode == "balance")
        raise SystemExit(0)
    if not args.out or not args.videos:
        parser.error("Faltan --out y videos")
    cv2.setNumThreads(2)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path="/workspace/pretrained/face_landmarker.task"
        )
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        evaluate(args.videos, args.out, detector)
