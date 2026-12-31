"""Evaluación pareada privada de ambos sentidos. Nunca guarda fotogramas ni hojas."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from c2_experiment import CACHE, TARGET
from expressions import ROOT, detector, points, ratios
from insightface.app import FaceAnalysis
from insightface.utils.face_align import estimate_norm
from review_video import (
    digest,
    face_features,
    frozen,
    index,
    judge_model,
    normalize,
    references,
    timeline,
)
from runtime_paths import ARC_ROOT, PRETRAINED, add_path_arguments

FINAL = ROOT / "version5/final"
SELECTION = ROOT / "version5/selection.json"
VIDEO1 = ROOT / "version5/inputs/video1.mp4"
CHECKPOINT = ROOT / "version5/model/checkpoints/best.pt"
ORAL = ROOT / "version4/oral.npz"


def media(path: Path) -> dict:
    raw = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries",
            (
                "stream=codec_name,codec_type,width,height,r_frame_rate,nb_frames,"
                "start_time,duration,sample_rate,channels"
            ),
            "-of", "json", str(path),
        ]
    )
    streams = json.loads(raw)["streams"]
    audio = subprocess.check_output(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
            "-map", "0:a:0", "-c:a", "copy", "-f", "hash", "-hash", "sha256", "-",
        ]
    ).decode().strip()
    return {"streams": streams, "audio": audio}


def check_selection() -> dict:
    selected = json.loads(SELECTION.read_text())
    if selected.get("stage") != "F" or digest(CHECKPOINT) != selected["sha256"]:
        raise ValueError("Pesos finales no verificados")
    return selected


def verify_manifest(path: Path, selected: dict, origin: dict | None, input_hash: str) -> None:
    record = json.loads(path.with_suffix(".render.json").read_text())
    if (
        record.get("checkpoint") != selected["sha256"]
        or record.get("output") != digest(path)
    ):
        raise ValueError(f"Manifiesto inválido: {path.name}")
    if origin is not None:
        if any(record.get(k) != v for k, v in origin.items()):
            raise ValueError("Origen de la canción incompatible")
        if record.get("frames") != 4624 or record.get("skipped", 1) != 0:
            raise ValueError("Fotogramas omitidos o incompletos en 1→2")
    else:
        if (
            record.get("input") != input_hash
            or record.get("frames") != record.get("source_frames")
            or record.get("limit", -1) != 0
            or record.get("direction") != "video2_to_video1"
        ):
            raise ValueError("Render 2→1 incompleto")


def temporal(previous, current, old_mask, mask) -> list[float]:
    flow = cv2.calcOpticalFlowFarneback(
        current[0], previous[0], None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    flow[:, :, 0] += np.arange(mask.shape[1])
    flow[:, :, 1] += np.arange(mask.shape[0])[:, None]
    valid = (mask > 0.2) & (
        cv2.remap(old_mask, flow, None, cv2.INTER_LINEAR) > 0.2
    )
    if not valid.any():
        raise ValueError("Sin solapamiento facial")
    return [
        float(cv2.absdiff(b, cv2.remap(a, flow, None, cv2.INTER_LINEAR))[valid].mean())
        for a, b in zip(previous, current, strict=True)
    ]


def arc_embedding(arc, tiles) -> np.ndarray:
    small = [
        cv2.resize(t, (112, 112), interpolation=cv2.INTER_AREA) for t in tiles
    ]
    return normalize(arc.get_feat(small))


def closure(rows, start: int, feature: int) -> dict[str, dict]:
    frames = rows[start * 30 : start * 30 + 30]
    values = []
    for frame in frames:
        row = []
        complete = True
        for stream in frame:
            if stream[0] is None or stream[1] is None or stream[feature] is None:
                complete = False
                break
            row.append(
                (stream[0] + stream[1]) / 2 if feature == 0 else stream[feature]
            )
        if complete:
            values.append(row)
    limit = 0.04 if feature == 2 else 0.16
    selected = [row for row in values if row[0] <= limit]
    names = ("original", "C", "E3", "F")
    return {
        key: {
            "closed_when_original_closed": sum(row[j] <= limit for row in selected),
            "samples": len(selected),
            "median": float(np.median([row[j] for row in values])),
        }
        for j, key in enumerate(names)
    }


@torch.inference_mode()
def evaluate_song() -> None:
    selected = check_selection()
    origin = json.loads((CACHE.parent / "adaptive.origin.json").read_text())
    paths = {
        "original": Path(TARGET),
        "C": ROOT / "controlled/C_lab_adaptativo.mp4",
        "E3_tight": ROOT / "version4/E3_tight.mp4",
        "F": FINAL / "video1_to_2.mp4",
    }
    verify_manifest(paths["F"], selected, origin, digest(paths["original"]))
    info = {k: media(p) for k, p in paths.items()}
    original = info["original"]
    if any(v != original for v in info.values()):
        raise ValueError("Diferencias de pistas, tiempos o audio")
    with np.load(CACHE) as cache:
        matrices, masks = cache["matrices"], cache["masks"]
    with np.load(ORAL) as cache:
        oral = cache["oral"]
    bounds = json.loads((ROOT / "controlled/windows.json").read_text())
    reserve = set(
        timeline([r["time"] for r in index("target", bounds["target"]["test"])], 30)
    )
    judge = judge_model()
    app = FaceAnalysis(
        name="buffalo_l", root=str(ARC_ROOT),
        allowed_modules=["detection", "recognition"],
        providers=["CUDAExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    arc = app.models["recognition"]
    sa, sf = references(arc, judge, "source", bounds["source"]["test"])
    ta, tf = references(arc, judge, "target", bounds["target"]["val"])
    streams = [cv2.VideoCapture(str(p)) for p in paths.values()]
    names = list(paths)
    landmark_rows, flows, arc_rows, face_rows = [], [], [], []
    flow_pauses = np.zeros(len(paths), int)
    oral_stats = np.zeros((len(paths) - 1, 2), dtype=np.float64)
    oral_frames = 0
    previous, small_prev, old_mask = [], [], None
    with detector() as model:
        for i in range(4624):
            frames = [s.read()[1] for s in streams]
            if any(f is None or f.shape != (1080, 1920, 3) for f in frames):
                raise RuntimeError(f"Lectura incompleta {i}")
            matrix = matrices[i].copy()
            matrix[:, 2] += 48
            crops = [cv2.warpAffine(f, matrix, (352, 352)) for f in frames]
            row = []
            for image in crops:
                p = points(model, image)
                row.append(ratios(p) if p is not None else [None] * 5)
            landmark_rows.append(row)
            small = [cv2.resize(f, (240, 135)) for f in frames]
            gray = [
                cv2.cvtColor(
                    cv2.resize(f[48:304, 48:304], (128, 128), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2GRAY,
                )
                for f in crops
            ]
            mask = cv2.resize(masks[i], (128, 128)).astype(np.float32) / 255
            if previous:
                flows.append(temporal(previous, gray, old_mask, mask))
                for j in range(1, len(paths)):
                    flow_pauses[j] += int(
                        frozen(small_prev[0], small[0], small_prev[j], small[j])
                    )
            previous, small_prev, old_mask = gray, small, mask
            if i % 30 == 15 or i in reserve:
                faces = app.get(frames[0])
                if len(faces) != 1:
                    raise ValueError(f"Detección ambigua {i}")
                trans = estimate_norm(faces[0].kps, 256)
                tiles = [
                    cv2.warpAffine(f, trans, (256, 256))[:224, 16:240] for f in frames
                ]
                if i in reserve:
                    feat = face_features(
                        judge,
                        [
                            cv2.resize(t, (160, 160), interpolation=cv2.INTER_AREA)
                            for t in tiles
                        ],
                    )
                    face_rows.append(np.stack([feat @ sf, feat @ tf], 1).tolist())
                if i % 30 == 15:
                    feat = arc_embedding(arc, tiles)
                    arc_rows.append(np.stack([feat @ sa, feat @ ta], 1).tolist())
            selected_oral = oral[i] > 0
            if int(selected_oral.sum()) >= 2:
                aligned = [
                    cv2.cvtColor(
                        cv2.warpAffine(f, matrices[i], (256, 256)), cv2.COLOR_BGR2GRAY
                    )
                    for f in frames
                ]
                ref = aligned[0][selected_oral].astype(np.float32)
                if ref.std() > 1e-6:
                    den = ref.std()
                    for j in range(1, len(paths)):
                        value = aligned[j][selected_oral].astype(np.float32)
                        oral_stats[j - 1, 0] += float(np.abs(value - ref).mean())
                        oral_stats[j - 1, 1] += float(value.std() / den)
                    oral_frames += 1
            if i % 500 == 0:
                print("1→2 evaluación", i, flush=True)
    for stream in streams:
        if stream.read()[0]:
            raise ValueError("Fotogramas adicionales")
        stream.release()
    x = np.asarray(landmark_rows, dtype=float)
    flow = np.asarray(flows)
    valid = np.isfinite(x).all(axis=(1, 2))
    if valid.sum() < 4000 or len(face_rows) != 52 or len(arc_rows) != 154:
        raise ValueError(f"Cobertura incompleta: {valid.sum()}, {len(face_rows)}, {len(arc_rows)}")
    summary = {}
    for j, name in enumerate(names):
        a, b = x[valid, 0], x[valid, j]
        fs, ft = np.asarray(face_rows)[:, j].T
        src, tgt = np.asarray(arc_rows)[:, j].T
        errors = np.abs(a - b).mean(0)
        summary[name] = {
            "n": int(valid.sum()),
            "mouth_r": float(np.corrcoef(a[:, 3], b[:, 3])[0, 1]),
            "mouth_mae": float(errors[3]),
            "ear_mae": float(errors[:2].mean()),
            "brow_mae": float(errors[4]),
            "mar_mae": float(errors[2]),
            "flow_mean": float(flow[:, j].mean()),
            "flow_p95": float(np.percentile(flow[:, j], 95)),
            "flow_excess_p95": float(np.percentile(flow[:, j] - flow[:, 0], 95)),
            "freezes": int(flow_pauses[j]),
            "arc_n": len(arc_rows),
            "arc_src_median": float(np.median(src)),
            "arc_tgt_median": float(np.median(tgt)),
            "face_n": len(face_rows),
            "face_src": float(fs.mean()),
            "face_tgt": float(ft.mean()),
            "face_margin": float((fs - ft).mean()),
            "face_closer": int((fs > ft).sum()),
        }
    oral_summary = {
        "columns": names[1:],
        "metrics": ["mae_gray", "relative_contrast"],
        "frames": oral_frames,
        "mean": (oral_stats / max(1, oral_frames)).tolist(),
    }
    result = {
        "summary": summary,
        "media": info,
        "oral": oral_summary,
        "frames": 4624,
        "flow_pairs": len(flows),
        "lips_33": closure(landmark_rows, 33, 2),
        "eyes_139": closure(landmark_rows, 139, 0),
        "critical": {
            str(i): landmark_rows[i] for i in (990, 1005, 1019, 4170, 4185, 4199)
        },
    }
    with (FINAL / "evaluation_song.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False)
    print(json.dumps({"summary": summary, "oral": oral_summary,
                      "lips_33": result["lips_33"], "eyes_139": result["eyes_139"]},
                     indent=2))


@torch.inference_mode()
def evaluate_reverse() -> None:
    selected = check_selection()
    original = Path(VIDEO1)
    output = FINAL / "video2_to_1.mp4"
    input_hash = digest(original)
    verify_manifest(output, selected, None, input_hash)
    info_o, info_n = media(original), media(output)
    if info_o != info_n:
        raise ValueError("Pistas, tiempos o audio distintos en 2→1")
    cv2.setNumThreads(2)
    judge = judge_model()
    app = FaceAnalysis(
        name="buffalo_l", root=str(ARC_ROOT),
        allowed_modules=["detection", "recognition"],
        providers=["CUDAExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    arc = app.models["recognition"]
    bounds = json.loads((ROOT / "controlled/windows.json").read_text())
    sa, sf = references(arc, judge, "source", bounds["source"]["test"])
    ta, tf = references(arc, judge, "target", bounds["target"]["val"])
    import mediapipe as mp

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(PRETRAINED / "face_landmarker.task")
        )
    )
    streams = [cv2.VideoCapture(str(original)), cv2.VideoCapture(str(output))]
    width = int(streams[0].get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(streams[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(streams[0].get(cv2.CAP_PROP_FRAME_COUNT))
    fps = streams[0].get(cv2.CAP_PROP_FPS)
    if width != 1280 or height != 720 or n != 21591 or fps <= 0:
        raise ValueError("Toma 1 inesperada")
    landmark_rows = np.full((n, 2, 5), np.nan, np.float32)
    flows = []
    pauses = 0
    arc_rows, face_rows = [], []
    previous_frames = None
    previous_small = None
    previous_bbox = None
    identity_step = max(1, round(fps * 5))
    face_reserve = set(
        np.unique(np.rint(np.linspace(0, n - 1, 52)).astype(int)).tolist()
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        for i in range(n):
            frames = [s.read()[1] for s in streams]
            if any(f is None or f.shape != (720, 1280, 3) for f in frames):
                raise RuntimeError(f"Lectura incompleta 2→1 en {i}")
            small = [cv2.resize(f, (240, 135)) for f in frames]
            gray = [cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in small]
            bbox = None
            for j, frame in enumerate(frames):
                rgb = cv2.cvtColor(
                    cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2RGB,
                )
                result = landmarker.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                )
                if result.face_landmarks:
                    p = np.array(
                        [
                            (q.x * width, q.y * height)
                            for q in result.face_landmarks[0]
                        ]
                    )
                    landmark_rows[i, j] = ratios(p)
                    if j == 0:
                        bbox = np.array(
                            [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]
                        )
                        bbox[0::2] /= width
                        bbox[1::2] /= height
                        pad = 0.05
                        bbox[0] = max(0.0, bbox[0] - pad)
                        bbox[1] = max(0.0, bbox[1] - pad)
                        bbox[2] = min(1.0, bbox[2] + pad)
                        bbox[3] = min(1.0, bbox[3] + pad)
            if previous_frames is not None and previous_bbox is not None and bbox is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    gray[0], previous_frames[0], None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                grid_x = np.arange(240, dtype=np.float32)[None, :]
                grid_y = np.arange(135, dtype=np.float32)[:, None]
                map_x, map_y = flow[..., 0] + grid_x, flow[..., 1] + grid_y
                region = np.zeros((135, 240), np.float32)
                x0 = int(previous_bbox[0] * 240)
                x1 = max(x0 + 1, math.ceil(previous_bbox[2] * 240))
                y0 = int(previous_bbox[1] * 135)
                y1 = max(y0 + 1, math.ceil(previous_bbox[3] * 135))
                region[y0:y1, x0:x1] = 1
                moved = cv2.remap(region, map_x, map_y, cv2.INTER_LINEAR)
                valid = moved > 0.5
                if valid.any():
                    row = []
                    for j in range(2):
                        warped = cv2.remap(
                            previous_frames[j], map_x, map_y, cv2.INTER_LINEAR
                        )
                        row.append(
                            float(cv2.absdiff(gray[j], warped)[valid].mean())
                        )
                    flows.append(row)
                else:
                    flows.append([float("nan"), float("nan")])
            if previous_small is not None:
                pauses += int(frozen(previous_small[0], small[0], previous_small[1], small[1]))
            previous_frames = gray
            previous_small = small
            previous_bbox = bbox
            if i % identity_step == 0 or i in face_reserve:
                faces = app.get(frames[0])
                if len(faces) == 1:
                    trans = estimate_norm(faces[0].kps, 256)
                    tiles = [
                        cv2.warpAffine(f, trans, (256, 256))[:224, 16:240]
                        for f in frames
                    ]
                    if i % identity_step == 0:
                        feat = arc_embedding(arc, tiles)
                        arc_rows.append(
                            {"frame": i, "src": (feat @ sa).tolist(), "tgt": (feat @ ta).tolist()}
                        )
                    if i in face_reserve:
                        feat = face_features(
                            judge,
                            [
                                cv2.resize(t, (160, 160), interpolation=cv2.INTER_AREA)
                                for t in tiles
                            ],
                        )
                        face_rows.append(
                            {"frame": i, "src": (feat @ sf).tolist(), "tgt": (feat @ tf).tolist()}
                        )
            if i % 1000 == 0:
                print("2→1 evaluación", i, n, flush=True)
    for stream in streams:
        if stream.read()[0]:
            raise ValueError("Fotogramas adicionales en 2→1")
        stream.release()
    if digest(original) != input_hash:
        raise ValueError("El video 1 cambió")
    flow_arr = np.asarray(flows)
    valid_flow = np.isfinite(flow_arr).all(1)
    x = landmark_rows
    valid = np.isfinite(x).all(axis=(1, 2))
    if valid.sum() < 0.5 * n or valid_flow.sum() < 0.5 * n or len(arc_rows) < 50 or len(face_rows) < 30:
        raise ValueError(
            f"Cobertura insuficiente: {valid.sum()}/{n}, {valid_flow.sum()}, {len(arc_rows)}, {len(face_rows)}"
        )
    summary = {}
    for j, name in enumerate(("original", "F_reverse")):
        a, b = x[valid, 0], x[valid, j]
        errors = np.abs(a - b).mean(0)
        fs = np.asarray([r["src"][j] for r in face_rows])
        ft = np.asarray([r["tgt"][j] for r in face_rows])
        src = np.asarray([r["src"][j] for r in arc_rows])
        tgt = np.asarray([r["tgt"][j] for r in arc_rows])
        summary[name] = {
            "n": int(valid.sum()),
            "mouth_r": float(np.corrcoef(a[:, 3], b[:, 3])[0, 1]),
            "mouth_mae": float(errors[3]),
            "ear_mae": float(errors[:2].mean()),
            "mar_mae": float(errors[2]),
            "flow_mean": float(flow_arr[valid_flow, j].mean()),
            "flow_p95": float(np.percentile(flow_arr[valid_flow, j], 95)),
            "flow_excess_p95": float(
                np.percentile(flow_arr[valid_flow, j] - flow_arr[valid_flow, 0], 95)
            ),
            "freezes": int(pauses),
            "arc_n": len(arc_rows),
            "arc_src_median": float(np.median(src)),
            "arc_tgt_median": float(np.median(tgt)),
            "arc_tgt_closer": int((tgt > src).sum()),
            "face_n": len(face_rows),
            "face_src": float(fs.mean()),
            "face_tgt": float(ft.mean()),
            "face_margin_tgt": float((ft - fs).mean()),
            "face_closer_target": int((ft > fs).sum()),
        }
    result = {
        "summary": summary,
        "media": info_o,
        "frames": n,
        "flow_pairs": int(valid_flow.sum()),
        "fps": fps,
        "direction": "video2_to_video1",
        "identity_reference": "fixed old test/validation prototypes",
        "coverage": {
            "landmarks": float(valid.sum() / n),
            "flows": float(valid_flow.sum() / n),
            "arc_samples": len(arc_rows),
            "face_samples": len(face_rows),
        },
    }
    with (FINAL / "evaluation_reverse.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False)
    np.savez_compressed(
        FINAL / "reverse_rows.npz",
        ratios=landmark_rows,
        flows=flow_arr,
        arc_frames=np.array([r["frame"] for r in arc_rows]),
        arc_src=np.array([r["src"] for r in arc_rows]),
        arc_tgt=np.array([r["tgt"] for r in arc_rows]),
        face_frames=np.array([r["frame"] for r in face_rows]),
        face_src=np.array([r["src"] for r in face_rows]),
        face_tgt=np.array([r["tgt"] for r in face_rows]),
    )
    print(json.dumps(result["summary"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.add_argument("mode", choices=["song", "reverse"])
    args = parser.parse_args()
    if args.mode == "song":
        evaluate_song()
    else:
        evaluate_reverse()


if __name__ == "__main__":
    main()
