"""Evaluación pareada del video codificado. Solo se exportan imágenes de destino y resultados."""

import json
import subprocess

import cv2
import numpy as np
from c2_experiment import CACHE, ROWS, TARGET
from expressions import OUT, ROOT, detector, points, ratios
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
from runtime_paths import ARC_ROOT, add_path_arguments


def temporal(previous, current, old_mask, mask) -> list[float]:
    # Flujo inverso en el destino, compartido por todas las composiciones.
    flow = cv2.calcOpticalFlowFarneback(current[0], previous[0], None, 0.5, 3, 15, 3, 5, 1.2, 0)
    flow[:, :, 0] += np.arange(mask.shape[1])
    flow[:, :, 1] += np.arange(mask.shape[0])[:, None]
    valid = (mask > 0.2) & (cv2.remap(old_mask, flow, None, cv2.INTER_LINEAR) > 0.2)
    if not valid.any():
        raise ValueError("Sin solapamiento facial")
    return [
        float(cv2.absdiff(b, cv2.remap(a, flow, None, cv2.INTER_LINEAR))[valid].mean())
        for a, b in zip(previous, current, strict=True)
    ]


def media(path) -> dict:
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_name,codec_type,width,height,r_frame_rate,nb_frames,start_time,duration,sample_rate,channels",
        "-of", "json", str(path),
    ])
    streams = json.loads(raw)["streams"]
    audio = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-map", "0:a:0", "-c:a", "copy", "-f", "hash", "-hash", "sha256", "-",
    ]).decode().strip()
    return {"streams": streams, "audio": audio}


def check_inputs(paths) -> dict:
    info = {key: media(p) for key, p in paths.items()}
    original = info["original"]
    if any(v != original for v in info.values()):
        raise ValueError("Revisar pistas, tiempos o audio")
    selection = json.loads((CACHE.parent / "selection.json").read_text())["runs"]["E3"]
    selected_e4 = json.loads((OUT / "selection.json").read_text())
    video, masks, oral = digest(TARGET), digest(CACHE), digest(OUT / "oral.npz")
    for key, path in paths.items():
        if key == "original":
            continue
        record = json.loads(path.with_suffix(".render.json").read_text())
        expected = selected_e4 if key == "E4" else selection
        if (record["output"] != digest(path) or record["video"] != video
                or record["cache"] != masks or record["checkpoint"] != expected["sha256"]
                or record["frames"] != 4624 or record["skipped"]):
            raise ValueError(f"Fallo de procedencia: {key}")
        if key in ("E3", "E4") and (record["oral"] != oral or record["sigma"] != 1.8):
            raise ValueError("Parámetros orales distintos")
    return original


def summarize(values, flows, arc, face, pauses, names) -> dict:
    x = np.asarray(values, dtype=float)
    flow = np.asarray(flows)
    valid = np.isfinite(x).all(axis=(1, 2))
    if valid.sum() < 3 or len(face) != 52 or len(arc) != 154:
        raise ValueError(f"Cobertura incompleta: {valid.sum()}, {len(face)}, {len(arc)}")
    result = {}
    for j, name in enumerate(names):
        a, b = x[valid, 0], x[valid, j]
        fs, ft = np.asarray(face)[:, j].T
        src, tgt = np.asarray(arc)[:, j].T
        errors = np.abs(a - b).mean(0)
        result[name] = {
            "n": len(a), "mouth_r": float(np.corrcoef(a[:, 3], b[:, 3])[0, 1]),
            "mouth_mae": float(errors[3]), "ear_mae": float(errors[:2].mean()),
            "brow_mae": float(errors[4]), "mar_mae": float(errors[2]),
            "flow_mean": float(flow[:, j].mean()), "flow_p95": float(np.percentile(flow[:, j], 95)),
            "flow_excess_p95": float(np.percentile(flow[:, j] - flow[:, 0], 95)),
            "freezes": int(pauses[j]), "arc_n": len(arc),
            "arc_src_median": float(np.median(src)), "arc_tgt_median": float(np.median(tgt)),
            "face_n": len(face), "face_src": float(fs.mean()), "face_tgt": float(ft.mean()),
            "face_margin": float((fs - ft).mean()), "face_closer": int((fs > ft).sum()),
        }
    return result


def evaluate() -> None:
    cv2.setNumThreads(2)
    paths = {"original": TARGET, "C": ROOT / "controlled/C_lab_adaptativo.mp4",
             "E3": OUT / "E3_tight.mp4", "E4": OUT / "E4_tight.mp4"}
    info = check_inputs(paths)
    with np.load(CACHE) as cache:
        matrices, masks = cache["matrices"], cache["masks"]
    bounds = json.loads((CACHE.parent / "windows.json").read_text())
    reserve = set(timeline([r["time"] for r in index("target", bounds["target"]["test"])], 30))
    judge = judge_model()
    app = FaceAnalysis(name="buffalo_l", root=str(ARC_ROOT),
                       allowed_modules=["detection", "recognition"], providers=["CUDAExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    arc = app.models["recognition"]
    sa, sf = references(arc, judge, "source", bounds["source"]["test"])
    ta, tf = references(arc, judge, "target", bounds["target"]["val"])
    streams = [cv2.VideoCapture(str(p)) for p in paths.values()]
    landmark_rows, flows, arc_rows, face_rows, sheet, details = [], [], [], [], [], []
    pauses = np.zeros(len(paths), int)
    previous, small_prev = [], []
    old_mask = None
    probes = {30*s + 15 for s in ROWS}
    critical = {30*s + offset for s in (33, 139) for offset in (0, 10, 15, 20, 29)}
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
            if i in probes:
                sheet.append(np.hstack([cv2.resize(f, (220, 220)) for f in crops]))
            if i in critical:
                details.append(np.hstack(crops))
            small = [cv2.resize(f, (240, 135)) for f in frames]
            gray = [cv2.cvtColor(cv2.resize(f[48:304, 48:304], (128, 128),
                                              interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for f in crops]
            mask = cv2.resize(masks[i], (128, 128)).astype(np.float32) / 255
            if previous:
                flows.append(temporal(previous, gray, old_mask, mask))
                for j in range(1, len(paths)):
                    pauses[j] += int(frozen(small_prev[0], small[0], small_prev[j], small[j]))
            previous, small_prev, old_mask = gray, small, mask
            if i % 30 == 15 or i in reserve:
                faces = app.get(frames[0])
                if len(faces) != 1:
                    raise ValueError(f"Detección ambigua {i}")
                trans = estimate_norm(faces[0].kps, 256)
                tiles = [cv2.warpAffine(f, trans, (256, 256))[:224, 16:240] for f in frames]
                if i in reserve:
                    feat = face_features(judge, [cv2.resize(t, (160, 160), interpolation=cv2.INTER_AREA) for t in tiles])
                    face_rows.append(np.stack([feat @ sf, feat @ tf], 1).tolist())
                if i % 30 == 15:
                    feat = normalize(arc.get_feat([cv2.resize(t, (112, 112), interpolation=cv2.INTER_AREA) for t in tiles]))
                    arc_rows.append(np.stack([feat @ sa, feat @ ta], 1).tolist())
            if i % 500 == 0:
                print("evaluación", i, flush=True)
    for s in streams:
        if s.read()[0]:
            raise ValueError("Fotogramas adicionales")
        s.release()
    for name, panels in (("revision", sheet), ("critical", details)):
        if not cv2.imwrite(str(OUT / (name + ".png")), np.vstack(panels)):
            raise OSError(name)
    summary = summarize(landmark_rows, flows, arc_rows, face_rows, pauses, paths)
    result = {"summary": summary, "media": info, "frames": len(landmark_rows), "flow_pairs": len(flows),
              "critical": {i: landmark_rows[i] for i in sorted(critical)},
              "ratios": landmark_rows, "flows": flows, "facenet": face_rows, "arcface": arc_rows}
    with (OUT / "evaluation.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.parse_args()
    evaluate()
