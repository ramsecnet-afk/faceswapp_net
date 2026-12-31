"""Comparación por segundo del render final; solo escribe métricas."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from expressions import CROP_ROOT, detector, points, ratios
from insightface.model_zoo.arcface_onnx import ArcFaceONNX
from runtime_p0 import ROOT, base, joint

OUT = ROOT / "version9/final"
INPUT = Path(__file__).resolve().parent.parent / "inputs" / "e9"
joint.DATA = CROP_ROOT


def media(path: Path) -> dict:
    audio = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map",
        "0:a:0", "-c:a", "copy", "-f", "hash", "-hash", "sha256", "-"]).decode().strip()
    times = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
        "packet=stream_index,pts_time", "-of", "json", str(path)])
    packets = json.loads(times)["packets"]
    return {"audio": audio, "pts": [sorted(p["pts_time"] for p in packets
                if p["stream_index"] == n) for n in (0, 1)]}


def main() -> None:
    paths = [INPUT / "target.mp4", INPUT / "version5/video1_to_2.mp4",
             INPUT / "version8/video1_to_2.mp4", OUT / "song.mp4"]
    ref = media(paths[0])
    if any(media(p) != ref for p in paths[1:]):
        raise RuntimeError("Diferencias de audio o tiempos")
    print("AAC y PTS idénticos", ref["audio"], flush=True)
    cv2.setNumThreads(2)
    splits = json.loads((OUT.parent / "splits.json").read_text())
    path = str(INPUT / "models/buffalo_l/w600k_r50.onnx")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    session = ort.InferenceSession(path, opt, providers=["CUDAExecutionProvider"])
    arc = ArcFaceONNX(model_file=path, session=session)
    centers = []
    for role in ("source", "target"):
        group = splits[role]
        imgs = base.load_folder(joint.DATA / role, range(len(group["times"])))
        centers.append(joint.prototype(base.arc_features(arc, imgs[group["train"]])))
    with np.load(ROOT / "controlled/adaptive.npz") as cache:
        matrices = cache["matrices"]
    indices = np.arange(15, 4624, 30)
    rows = np.full((4, len(indices), 7), np.nan)
    with detector() as model:
        for j, video in enumerate(paths):
            cap = cv2.VideoCapture(str(video))
            try:
                for i in range(4624):
                    if not cap.grab():
                        raise ValueError(i)
                    if i % 30 != 15:
                        continue
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError(i)
                    matrix = matrices[i].copy()
                    matrix[:, 2] += 48
                    tile = cv2.warpAffine(frame, matrix, (352, 352))
                    p = points(model, tile)
                    if p is not None:
                        rows[j, i//30, :5] = ratios(p)
                    crop = cv2.resize(tile[48:272, 64:288], (112, 112), interpolation=cv2.INTER_AREA)
                    feat = arc.get_feat([crop])[0]
                    rows[j, i//30, 5:] = np.stack(centers) @ (feat / np.linalg.norm(feat))
                if cap.grab():
                    raise ValueError("Fotogramas adicionales")
            finally:
                cap.release()
    valid = np.isfinite(rows).all(axis=(0, 2))
    np.savez_compressed(OUT / "paired.npz", frames=indices, rows=rows, valid=valid)
    ref_rows = rows[0, valid]
    closed = ref_rows[:, 2] <= .04
    report = {"audio": ref["audio"], "pts_equal": True, "total": len(indices), "valid": int(valid.sum()),
                  "closed": int(closed.sum()), "opened": int((~closed).sum())}
    for name, data in zip(("E5", "E8", "E9"), rows[1:, valid], strict=True):
        pred = data[:, 2] <= .04
        report[name] = {"margin": float((data[:, 5]-data[:, 6]).mean()),
            "mouth_mae": float(abs(data[:, 2]-ref_rows[:, 2]).mean()),
            "eyes_mae": float(abs(data[:, :2]-ref_rows[:, :2]).mean()),
            "recovered": int((pred & closed).sum()), "false_closed": int((pred & ~closed).sum())}
    text = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "comparison.json").write_text(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-dir", type=Path, default=INPUT)
    parser.add_argument("--crop-root", type=Path, default=None)
    args = parser.parse_args()
    INPUT = args.inputs_dir
    if args.crop_root is not None:
        joint.DATA = args.crop_root
    main()
