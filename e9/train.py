"""E9 bidireccional. Ejecutar con auditoria_tecnica/p0 y e9 en PYTHONPATH."""
import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import continuation
import contracts
import numpy as np
import onnxruntime as ort
import torch
from insightface.model_zoo.arcface_onnx import ArcFaceONNX
from runtime_p0 import ROOT, FloatHead, base, joint, net, norm
from torch.nn import functional as F
from trainer import ReplayAda

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "version9"
INPUT = PROJECT_ROOT / "inputs" / "e9"
CROP_ROOT_DIR = PROJECT_ROOT / "inputs" / "crops"
PRETRAINED_DIR = PROJECT_ROOT / "pretrained"
joint.DATA = CROP_ROOT_DIR
DEADLINE = None
EPOCHS_LIMIT = None
ROLES = ("source", "target")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split(rows: list[tuple[float, str]], duration: float) -> tuple[list[int], list[int]]:
    cut = duration * 0.85
    val = [i for i, (t, _) in enumerate(rows) if cut <= t < duration]
    blocked = {rows[i][1] for i in val}
    train = [i for i, (t, h) in enumerate(rows) if 0 <= t < cut - 1 and h not in blocked]
    if not train or not val or any(not 0 <= t < duration for t, _ in rows):
        raise ValueError("Partición temporal inválida")
    return train, val


def active(step: int) -> tuple[bool, bool, bool]:
    return base.train_d(step), base.ramp(step) > 0, step % 4 == 0


def select(score: float, best: float, patience: int) -> tuple[float, int, bool]:
    if not math.isfinite(score):
        raise ValueError("Validación no finita")
    if score > best + joint.MIN_DELTA:
        return score, 0, True
    return best, patience + 1, False


def partition() -> dict:
    manifest = json.loads((ROOT / "auditoria_tecnica/manifiesto_reanudacion.json").read_text())
    result = {}
    for role, key in zip(ROLES, ("fuente_video", "destino_video"), strict=True):
        video = INPUT / f"{role}.mp4"
        folder = joint.DATA / role
        tree = hashlib.sha256()
        for f in sorted(folder.iterdir()):
            tree.update(str(f.relative_to(ROOT)).encode() + b"\0" + bytes.fromhex(sha(f)))
        if (tree.hexdigest() != manifest["datos"][role]["sha256_arbol"]
                or sha(video) != manifest["datos"][key]["sha256"]):
            raise ValueError("Manifiesto no coincide")
        stream = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
            "-of", "json", str(video)]))["streams"][0]
        num, den = map(int, stream["avg_frame_rate"].split("/"))
        duration = float(stream["duration"])
        rows = base.metadata(folder)
        times = [r["time"] for r in rows]
        frames = [round(t * num / den) for t in times]
        if len(set(frames)) != len(rows) or any(
            abs(i * den / num - t) > 0.00051 or i >= int(stream["nb_frames"])
            for i, t in zip(frames, times, strict=True)
        ):
            raise ValueError("Índices temporales ambiguos")
        hashes = [sha(folder / r["file"]) for r in rows]
        train, val = split(list(zip(times, hashes, strict=True)), duration)
        result[role] = {"train": train, "val": val, "frames": frames, "times": times, "hashes": hashes,
                            "video": manifest["datos"][key]["sha256"], "duration": duration,
                            "start": float(stream["start_time"])}
    groups = [{d["hashes"][i] for d in result.values() for i in d[k]} for k in ("train", "val")]
    if groups[0] & groups[1]:
        raise ValueError("Duplicados entre conjuntos")
    return result


def prepare() -> None:
    data = partition()
    with (OUT / "splits.json").open("x") as f:
        json.dump(data, f, sort_keys=True)
    for role, d in data.items():
        print(role, "train", len(d["train"]), "val", len(d["val"]),
              "excluded", len(d["times"]) - len(d["train"]) - len(d["val"]))


def datasets(splits: dict) -> tuple[dict, dict]:
    joint.OUT = OUT
    arrays = joint.load_arrays()
    training, probe = {}, {}
    for role in ROLES:
        rows = splits[role]
        for suffix in ("images", "masks", "regions"):
            name = f"{role}_{suffix}"
            value = arrays[name]
            training[name] = value[rows["train"]]
            probe[name if suffix == "images" else name[:-1]] = value[rows["val"]]
    return training, probe


def update(step: int, models: dict, streams: list, arrays: dict, ids: list,
           ada: ReplayAda, dino: torch.nn.Module, weights: dict) -> dict:
    start = time.monotonic()
    train_d, adversarial, perceptual = active(step)
    g, d = models["g"], models["d"]
    og, od = models["opt_g"], models["opt_d"]
    si, ti = (s.next() for s in streams)
    x, y, mx, my, rx, ry = joint.make_flip(*[
        arrays[f"{role}_{suffix}"][ix].cuda()
        for suffix in ("images", "masks", "regions")
        for role, ix in (("target", ti), ("source", si))])
    zs, zt = ids
    n = len(ti)
    own = torch.cat([y[:n//2], x[n//2:]])
    z = torch.cat([zs.expand(n//2, -1), zt.expand(n//2, -1)])
    og.zero_grad(set_to_none=True)
    od.zero_grad(set_to_none=True)
    g.train()
    d.train().requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        f, r = g(x, zs.expand(n, -1)), g(y, zt.expand(n, -1))
        self_image = g(own, z)
        a, b, c, e = [d(v[:, :, 56:232, 40:216])[0]
                      for v in (y, f.detach(), x, r.detach())]
        critic = (net.hinge_discriminator_loss(a, b) + net.hinge_discriminator_loss(c, e)) / 2
    if not torch.isfinite(critic) or f.dtype != torch.float32:
        raise RuntimeError("Crítico no finito o salida sin FP32")
    dn = 0.0
    if train_d:
        critic.backward()
        dn = float(torch.nn.utils.clip_grad_norm_(d.parameters(), 2., error_if_nonfinite=True))
        od.step()
    d.eval().requires_grad_(False)
    parts = {}
    for fake, real, mask, region, identity in ((f, x, mx, rx, zs), (r, y, my, ry, zt)):
        bg = 1 - mask
        color = F.smooth_l1_loss(base.chroma(fake), base.chroma(real), beta=.035, reduction="none")
        features = base.identity_embedding(ada, fake.cpu(), step % 2 == 0)
        values = {
            "l1": base.masked_mean((fake - real).abs(), bg),
            "color": base.masked_mean(color, bg),
            "ssim": base.masked_mean(1 - net.stft_ssim_map(fake, real), 1 - F.max_pool2d(mask, 7, 1, 3)),
            "lowfreq": base.masked_mean(F.avg_pool2d(fake - real, 16).abs(), F.avg_pool2d(mask, 16)),
            "expression": base.expression_loss(fake, real, region),
            "id": (1 - (features * identity).sum(1)).mean(),
        }
        if adversarial:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = d(fake[:, :, 56:232, 40:216])
            values["adv"] = net.hinge_generator_loss(logits) * base.ramp(step)
        for k, value in values.items():
            parts[k] = parts.get(k, 0) + value / 2
    parts["self"] = F.l1_loss(self_image, own) + .2 * (1 - net.stft_ssim_map(self_image, own).mean())
    if perceptual:
        parts["dino"] = continuation.perceptual(step, dino, f, r, x, y)
    w = g.final_conv[1].weight
    coeff = joint.calibrate_expression(parts["id"] * weights["id"], parts["expression"], w)
    terms = {k: v * (coeff if k == "expression" else weights[k]) for k, v in parts.items()}
    stats = contracts.gradients(terms, w)
    bad = {k: v for k, v in stats.items() if isinstance(v, str)}
    if bad:
        raise RuntimeError(f"Gradientes inválidos en {step}: {bad}")
    loss = torch.stack(list(terms.values())).sum()
    loss.backward()
    gn = float(torch.nn.utils.clip_grad_norm_(g.parameters(), 1., error_if_nonfinite=True))
    og.step()
    base.update_ema(models["ema"], g, step)
    return {"step": step, "g": loss.item(), "d": critic.item(), "grad_g": gn, "grad_d": dn,
                "losses": {k: v.item() for k, v in parts.items()}, "expression_weight": coeff,
                "norms": {k: norm(v) for k, v in stats.items()}, "dino_active": perceptual,
                "adv_active": adversarial, "d_update": train_d, "mask": [my.mean().item(), mx.mean().item()],
                "seconds": time.monotonic()-start, "peak_bytes": torch.cuda.max_memory_allocated()}


def run() -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    base.seed_all(joint.SEED)
    splits = json.loads((OUT / "splits.json").read_text())
    if splits != partition():
        raise ValueError("Partición alterada")
    arrays, probe = datasets(splits)
    path = str(INPUT / "models/buffalo_l/w600k_r50.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(path, options, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    arc = ArcFaceONNX(model_file=path, session=session)
    print(session.get_providers(), flush=True)
    images = [arrays[f"{r}_images"] for r in ROLES]
    start = time.monotonic()
    centers = np.stack([joint.prototype(base.arc_features(arc, x)) for x in images])
    print("centers_seconds", time.monotonic() - start, flush=True)
    ada = ReplayAda(str(PRETRAINED_DIR / "adaface")).cuda().eval()
    with torch.no_grad():
        ids = [F.normalize(torch.cat([base.AdaFaceTeacher.forward(ada, b.cuda())
                                     for b in x.split(16)]).mean(0, keepdim=True), dim=1)
               for x in images]
    dino = base.DinoTeacher(str(PRETRAINED_DIR / "dinov2-large"), True).cuda().eval()
    base.seed_all(joint.SEED)
    g = net.Generator(image_size=256, embedding_dim=512).cuda()
    g.final_conv = FloatHead(*g.final_conv)
    d = net.MultiScaleDiscriminator().cuda()
    models = {"g": g, "d": d, "ema": copy.deepcopy(g).eval().requires_grad_(False),
                  "opt_g": torch.optim.Adam(g.parameters(), lr=2e-4, betas=(.5, .999)),
                  "opt_d": torch.optim.Adam(d.parameters(), lr=8e-5, betas=(.5, .999))}
    streams = [joint.Stream(len(x), joint.BATCH) for x in images]
    weights = joint.weights_for_run()
    files = [OUT / "splits.json", OUT / "all_data.npz", Path(__file__).resolve(),
             ROOT / "controlled/weights.json", *sorted((ROOT / "auditoria_tecnica/p0").glob("*.py"))]
    signature = {str(p.relative_to(ROOT)): sha(p) for p in files}
    ck = OUT / "checkpoints"
    latest = ck / "latest.pt"
    if latest.exists():
        meta = continuation.restore_state(latest, models, streams)
        if signature != meta["signature"] or not all(
                torch.equal(a.cpu(), b) for a, b in zip(ids, meta["ids"], strict=True)):
            raise ValueError("Reanudación incompatible")
    else:
        ck.mkdir()
        meta = {"step": 0, "best": -1e9, "patience": 0, "history": [], "signature": signature,
                    "ids": [v.cpu() for v in ids]}
        torch.save(dict(zip(ROLES, meta["ids"], strict=True)), OUT / "identity_vectors.pt")
        (OUT / "manifest.json").write_text(json.dumps({"signature": signature, "weights": weights,
            "seed": joint.SEED, "batch": joint.BATCH, "steps_per_epoch": joint.STEPS_PER_EPOCH}, indent=2))
    end = DEADLINE if DEADLINE is not None else float("inf")
    limit = min(joint.MAX_EPOCHS, EPOCHS_LIMIT if EPOCHS_LIMIT is not None else joint.MAX_EPOCHS)
    while len(meta["history"]) < limit and not joint.should_stop(len(meta["history"]), meta["patience"]):
        if time.time() >= end:
            break
        with (OUT / "steps.jsonl").open("a") as log:
            while True:
                row = update(meta["step"], models, streams, arrays, ids, ada, dino, weights)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                meta["step"] += 1
                if meta["step"] % joint.STEPS_PER_EPOCH == 0 or time.time() >= end:
                    break
        if meta["step"] % joint.STEPS_PER_EPOCH == 0:
            scores = {}
            for kind in ("g", "ema"):
                score, _ = joint.monitor(models[kind], ada, arc, centers, probe, *ids)
                score["samples"] = sum(len(splits[r]["val"]) for r in ROLES)
                scores[kind] = score
            kind = max(scores, key=lambda k: scores[k]["score"])
            meta["best"], meta["patience"], improved = select(
                scores[kind]["score"], meta["best"], meta["patience"])
            event = {"epoch": len(meta["history"])+1, "step": meta["step"], "scores": scores,
                         "picked": kind, "improved": improved}
            meta["history"].append(event)
            if improved:
                torch.save(models[kind].state_dict(), ck / "best.tmp")
                (ck / "best.tmp").replace(ck / "best.pt")
                (OUT / "selection.json").write_text(json.dumps(event, allow_nan=False))
            (OUT / "metrics.json").write_text(json.dumps(meta["history"], allow_nan=False))
            print(json.dumps(event), flush=True)
        tmp = ck / f"save-{os.getpid()}-{meta['step']}.tmp"
        continuation.save_state(tmp, models, streams, meta)
        tmp.replace(latest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-dir", type=Path, default=INPUT, help="Carpeta con source.mp4, target.mp4, modelos y renders.")
    parser.add_argument("--crop-root", type=Path, default=CROP_ROOT_DIR, help="Carpeta con recortes source/ y target/.")
    parser.add_argument("--pretrained-dir", type=Path, default=PRETRAINED_DIR)
    parser.add_argument("--epochs", type=int, default=None, help="Época máxima absoluta.")
    parser.add_argument("--deadline", type=float, default=None, help="Límite Unix en segundos.")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    INPUT = args.inputs_dir
    CROP_ROOT_DIR = args.crop_root
    joint.DATA = CROP_ROOT_DIR
    PRETRAINED_DIR = args.pretrained_dir
    EPOCHS_LIMIT = args.epochs
    DEADLINE = args.deadline
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        run()
