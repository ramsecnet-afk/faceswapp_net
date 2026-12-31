"""Entrenamiento final bidireccional con todo el material y arquitectura corregida."""

from __future__ import annotations

import copy
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from architecture22 import (
    Generator,
    MultiScaleDiscriminator,
    hinge_discriminator_loss,
    hinge_generator_loss,
    stft_ssim_map,
)
from insightface.app import FaceAnalysis
from review_video import digest, prototype
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from train_e4 import (
    AdaFaceTeacher,
    DinoTeacher,
    arc_features,
    averages,
    chroma,
    diagnose,
    embed,
    expression_loss,
    gram_loss,
    identity_embedding,
    load_folder,
    masked_mean,
    save_grid,
    seed_all,
    train_d,
    update_ema,
)

ROOT = Path("/workspace/custom_swap")
OUT = ROOT / "version5"
DATA = ROOT / "input_faces_gabbie"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 20261231
BATCH = 8
STEPS_PER_EPOCH = 69
MAX_EPOCHS = 60
MIN_EPOCHS = 12
PATIENCE = 10
MIN_DELTA = 1e-5
EXPR_RATIO = 0.2
PROBE = 52


def calibrate_expression(
    identity: Tensor, expression: Tensor, weight: Tensor, ratio: float = EXPR_RATIO
) -> float:
    norms = [
        torch.autograd.grad(term, weight, retain_graph=True)[0].detach().norm()
        for term in (identity, expression)
    ]
    return float((ratio * norms[0] / norms[1].clamp_min(1e-8)).clamp(0, 100))


class Stream:
    """Índices aleatorios sin reemplazo en cada ciclo; no pierde el resto al cambiar de época."""

    def __init__(self, size: int, batch: int) -> None:
        self.size = size
        self.batch = batch
        self.pending = torch.empty(0, dtype=torch.long)

    def next(self) -> Tensor:
        while len(self.pending) < self.batch:
            self.pending = torch.cat([self.pending, torch.randperm(self.size)])
        result = self.pending[: self.batch]
        self.pending = self.pending[self.batch :]
        return result


def probe_indices(size: int, count: int = PROBE) -> Tensor:
    if count > size:
        raise ValueError("Muestra mayor que el conjunto")
    return torch.from_numpy(np.unique(np.rint(np.linspace(0, size - 1, count)).astype(int)))


def should_stop(epoch: int, patience: int) -> bool:
    return epoch >= MIN_EPOCHS and patience >= PATIENCE


def make_flip(
    target: Tensor,
    source: Tensor,
    target_mask: Tensor,
    source_mask: Tensor,
    target_region: Tensor,
    source_region: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    if random.random() < 0.5:
        return (
            target.flip(3),
            source.flip(3),
            target_mask.flip(3),
            source_mask.flip(3),
            target_region.flip(3),
            source_region.flip(3),
        )
    return target, source, target_mask, source_mask, target_region, source_region


def predict(gen: nn.Module, images: Tensor, identity: Tensor) -> Tensor:
    return torch.cat([gen(x, identity.expand(len(x), -1)) for x in images.split(8)])


@torch.inference_mode()
def monitor(
    gen: nn.Module,
    ada: AdaFaceTeacher,
    arc,
    centers: np.ndarray,
    probe: dict[str, Tensor],
    z_src: Tensor,
    z_tgt: Tensor,
) -> tuple[dict[str, float], Tensor]:
    gen.eval()
    target_images = probe["target_images"]
    source_images = probe["source_images"]
    target = target_images.to(DEVICE)
    source = source_images.to(DEVICE)
    target_mask = probe["target_mask"].to(DEVICE)
    source_mask = probe["source_mask"].to(DEVICE)
    target_region = probe["target_region"].to(DEVICE)
    source_region = probe["source_region"].to(DEVICE)
    fake_f = predict(gen, target, z_src).float()
    fake_r = predict(gen, source, z_tgt).float()
    own_f = predict(gen, target, z_tgt).float()
    own_r = predict(gen, source, z_src).float()
    feat = arc_features(arc, torch.cat([fake_f, fake_r]))
    half = len(target)
    sim_f = feat[:half] @ centers.T
    sim_r = feat[half:] @ centers.T
    f_src, f_tgt = map(float, sim_f.mean(0))
    r_src, r_tgt = map(float, sim_r.mean(0))
    own_f_l1 = float(F.l1_loss(own_f, target))
    own_r_l1 = float(F.l1_loss(own_r, source))
    bg_f = float(masked_mean((fake_f - target).abs(), 1 - target_mask))
    bg_r = float(masked_mean((fake_r - source).abs(), 1 - source_mask))
    expr_f = float(expression_loss(fake_f, target, target_region))
    expr_r = float(expression_loss(fake_r, source, source_region))
    score = 0.5 * (f_src - 0.5 * (f_tgt + own_f_l1 + bg_f)) + 0.5 * (
        r_tgt - 0.5 * (r_src + own_r_l1 + bg_r)
    )
    result = {
        "score": score,
        "forward_source": f_src,
        "forward_target": f_tgt,
        "forward_margin": f_src - f_tgt,
        "reverse_target": r_tgt,
        "reverse_source": r_src,
        "reverse_margin": r_tgt - r_src,
        "self_forward": own_f_l1,
        "self_reverse": own_r_l1,
        "background_forward": bg_f,
        "background_reverse": bg_r,
        "expression_forward": expr_f,
        "expression_reverse": expr_r,
        "samples": 2 * half,
    }
    return result, fake_f


def load_arrays() -> dict[str, Tensor]:
    images = {
        role: load_folder(DATA / role, range(len(sorted((DATA / role).glob("*.jpg")))))
        for role in ("source", "target")
    }
    with np.load(OUT / "all_data.npz") as audit:
        masks = {
            role: torch.from_numpy(audit[f"masks_{role}"]).float()[:, None] / 255
            for role in ("source", "target")
        }
        regions = {
            role: torch.from_numpy(audit[f"regions_{role}"]).float()[:, None]
            for role in ("source", "target")
        }
    for role in ("source", "target"):
        if len(images[role]) != len(masks[role]):
            raise ValueError(f"Conteo incompatible: {role}")
        if not (masks[role].sum((1, 2, 3)) > 0).all():
            raise ValueError(f"Máscara vacía: {role}")
        if not torch.isfinite(images[role]).all():
            raise ValueError(f"Recorte inválido: {role}")
    return {
        "source_images": images["source"],
        "target_images": images["target"],
        "source_masks": masks["source"],
        "target_masks": masks["target"],
        "source_regions": regions["source"],
        "target_regions": regions["target"],
    }


def weights_for_run() -> dict[str, float]:
    weights = json.loads((ROOT / "controlled/weights.json").read_text())
    expected = {"l1", "ssim", "color", "adv", "id", "self", "dino", "lowfreq"}
    if set(weights) != expected or not all(0 < n <= 12 for n in weights.values()):
        raise ValueError("Pesos base inválidos")
    return {k: float(v) for k, v in weights.items()}


def main() -> None:
    seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = OUT / "model"
    (out / "checkpoints").mkdir(parents=True, exist_ok=False)
    (out / "steps").mkdir(parents=True, exist_ok=True)
    (out / "epochs").mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(out / "tb_logs"))
    cv2.setNumThreads(2)
    weights = weights_for_run()
    arrays = load_arrays()
    src = arrays["source_images"]
    tgt = arrays["target_images"]
    src_mask = arrays["source_masks"]
    tgt_mask = arrays["target_masks"]
    src_region = arrays["source_regions"]
    tgt_region = arrays["target_regions"]
    print("datos:", len(src), len(tgt), "epoch_steps", STEPS_PER_EPOCH, flush=True)

    p_tgt = probe_indices(len(tgt))
    p_src = probe_indices(len(src))
    probe = {
        "target_images": tgt[p_tgt],
        "source_images": src[p_src],
        "target_mask": tgt_mask[p_tgt],
        "source_mask": src_mask[p_src],
        "target_region": tgt_region[p_tgt],
        "source_region": src_region[p_src],
    }

    app = FaceAnalysis(
        name="buffalo_l",
        root=os.environ["ARC_ROOT"],
        allowed_modules=["recognition", "detection"],
        providers=["CUDAExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    arc = app.models["recognition"]
    centers = np.stack(
        [prototype(arc_features(arc, x)) for x in (src, tgt)]
    )
    ada = AdaFaceTeacher("/workspace/pretrained/adaface").to(DEVICE)
    with torch.no_grad():
        src_embedding = embed(ada, src)
        tgt_embedding = embed(ada, tgt)
        z_src = F.normalize(src_embedding.mean(0, keepdim=True), dim=1)
        z_tgt = F.normalize(tgt_embedding.mean(0, keepdim=True), dim=1)
    torch.save(
        {"source": z_src.cpu(), "target": z_tgt.cpu()}, out / "identity_vectors.pt"
    )
    print(
        "separación fuente/destino:",
        round(float((z_src * z_tgt).sum().item()), 3),
        flush=True,
    )
    dino = DinoTeacher("/workspace/pretrained/dinov2-large", True).to(DEVICE)

    seed_all(SEED)
    generator = Generator(image_size=256, embedding_dim=512).to(DEVICE)
    output_layer = generator.final_conv[1]
    if not isinstance(output_layer, nn.Conv2d):
        raise TypeError("La capa de salida no es una convolución")
    ema = copy.deepcopy(generator).eval().requires_grad_(False)
    discriminator = MultiScaleDiscriminator().to(DEVICE)
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(), lr=8e-5, betas=(0.5, 0.999)
    )
    target_stream = Stream(len(tgt), BATCH)
    source_stream = Stream(len(src), BATCH)
    global_step = 0
    start_time = time.time()
    best = -float("inf")
    best_epoch = 0
    best_kind = "raw"
    best_step = 0
    patience = 0
    history: list[dict] = []
    diagnostics: list[dict] = []
    d_losses: list[float] = []
    d_updates = 0
    print(
        "parámetros generador:",
        round(sum(p.numel() for p in generator.parameters()) / 1e6, 2),
        "M",
        flush=True,
    )

    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16)
    epoch = 0
    for epoch in range(MAX_EPOCHS):
        generator.train()
        discriminator.train()
        metrics: dict[str, float] = {}
        steps = 0
        active = 0
        for _ in range(STEPS_PER_EPOCH):
            ti = target_stream.next()
            si = source_stream.next()
            target_image = tgt[ti].to(DEVICE)
            source_image = src[si].to(DEVICE)
            target_mask = tgt_mask[ti].to(DEVICE)
            source_mask = src_mask[si].to(DEVICE)
            target_region = tgt_region[ti].to(DEVICE)
            source_region = src_region[si].to(DEVICE)
            (
                target_image,
                source_image,
                target_mask,
                source_mask,
                target_region,
                source_region,
            ) = make_flip(
                target_image,
                source_image,
                target_mask,
                source_mask,
                target_region,
                source_region,
            )
            flip = bool(global_step % 2 == 0)
            with amp:
                fake_f = generator(target_image, z_src.expand(len(ti), -1))
                fake_r = generator(source_image, z_tgt.expand(len(si), -1))
            discriminator.train().requires_grad_(True)
            optimizer_d.zero_grad(set_to_none=True)
            center = (slice(None), slice(None), slice(56, 232), slice(40, 216))
            with amp:
                real_s, _ = discriminator(source_image[center])
                fake_s, _ = discriminator(fake_f.detach()[:, :, 56:232, 40:216])
                real_t, _ = discriminator(target_image[center])
                fake_t, _ = discriminator(fake_r.detach()[:, :, 56:232, 40:216])
                loss_d = 0.5 * (
                    hinge_discriminator_loss(real_s, fake_s)
                    + hinge_discriminator_loss(real_t, fake_t)
                )
            d_losses.append(float(loss_d.detach()))
            grad_d = 0.0
            if train_d(global_step):
                loss_d.backward()
                grad_d = float(
                    nn.utils.clip_grad_norm_(
                        discriminator.parameters(), 2.0, error_if_nonfinite=True
                    )
                )
                optimizer_d.step()
                d_updates += 1

            optimizer_g.zero_grad(set_to_none=True)
            discriminator.eval().requires_grad_(False)
            with amp:
                logits_f, _ = discriminator(fake_f[:, :, 56:232, 40:216])
                logits_r, _ = discriminator(fake_r[:, :, 56:232, 40:216])
            fake_f32 = fake_f.float()
            fake_r32 = fake_r.float()
            parts: dict[str, Tensor] = {}
            parts["adv"] = 0.5 * (
                hinge_generator_loss(logits_f) + hinge_generator_loss(logits_r)
            ) * min(1.0, max(0.0, (global_step - 80) / 120))

            losses: dict[str, list[Tensor]] = {
                "l1": [],
                "ssim": [],
                "color": [],
                "lowfreq": [],
                "id": [],
            }
            for fake, real, mask, region, identity in (
                (fake_f32, target_image, target_mask, target_region, z_src),
                (fake_r32, source_image, source_mask, source_region, z_tgt),
            ):
                bg = 1 - mask
                losses["l1"].append(masked_mean((fake - real).abs(), bg))
                losses["ssim"].append(
                    masked_mean(
                        1 - stft_ssim_map(fake, real),
                        1 - F.max_pool2d(mask, 7, 1, 3),
                    )
                )
                losses["color"].append(
                    masked_mean(
                        F.smooth_l1_loss(
                            chroma(fake), chroma(real), beta=0.035, reduction="none"
                        ),
                        bg,
                    )
                )
                losses["lowfreq"].append(
                    masked_mean(
                        F.avg_pool2d(fake - real, 16).abs(),
                        F.avg_pool2d(mask, 16),
                    )
                )
                cosine = (identity_embedding(ada, fake, flip) * identity).sum(1)
                losses["id"].append((1 - cosine).mean())
            for key, values in losses.items():
                parts[key] = 0.5 * (values[0] + values[1])

            half = len(ti) // 2
            real_self = torch.cat([source_image[:half], target_image[half:]])
            ids_self = torch.cat(
                [z_src.expand(half, -1), z_tgt.expand(len(ti) - half, -1)]
            )
            with amp:
                self_face = generator(real_self, ids_self).float()
            parts["self"] = F.l1_loss(self_face, real_self) + 0.2 * (
                1 - stft_ssim_map(self_face, real_self).mean()
            )
            if global_step % 4 == 0:
                with torch.no_grad():
                    grams_source = dino(source_image[:2])
                    grams_target = dino(target_image[:2])
                    grams = dino(torch.cat([fake_f32[:2], fake_r32[:2]]))
                parts["dino"] = 0.5 * (
                    gram_loss([g[:2] for g in grams], grams_target)
                    + gram_loss([g[2:] for g in grams], grams_source)
                )
                active += 1
            terms = {k: v * weights[k] for k, v in parts.items()}
            expr_f = expression_loss(fake_f32, target_image, target_region)
            expr_r = expression_loss(fake_r32, source_image, source_region)
            expr = 0.5 * (expr_f + expr_r)
            coeff = calibrate_expression(terms["id"], expr, output_layer.weight)
            terms["expression"] = expr * coeff
            loss_g = torch.stack(list(terms.values())).sum()
            if global_step % 5 == 0:
                r = torch.cat(
                    [x.detach().flatten() for x in (*real_s, *real_t)]
                )
                f = torch.cat(
                    [x.detach().flatten() for x in (*fake_s, *fake_t)]
                )
                stats = {
                    "expression_weight": coeff,
                    "expression": float(expr.detach()),
                    "d/updates": d_updates,
                    "d/real_logit": float(r.mean()),
                    "d/fake_logit": float(f.mean()),
                    "d/hinge_active": float(torch.cat([r < 1, f > -1]).float().mean()),
                    "d/grad": float(grad_d),
                    "d/loss": float(loss_d.detach()),
                }
                if global_step % 20 == 0:
                    stats.update(diagnose(terms, output_layer.weight))
                for key, value in stats.items():
                    writer.add_scalar(key, value, global_step)
                diagnostics.append({"step": global_step, **stats})
            loss_g.backward()
            nn.utils.clip_grad_norm_(
                generator.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer_g.step()
            update_ema(ema, generator, global_step)

            log_values = {"d": float(loss_d.detach()), "g": float(loss_g.detach()), **{
                k: float(v.detach()) for k, v in parts.items()
            }}
            for key, value in log_values.items():
                metrics[key] = metrics.get(key, 0.0) + value
                if global_step % 5 == 0:
                    writer.add_scalar("train/" + key, value, global_step)
            steps += 1
            if global_step % 50 == 0:
                save_grid(
                    out / "steps" / f"step_{global_step:06d}.jpg",
                    [
                        [target_image[0], target_image[1]],
                        [fake_f32[0].detach(), fake_f32[1].detach()],
                    ],
                )
            global_step += 1

        results = {}
        previews = {}
        for kind, model in (("raw", generator), ("ema", ema)):
            result, preview = monitor(
                model, ada, arc, centers, probe, z_src, z_tgt
            )
            results[kind] = result
            previews[kind] = preview
            for key, value in result.items():
                writer.add_scalar(f"monitor_{kind}/{key}", value, epoch)
        winner = max(results, key=lambda name: results[name]["score"])
        score = results[winner]["score"]
        preview = previews[winner]
        save_grid(
            out / "epochs" / f"epoch_{epoch:03d}.jpg",
            [
                [probe["target_images"][i].to(DEVICE) for i in range(4)],
                [preview[i] for i in range(4)],
            ],
        )
        average = averages(metrics, steps, active)
        history.append(
            {
                "epoch": epoch + 1,
                "step": global_step,
                "dino_steps": active,
                "train": average,
                "monitor": results,
            }
        )
        print(
            "F",
            epoch + 1,
            global_step,
            winner,
            round(score, 5),
            round(results["raw"]["score"], 5),
            round(results["ema"]["score"], 5),
            round(time.time() - start_time, 1),
            flush=True,
        )
        writer.flush()
        state = {
            "epoch": epoch,
            "step": global_step,
            "generator": generator.state_dict(),
            "stage": "F",
            "kind": "raw",
            "discriminator": discriminator.state_dict(),
            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": optimizer_d.state_dict(),
            "identity": {"source": z_src.cpu(), "target": z_tgt.cpu()},
            "architecture": {
                "generator": "architecture22.Generator",
                "embedding_dim": 512,
                "image_size": 256,
            },
            "teacher": {
                "identity": "AdaFace ViT-Base KPRPE",
                "perceptual": "DINOv2 ViT-L/14",
            },
        }
        state["ema"] = ema.state_dict()
        torch.save(state, out / "checkpoints/latest.pt")
        improved = score > best + MIN_DELTA
        if improved:
            best = score
            best_epoch = epoch + 1
            best_kind = winner
            best_step = global_step
            patience = 0
            torch.save(
                {
                    "generator": (
                        generator.state_dict()
                        if winner == "raw"
                        else ema.state_dict()
                    ),
                    "kind": winner,
                    "identity": state["identity"],
                    "stage": "F",
                    "step": global_step,
                    "epoch": epoch,
                    "score": float(score),
                },
                out / "checkpoints/best.pt",
            )
        else:
            patience += 1
        (out / "metrics.json").write_text(
            json.dumps(
                {
                    "stage": "F",
                    "epochs_run": epoch + 1,
                    "steps": global_step,
                    "best_epoch": best_epoch,
                    "best_kind": best_kind,
                    "best_step": best_step,
                    "best_score": best,
                    "weights": weights,
                    "expression_ratio": EXPR_RATIO,
                    "history": history,
                    "diagnostics": diagnostics,
                    "d_loss_all": d_losses,
                    "d_updates": d_updates,
                    "d_low_steps": [
                        i for i, value in enumerate(d_losses) if value < 0.25
                    ],
                    "seed": SEED,
                    "dataset": {"source": len(src), "target": len(tgt)},
                    "directions": ["target_to_source", "source_to_target"],
                    "max_epochs": MAX_EPOCHS,
                    "min_epochs": MIN_EPOCHS,
                    "patience": PATIENCE,
                    "elapsed_seconds": time.time() - start_time,
                    "selection_scope": "fixed training probe (not held-out)",
                },
                indent=2,
                allow_nan=False,
            )
        )
        if should_stop(epoch + 1, patience):
            print("parada temprana", patience, flush=True)
            break
    writer.close()
    path = out / "checkpoints/best.pt"
    chosen = torch.load(path, map_location="cpu", weights_only=True)
    if (
        chosen["score"] != best
        or chosen["epoch"] + 1 != best_epoch
        or chosen["kind"] != best_kind
        or chosen["step"] != best_step
        or d_updates != max(0, global_step - 65)
    ):
        raise ValueError("La selección final no coincide con el historial")
    with (OUT / "selection.json").open("x") as stream:
        json.dump(
            {
                "stage": "F",
                "score": best,
                "epoch": best_epoch,
                "kind": best_kind,
                "step": best_step,
                "sha256": digest(path),
                "epochs_run": epoch + 1,
                "steps": global_step,
                "early_stopped": patience >= PATIENCE,
                "expression_ratio": EXPR_RATIO,
            },
            stream,
            indent=2,
        )
    print("entrenamiento final terminado", flush=True)


if __name__ == "__main__":
    main()
