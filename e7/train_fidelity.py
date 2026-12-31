"""E7: ajuste fino de fidelidad con LR bajo y énfasis en la dirección 1→2."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time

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
from runtime_paths import (
    ARC_ROOT,
    PRETRAINED,
    ROOT,
    add_path_arguments,
    configure_train_joint,
)
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from train_e4 import (
    AdaFaceTeacher,
    DinoTeacher,
    arc_features,
    chroma,
    diagnose,
    embed,
    expression_loss,
    gram_loss,
    identity_embedding,
    masked_mean,
    save_grid,
    seed_all,
)
from train_joint import (
    Stream,
    calibrate_expression,
    load_arrays,
    make_flip,
    monitor,
    probe_indices,
)

OUT = ROOT / "version7"
INIT_BEST = ROOT / "version5/model/checkpoints/best.pt"
INIT_LATEST = ROOT / "version5/model/checkpoints/latest.pt"
E5_METRICS = ROOT / "version5/model/metrics.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 20261231
BATCH = 8
STEPS_PER_EPOCH = 69
MAX_EPOCHS = 24
MIN_EPOCHS = 10
PATIENCE = 6
MIN_DELTA = 1e-5
EXPR_RATIO = 0.20
FW = 0.70
RV = 0.30
PROBE = 52
BASE_LR_G = 4.0e-5
BASE_LR_D = 4.0e-5
MIN_LR_FACTOR = 0.075


def combined_score(result: dict[str, float], fw: float = FW) -> float:
    forward = result["forward_source"] - 0.5 * (
        result["forward_target"] + result["self_forward"] + result["background_forward"]
    )
    reverse = result["reverse_target"] - 0.5 * (
        result["reverse_source"] + result["self_reverse"] + result["background_reverse"]
    )
    return fw * forward + (1 - fw) * reverse


def lr_factor(step: int, total: int) -> float:
    progress = min(1.0, max(0.0, step / max(1, total)))
    return MIN_LR_FACTOR + (1 - MIN_LR_FACTOR) * 0.5 * (1 + math.cos(math.pi * progress))


def should_stop(epoch: int, patience: int) -> bool:
    return epoch >= MIN_EPOCHS and patience >= PATIENCE


def ema_step(ema: nn.Module, gen: nn.Module, base: int, step: int) -> None:
    with torch.no_grad():
        decay = min(0.999, (1 + base + step) / (10 + base + step))
        for a, b in zip(ema.parameters(), gen.parameters(), strict=True):
            a.lerp_(b, 1 - decay)
        for a, b in zip(ema.buffers(), gen.buffers(), strict=True):
            a.copy_(b)


def weights_for_fidelity() -> dict[str, float]:
    weights = json.loads((ROOT / "controlled/weights.json").read_text())
    expected = {"l1", "ssim", "color", "adv", "id", "self", "dino", "lowfreq"}
    if set(weights) != expected or not all(0 < n <= 12 for n in weights.values()):
        raise ValueError("Pesos base inválidos")
    weights = {k: float(v) for k, v in weights.items()}
    weights["id"] = 3.6
    weights["dino"] = 2.25
    return weights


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
    weights = weights_for_fidelity()
    e5_metrics = json.loads(E5_METRICS.read_text())
    e5_probe = e5_metrics["history"][e5_metrics["best_epoch"] - 1]["monitor"][
        e5_metrics["best_kind"]
    ]
    e5_score = float(e5_probe["score"])
    e5_combined = combined_score(e5_probe)
    arrays = load_arrays()
    src = arrays["source_images"]
    tgt = arrays["target_images"]
    src_mask = arrays["source_masks"]
    tgt_mask = arrays["target_masks"]
    src_region = arrays["source_regions"]
    tgt_region = arrays["target_regions"]
    print(
        "fidelidad E7:", len(src), len(tgt), "E5 weighted", round(e5_combined, 6),
        "epochs", MAX_EPOCHS, "fw", FW, "lr", BASE_LR_G, flush=True,
    )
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
        root=str(ARC_ROOT),
        allowed_modules=["recognition", "detection"],
        providers=["CUDAExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    arc = app.models["recognition"]
    centers = np.stack([prototype(arc_features(arc, x)) for x in (src, tgt)])
    ada = AdaFaceTeacher(str(PRETRAINED / "adaface")).to(DEVICE)
    with torch.no_grad():
        src_embedding = embed(ada, src)
        tgt_embedding = embed(ada, tgt)
        z_src = F.normalize(src_embedding.mean(0, keepdim=True), dim=1)
        z_tgt = F.normalize(tgt_embedding.mean(0, keepdim=True), dim=1)
    torch.save(
        {"source": z_src.cpu(), "target": z_tgt.cpu()}, out / "identity_vectors.pt"
    )
    dino = DinoTeacher(str(PRETRAINED / "dinov2-large"), True).to(DEVICE)

    seed_all(SEED)
    generator = Generator(image_size=256, embedding_dim=512).to(DEVICE)
    output_layer = generator.final_conv[1]
    if not isinstance(output_layer, nn.Conv2d):
        raise TypeError("La capa de salida no es una convolución")
    best_state = torch.load(INIT_BEST, map_location="cpu", weights_only=True)
    if best_state.get("kind") != "ema":
        raise ValueError("E5 base debe ser EMA")
    generator.load_state_dict(best_state["generator"])
    ema = copy.deepcopy(generator).eval().requires_grad_(False)
    discriminator = MultiScaleDiscriminator().to(DEVICE)
    latest = torch.load(INIT_LATEST, map_location="cpu", weights_only=True)
    discriminator.load_state_dict(latest["discriminator"])
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(), lr=BASE_LR_D, betas=(0.5, 0.999)
    )
    optimizer_d.load_state_dict(latest["optimizer_d"])
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=BASE_LR_G, betas=(0.5, 0.999))
    total_steps = MAX_EPOCHS * STEPS_PER_EPOCH
    target_stream = Stream(len(tgt), BATCH)
    source_stream = Stream(len(src), BATCH)
    global_step = 0
    base_step = int(best_state["step"])
    start_time = time.time()
    best_e7 = -float("inf")
    best_epoch = 0
    best_kind = "raw"
    best_step = 0
    patience = 0
    epoch = 0
    history: list[dict] = []
    diagnostics: list[dict] = []
    d_losses: list[float] = []
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16)
    for epoch in range(MAX_EPOCHS):
        generator.train()
        discriminator.train()
        metrics: dict[str, float] = {}
        steps = 0
        active = 0
        for _ in range(STEPS_PER_EPOCH):
            factor = lr_factor(global_step, total_steps)
            for group in optimizer_g.param_groups:
                group["lr"] = BASE_LR_G * factor
            for group in optimizer_d.param_groups:
                group["lr"] = BASE_LR_D * factor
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
            loss_d.backward()
            grad_d = float(
                nn.utils.clip_grad_norm_(
                    discriminator.parameters(), 2.0, error_if_nonfinite=True
                )
            )
            optimizer_d.step()

            optimizer_g.zero_grad(set_to_none=True)
            discriminator.eval().requires_grad_(False)
            with amp:
                logits_f, _ = discriminator(fake_f[:, :, 56:232, 40:216])
                logits_r, _ = discriminator(fake_r[:, :, 56:232, 40:216])
            fake_f32 = fake_f.float()
            fake_r32 = fake_r.float()
            parts: dict[str, Tensor] = {}
            parts["adv"] = (
                FW * hinge_generator_loss(logits_f)
                + RV * hinge_generator_loss(logits_r)
            )
            direction_losses: dict[str, dict[str, Tensor]] = {"f": {}, "r": {}}
            for side, fake, real, mask, identity in (
                ("f", fake_f32, target_image, target_mask, z_src),
                ("r", fake_r32, source_image, source_mask, z_tgt),
            ):
                bg = 1 - mask
                values = direction_losses[side]
                values["l1"] = masked_mean((fake - real).abs(), bg)
                values["ssim"] = masked_mean(
                    1 - stft_ssim_map(fake, real),
                    1 - F.max_pool2d(mask, 7, 1, 3),
                )
                values["color"] = masked_mean(
                    F.smooth_l1_loss(
                        chroma(fake), chroma(real), beta=0.035, reduction="none"
                    ),
                    bg,
                )
                values["lowfreq"] = masked_mean(
                    F.avg_pool2d(fake - real, 16).abs(), F.avg_pool2d(mask, 16)
                )
                cosine = (identity_embedding(ada, fake, flip) * identity).sum(1)
                values["id"] = (1 - cosine).mean()
            for key in ("l1", "ssim", "color", "lowfreq", "id"):
                parts[key] = FW * direction_losses["f"][key] + RV * direction_losses["r"][key]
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
                parts["dino"] = FW * gram_loss(
                    [g[:2] for g in grams], grams_target
                ) + RV * gram_loss([g[2:] for g in grams], grams_source)
                active += 1
            terms = {k: v * weights[k] for k, v in parts.items()}
            expr_f = expression_loss(fake_f32, target_image, target_region)
            expr_r = expression_loss(fake_r32, source_image, source_region)
            expr = FW * expr_f + RV * expr_r
            coeff = calibrate_expression(
                terms["id"], expr, output_layer.weight, EXPR_RATIO
            )
            terms["expression"] = expr * coeff
            loss_g = torch.stack(list(terms.values())).sum()
            if global_step % 5 == 0:
                r = torch.cat([x.detach().flatten() for x in (*real_s, *real_t)])
                f = torch.cat([x.detach().flatten() for x in (*fake_s, *fake_t)])
                stats = {
                    "expression_weight": coeff,
                    "expression": float(expr.detach()),
                    "lr_g": optimizer_g.param_groups[0]["lr"],
                    "d/updates": global_step + 1,
                    "d/real_logit": float(r.mean()),
                    "d/fake_logit": float(f.mean()),
                    "d/hinge_active": float(torch.cat([r < 1, f > -1]).float().mean()),
                    "d/grad": grad_d,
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
            ema_step(ema, generator, base_step, global_step)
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
        combined = {}
        for kind, model in (("raw", generator), ("ema", ema)):
            result, preview = monitor(
                model, ada, arc, centers, probe, z_src, z_tgt
            )
            results[kind] = result
            previews[kind] = preview
            combined[kind] = combined_score(result)
            for key, value in result.items():
                writer.add_scalar(f"monitor_{kind}/{key}", value, epoch)
            writer.add_scalar(f"monitor_{kind}/combined", combined[kind], epoch)
        winner = max(combined, key=combined.__getitem__)
        score = combined[winner]
        preview = previews[winner]
        save_grid(
            out / "epochs" / f"epoch_{epoch:03d}.jpg",
            [
                [probe["target_images"][i].to(DEVICE) for i in range(4)],
                [preview[i] for i in range(4)],
            ],
        )
        history.append(
            {
                "epoch": epoch + 1,
                "step": global_step,
                "dino_steps": active,
                "train": {k: v / steps for k, v in metrics.items()},
                "monitor": results,
                "combined": combined,
            }
        )
        print(
            "H",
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
            "stage": "H",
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
        improved = score > best_e7 + MIN_DELTA
        if improved:
            best_e7 = score
            best_epoch = epoch + 1
            best_kind = winner
            best_step = global_step
            patience = 0
            torch.save(
                {
                    "generator": (
                        generator.state_dict() if winner == "raw" else ema.state_dict()
                    ),
                    "kind": winner,
                    "identity": state["identity"],
                    "stage": "H",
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
                    "stage": "H",
                    "epochs_run": epoch + 1,
                    "steps": global_step,
                    "best_epoch": best_epoch,
                    "best_kind": best_kind,
                    "best_step": best_step,
                    "best_score": best_e7,
                    "best_average_score": results[best_kind]["score"] if best_epoch else None,
                    "e5_score": e5_score,
                    "e5_weighted_score": e5_combined,
                    "improved_over_e5": best_e7 > e5_combined + MIN_DELTA,
                    "direction_weights": {"forward": FW, "reverse": RV},
                    "weights": weights,
                    "expression_ratio": EXPR_RATIO,
                    "history": history,
                    "diagnostics": diagnostics,
                    "d_loss_all": d_losses,
                    "d_updates": global_step,
                    "d_low_steps": [
                        i for i, value in enumerate(d_losses) if value < 0.25
                    ],
                    "seed": SEED,
                    "dataset": {"source": len(src), "target": len(tgt)},
                    "directions": ["target_to_source", "source_to_target"],
                    "warm_start": {
                        "path": str(INIT_BEST),
                        "sha256": digest(INIT_BEST),
                        "epoch": best_state["epoch"] + 1,
                        "step": best_state["step"],
                        "kind": best_state["kind"],
                        "score": float(best_state["score"]),
                    },
                    "lr_schedule": {"base_g": BASE_LR_G, "base_d": BASE_LR_D,
                                    "min_factor": MIN_LR_FACTOR, "cosine": True},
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
        chosen["score"] != best_e7
        or chosen["epoch"] + 1 != best_epoch
        or chosen["kind"] != best_kind
        or chosen["step"] != best_step
        or global_step != max(0, (epoch + 1) * STEPS_PER_EPOCH)
    ):
        raise ValueError("La selección final no coincide con el historial")
    with (OUT / "selection.json").open("x") as stream:
        json.dump(
            {
                "stage": "H",
                "score": best_e7,
                "average_score": float(
                    history[best_epoch - 1]["monitor"][best_kind]["score"]
                ),
                "epoch": best_epoch,
                "kind": best_kind,
                "step": best_step,
                "sha256": digest(path),
                "e5_weighted_score": e5_combined,
                "e5_average_score": e5_score,
                "improved_over_e5": best_e7 > e5_combined + MIN_DELTA,
                "epochs_run": epoch + 1,
                "steps": global_step,
                "early_stopped": patience >= PATIENCE,
                "expression_ratio": EXPR_RATIO,
                "direction_weights": {"forward": FW, "reverse": RV},
                "weights": weights,
            },
            stream,
            indent=2,
        )
    print("fidelidad terminada", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.parse_args()
    configure_train_joint()
    main()
