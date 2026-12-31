"""E8: especialista dirección 1→2 (destino→origen) con todo el material."""

from __future__ import annotations

import argparse
import copy
import json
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
    augment,
    chroma,
    diagnose,
    embed,
    expression_loss,
    gram_loss,
    identity_embedding,
    masked_mean,
    ramp,
    save_grid,
    seed_all,
    train_d,
    update_ema,
)
from train_joint import (
    Stream,
    calibrate_expression,
    load_arrays,
    monitor,
    probe_indices,
)

OUT = ROOT / "version8"
E5_METRICS = ROOT / "version5/model/metrics.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 20261231
BATCH = 8
STEPS_PER_EPOCH = 69
MAX_EPOCHS = 24
MIN_EPOCHS = 8
PATIENCE = 6
MIN_DELTA = 1e-5
EXPR_RATIO = 0.20
PROBE = 52


def forward_score(result: dict[str, float]) -> float:
    return result["forward_source"] - 0.5 * (
        result["forward_target"] + result["self_forward"] + result["background_forward"]
    )


def should_stop(epoch: int, patience: int) -> bool:
    return epoch >= MIN_EPOCHS and patience >= PATIENCE


def weights_for_forward() -> dict[str, float]:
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
    weights = weights_for_forward()
    e5_metrics = json.loads(E5_METRICS.read_text())
    e5_best = e5_metrics["history"][e5_metrics["best_epoch"] - 1]["monitor"][
        e5_metrics["best_kind"]
    ]
    e5_forward_best = forward_score(e5_best)
    arrays = load_arrays()
    src = arrays["source_images"]
    tgt = arrays["target_images"]
    src_mask = arrays["source_masks"]
    tgt_mask = arrays["target_masks"]
    tgt_region = arrays["target_regions"]
    src_region = arrays["source_regions"]
    print(
        "especialista 1→2:", len(tgt), "destino", len(src), "origen",
        "E5 forward base", round(e5_forward_best, 6), flush=True,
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
    epoch = 0
    history: list[dict] = []
    diagnostics: list[dict] = []
    d_losses: list[float] = []
    d_updates = 0
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16)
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
            target_region = tgt_region[ti].to(DEVICE)
            flip = bool(global_step % 2 == 0)
            target_image, source_image, target_mask = augment(
                target_image, source_image, target_mask, flip
            )
            with amp:
                fake = generator(target_image, z_src.expand(len(ti), -1))
            discriminator.train().requires_grad_(True)
            optimizer_d.zero_grad(set_to_none=True)
            center = (slice(None), slice(None), slice(56, 232), slice(40, 216))
            with amp:
                real_d, _ = discriminator(source_image[center])
                fake_d, _ = discriminator(fake.detach()[:, :, 56:232, 40:216])
                loss_d = hinge_discriminator_loss(real_d, fake_d)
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
                logits, _ = discriminator(fake[:, :, 56:232, 40:216])
            fake32 = fake.float()
            parts: dict[str, Tensor] = {}
            parts["adv"] = hinge_generator_loss(logits) * ramp(global_step)
            bg = 1 - target_mask
            parts["l1"] = masked_mean((fake32 - target_image).abs(), bg)
            parts["ssim"] = masked_mean(
                1 - stft_ssim_map(fake32, target_image),
                1 - F.max_pool2d(target_mask, 7, 1, 3),
            )
            parts["color"] = masked_mean(
                F.smooth_l1_loss(
                    chroma(fake32), chroma(target_image), beta=0.035, reduction="none"
                ),
                bg,
            )
            parts["lowfreq"] = masked_mean(
                F.avg_pool2d(fake32 - target_image, 16).abs(),
                F.avg_pool2d(target_mask, 16),
            )
            cosine = (identity_embedding(ada, fake32, flip) * z_src).sum(1)
            parts["id"] = (1 - cosine).mean()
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
                    structure = dino(target_image[:4])
                parts["dino"] = gram_loss(dino(fake32[:4]), structure)
                active += 1
            terms = {k: v * weights[k] for k, v in parts.items()}
            expr = expression_loss(
                fake32, target_image, target_region.flip(3) if flip else target_region
            )
            coeff = calibrate_expression(
                terms["id"], expr, output_layer.weight, EXPR_RATIO
            )
            terms["expression"] = expr * coeff
            loss_g = torch.stack(list(terms.values())).sum()
            if global_step % 5 == 0:
                r = torch.cat([x.detach().flatten() for x in real_d])
                f = torch.cat([x.detach().flatten() for x in fake_d])
                stats = {
                    "expression_weight": coeff,
                    "expression": float(expr.detach()),
                    "d/updates": d_updates,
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
                        [fake32[0].detach(), fake32[1].detach()],
                    ],
                )
            global_step += 1

        results = {}
        previews = {}
        scores = {}
        for kind, model in (("raw", generator), ("ema", ema)):
            result, preview = monitor(
                model, ada, arc, centers, probe, z_src, z_tgt
            )
            results[kind] = result
            previews[kind] = preview
            scores[kind] = forward_score(result)
            for key, value in result.items():
                writer.add_scalar(f"monitor_{kind}/{key}", value, epoch)
            writer.add_scalar(f"monitor_{kind}/forward_score", scores[kind], epoch)
        winner = max(scores, key=scores.__getitem__)
        score = scores[winner]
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
                "forward_score": scores,
            }
        )
        print(
            "S",
            epoch + 1,
            global_step,
            winner,
            round(score, 5),
            round(results["raw"]["score"], 5),
            round(results["ema"]["score"], 5),
            round(results["ema"]["forward_margin"], 4),
            round(results["ema"]["expression_forward"], 4),
            round(time.time() - start_time, 1),
            flush=True,
        )
        writer.flush()
        state = {
            "epoch": epoch,
            "step": global_step,
            "generator": generator.state_dict(),
            "stage": "S",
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
                        generator.state_dict() if winner == "raw" else ema.state_dict()
                    ),
                    "kind": winner,
                    "identity": state["identity"],
                    "stage": "S",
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
                    "stage": "S",
                    "direction": "target_to_source",
                    "epochs_run": epoch + 1,
                    "steps": global_step,
                    "best_epoch": best_epoch,
                    "best_kind": best_kind,
                    "best_step": best_step,
                    "best_forward_score": best,
                    "e5_forward_score": e5_forward_best,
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
                    "max_epochs": MAX_EPOCHS,
                    "min_epochs": MIN_EPOCHS,
                    "patience": PATIENCE,
                    "elapsed_seconds": time.time() - start_time,
                    "selection_scope": "fixed training probe (not held-out); forward score",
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
                "stage": "S",
                "direction": "target_to_source",
                "score": best,
                "epoch": best_epoch,
                "kind": best_kind,
                "step": best_step,
                "sha256": digest(path),
                "e5_forward_score": e5_forward_best,
                "improved_over_e5_forward": best > e5_forward_best + MIN_DELTA,
                "epochs_run": epoch + 1,
                "steps": global_step,
                "early_stopped": patience >= PATIENCE,
                "expression_ratio": EXPR_RATIO,
                "weights": weights,
            },
            stream,
            indent=2,
        )
    print("especialista terminado", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.parse_args()
    configure_train_joint()
    main()
