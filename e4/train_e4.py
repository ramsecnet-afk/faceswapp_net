"""Entrena una red de intercambio facial propia en PyTorch.

El generador y el discriminador se inicializan al azar. AdaFace y DINOv2 se usan
congelados como profesores de identidad y percepción, respectivamente. No se
descarga ni se usa un modelo de faceswap preentrenado.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

ROOT = Path("/workspace/custom_swap")
from hybrid_faceswap import (
    Generator,
    MultiScaleDiscriminator,
    feature_matching_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
    stft_ssim,
    stft_ssim_map,
)
from insightface.app import FaceAnalysis
from review_video import candidate, digest, normalize, prototype

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AdaFaceTeacher(nn.Module):
    keypoints: Tensor

    def __init__(self, root: str, aligned: bool = True) -> None:
        super().__init__()
        self.aligned = aligned
        old = os.getcwd()
        os.chdir(root)
        sys.path.insert(0, root)
        from models import get_model
        from omegaconf import OmegaConf

        config = OmegaConf.create(
            yaml.safe_load(Path("pretrained_model/model.yaml").read_text())
        )
        model = get_model(config)
        model.load_state_dict_from_path("pretrained_model/model.pt")
        os.chdir(old)
        self.model = model.to(DEVICE).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        kp = (
            torch.tensor(
                [
                    [38.2946, 51.6963],
                    [73.5318, 51.5014],
                    [56.0252, 71.7366],
                    [41.5493, 92.3655],
                    [70.7299, 92.2041],
                ]
            )
            / 112.0
        )
        self.register_buffer("keypoints", kp)

    def forward(self, images: Tensor, points: Tensor | None = None) -> Tensor:
        if self.aligned and images.shape[-2:] == (256, 256):
            images = canonical(images)
        x = F.interpolate(
            images,
            size=(112, 112),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        kp = (
            self.keypoints.unsqueeze(0).expand(x.shape[0], -1, -1)
            if points is None
            else points
        )
        return F.normalize(self.model(x, kp), dim=1)


class DinoTeacher(nn.Module):
    mean: Tensor
    std: Tensor

    def __init__(self, path: str, early: bool = False) -> None:
        super().__init__()
        from transformers import AutoModel

        self.model = (
            AutoModel.from_pretrained(path, local_files_only=True).to(DEVICE).eval()
        )
        self.layers = (5, 9) if early else (9, 17, 23)
        self.start = 1 + int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, images: Tensor) -> list[Tensor]:
        x = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False)
        x = ((x + 1) / 2 - self.mean) / self.std
        output = self.model(pixel_values=x, output_hidden_states=True)
        grams = []
        for layer in self.layers:
            tokens = output.hidden_states[layer][:, self.start :, :]
            if tokens.shape[1] != 256:
                raise ValueError("DINO: se esperaban 16 × 16 parches")
            tokens = F.normalize(tokens, dim=-1)
            grams.append(torch.bmm(tokens, tokens.transpose(1, 2)))
        return grams


def gram_loss(grams: list[Tensor], target_grams: list[Tensor]) -> Tensor:
    losses = [
        F.l1_loss(gram, ref) for gram, ref in zip(grams, target_grams, strict=True)
    ]
    return torch.stack(losses).mean()


def load_folder(folder: Path, indices: range) -> Tensor:
    paths = sorted(folder.glob("*.jpg"))[indices.start : indices.stop]
    images = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Recorte ilegible: {path.name}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        images.append(torch.from_numpy(image).permute(2, 0, 1).float() / 127.5 - 1)
    tensor = torch.stack(images)
    return tensor


def split_tensors(tensor: Tensor, fraction: float = 0.1) -> tuple[Tensor, Tensor]:
    n = max(1, int(len(tensor) * fraction))
    # Los índices se asignan en orden de extracción. Omitir ocho recortes vecinos.
    if len(tensor) <= n + 8:
        raise ValueError("Faltan ejemplos para separar los bloques temporales")
    return tensor[: -n - 8], tensor[-n:]


def critic_loss(critic: nn.Module, real: Tensor, fake: Tensor) -> Tensor:
    real_logits, _ = critic(real)
    fake_logits, _ = critic(fake.detach())
    return hinge_discriminator_loss(real_logits, fake_logits)


def is_better(similarity: float, error: float, previous: float) -> bool:
    return similarity - 0.1 * error > previous


def embed(teacher: nn.Module, data: Tensor) -> Tensor:
    return torch.cat([teacher(chunk.to(DEVICE)) for chunk in data.split(16)])


def chroma(image: Tensor) -> Tensor:
    return image - image.mean(1, keepdim=True)


def identity_view(image: Tensor) -> Tensor:
    """Cambiar muestreo, posición y color para dificultar atajos de identidad."""
    size = random.choice((80, 96, 128, 160))
    pad = F.pad(image, (5, 5, 5, 5), mode="reflect")
    y, x = random.randrange(11), random.randrange(11)
    view = pad[:, :, y : y + 256, x : x + 256]
    if random.random() < 0.4:
        view = view.mean(1, keepdim=True).expand_as(view)
    return F.interpolate(view, size=(size, size), mode="bilinear", antialias=True)


def batch_indices(n: int, batch_size: int) -> list[Tensor]:
    order = torch.randperm(n)
    return [order[i : i + batch_size] for i in range(0, n - batch_size + 1, batch_size)]


def to_uint8(images: Tensor) -> np.ndarray:
    arr = (
        ((images.detach().clamp(-1, 1) + 1) * 127.5)
        .byte()
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
    return arr[..., ::-1]


def save_grid(path: Path, columns: list[list[Tensor]]) -> None:
    """columns contiene listas de tensores CHW; cada columna es un ejemplo de la misma persona."""
    rows = min(len(col) for col in columns)
    height, width = columns[0][0].shape[-2:]
    canvas = np.zeros((rows * height, len(columns) * width, 3), dtype=np.uint8)
    for col, images in enumerate(columns):
        for row in range(rows):
            canvas[
                row * height : (row + 1) * height, col * width : (col + 1) * width
            ] = to_uint8(images[row].unsqueeze(0))[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def partition(n: int) -> tuple[range, range, range]:
    count = round((n - 32) * 0.15)
    end = n - 32 - 2 * count
    if end < 8 or count < 1:
        raise ValueError("Datos insuficientes para dos márgenes de 16")
    return range(end), range(end + 16, end + 16 + count), range(n - count, n)


def metadata(folder: Path) -> list[dict]:
    (index,) = folder.glob("*.json")
    rows = json.loads(index.read_text())
    if [r["file"] for r in rows] != sorted(p.name for p in folder.glob("*.jpg")):
        raise ValueError("El índice no coincide con los recortes")
    if any(a["time"] >= b["time"] for a, b in pairwise(rows)):
        raise ValueError("Tiempos repetidos o desordenados")
    return rows


def batches(n: int, size: int) -> Iterator[Tensor]:
    pending = torch.empty(0, dtype=torch.long)
    while True:
        pending = torch.cat([pending, torch.randperm(n)])
        while len(pending) >= size:
            yield pending[:size]
            pending = pending[size:]


def canonical(x: Tensor) -> Tensor:
    return x[:, :, :224, 16:240]


def translate(crop: Tensor, kp: Tensor, x: int, y: int) -> tuple[Tensor, Tensor]:
    view = F.pad(crop, (5, 5, 5, 5), mode="reflect")[:, :, y : y + 224, x : x + 224]
    shifted = kp + kp.new_tensor([5 - x, 5 - y]) / 224
    return view, shifted.clamp(0, 1).unsqueeze(0).expand(len(crop), -1, -1)


def identity_embedding(ada: AdaFaceTeacher, fake: Tensor, flip: bool) -> Tensor:
    if not ada.aligned:
        return ada(identity_view(fake))
    size = random.choice((80, 96, 128, 160))
    y, x = random.randrange(11), random.randrange(11)
    kp = ada.keypoints
    if flip:
        kp = kp[[1, 0, 2, 4, 3]].clone()
        kp[:, 0] = 1 - kp[:, 0]
    view, points = translate(canonical(fake), kp, x, y)
    if random.random() < 0.4:
        view = view.mean(1, keepdim=True).expand_as(view)
    return ada(
        F.interpolate(view, size=(size, size), mode="bilinear", antialias=True), points
    )


def augment(
    target: Tensor, source: Tensor, mask: Tensor, flip: bool
) -> tuple[Tensor, Tensor, Tensor]:
    if flip:
        return target.flip(3), source.flip(3), mask.flip(3)
    return target, source, mask


def masked_mean(value: Tensor, weight: Tensor) -> Tensor:
    w = weight.expand_as(value)
    area = w.sum((1, 2, 3))
    valid = area > 1e-4
    means = (value * w).sum((1, 2, 3)) / area.clamp_min(1e-4)
    return (means * valid).sum() / valid.sum().clamp_min(1)


def ramp(step: int) -> float:
    return min(1.0, max(0.0, (step - 80) / 120))


def train_d(step: int) -> bool:
    return step >= 65


def expression_loss(fake: Tensor, target: Tensor, region: Tensor) -> Tensor:
    """Sobel vertical de luminancia RGB en ojos, cejas y línea labial."""
    rgb = fake.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
    kernel = fake.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])[None, None] / 8
    diff = ((fake - target.detach()) * rgb).sum(1, keepdim=True)
    return masked_mean(F.conv2d(diff, kernel, padding=1).abs(), region)


def expression_weight(identity: Tensor, expression: Tensor, layer: Tensor) -> float:
    norms = [
        torch.autograd.grad(term, layer, retain_graph=True)[0].detach().norm()
        for term in (identity, expression)
    ]
    return float((0.4 * norms[0] / norms[1].clamp_min(1e-8)).clamp(0, 100))


@torch.no_grad()
def update_ema(ema: nn.Module, gen: nn.Module, step: int) -> None:
    decay = min(0.999, (1 + step) / (10 + step))
    for a, b in zip(ema.parameters(), gen.parameters(), strict=True):
        a.lerp_(b, 1 - decay)
    for a, b in zip(ema.buffers(), gen.buffers(), strict=True):
        a.copy_(b)


def diagnose(terms: dict[str, Tensor], w: Tensor) -> dict[str, float]:
    vectors = {
        k: torch.autograd.grad(v, w, retain_graph=True)[0].detach().flatten()
        for k, v in terms.items()
        if v.requires_grad
    }
    stats = {"grad_norm_w/" + k: float(v.norm()) for k, v in vectors.items()}
    for k, v in vectors.items():
        if k != "id" and stats["grad_norm_w/id"] > 0 and stats["grad_norm_w/" + k] > 0:
            stats["grad_cos/id_vs_" + k] = float(
                F.cosine_similarity(vectors["id"], v, dim=0)
            )
    return stats


def averages(metrics: dict[str, float], steps: int, active: int) -> dict[str, float]:
    return {k: v / (active if k == "dino" else steps) for k, v in metrics.items()}


def arc_features(arc, images: Tensor) -> np.ndarray:
    crops = to_uint8(canonical(images))
    aligned = [cv2.resize(x, (112, 112), interpolation=cv2.INTER_AREA) for x in crops]
    return normalize(
        np.vstack([arc.get_feat(aligned[i : i + 8]) for i in range(0, len(aligned), 8)])
    )


@torch.no_grad()
def validate(
    gen: nn.Module,
    ada: AdaFaceTeacher,
    arc,
    centers: np.ndarray,
    reference: Tensor,
    val: Tensor,
    mask: Tensor,
    zs: Tensor,
    zt: Tensor,
) -> tuple[dict, Tensor]:
    gen.eval()

    def predict(z: Tensor) -> Tensor:
        return torch.cat([gen(x, z.expand(len(x), -1)) for x in val.split(8)])

    fake = predict(zs)
    recon = predict(zt)
    sim = arc_features(arc, fake) @ centers.T
    low = F.interpolate(
        canonical(fake) if ada.aligned else fake, size=(96, 96), mode="area"
    )
    native = float((embed(ada, fake) * reference).sum(1).mean())
    robust = float((embed(ada, low) * reference).sum(1).mean())
    bg = float(masked_mean((fake - val).abs(), 1 - mask))
    own = float(F.l1_loss(recon, val))
    src, tgt = map(float, sim.mean(0))
    return {
        "arc_src": src,
        "arc_tgt": tgt,
        "l1_self": own,
        "l1_bg": bg,
        "ada_native": native,
        "ada_96": robust,
        "samples": len(val),
        "legacy_score": (native if ada.aligned else robust)
        - 0.1 * float(F.l1_loss(fake, val)),
        "score": src - 0.5 * (tgt + own + bg),
    }, fake


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="E4", choices=["E4"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    seed_all(20261231)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = Path(args.out)
    masked = True
    stable = True
    if stable != bool(args.weights):
        parser.error("E4 requiere los mismos pesos de pérdidas que E3")
    weights = {
        "l1": 2.0,
        "ssim": 0.55,
        "color": 6.0,
        "adv": 0.12,
        "id": 2.2,
        "self": 5.0,
        "dino": 1.5,
        **({"lowfreq": 1.0} if masked else {"fm": 0.5}),
    }
    if stable:
        adjusted = json.loads(args.weights.read_text())
        if set(adjusted) != set(weights) or not all(
            0 < n <= 12 for n in adjusted.values()
        ):
            raise ValueError("Pesos E3 inválidos")
        weights = adjusted
    (out / "checkpoints").mkdir(parents=True, exist_ok=False)
    (out / "steps").mkdir(parents=True, exist_ok=True)
    (out / "epochs").mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(out / "tb_logs"))

    data = Path(os.environ["CROP_ROOT"])
    splits = {}
    for name in ("source", "target"):
        rows = metadata(data / name)
        splits[name] = dict(
            zip(("train", "val", "test"), partition(len(rows)), strict=True)
        )

    def load(name: str, block: str) -> Tensor:
        return load_folder(data / name, splits[name][block])

    src_train, src_val = load("source", "train"), load("source", "val")
    tgt_train, tgt_val = load("target", "train"), load("target", "val")
    with np.load(ROOT / "controlled/train_masks.npz") as masks:
        train_masks = torch.from_numpy(masks["train"]).float()[:, None] / 255
        val_masks = torch.from_numpy(masks["val"]).float()[:, None].to(DEVICE) / 255
    if len(train_masks) != len(tgt_train) or len(val_masks) != len(tgt_val):
        raise ValueError("Máscaras y particiones incompatibles")
    with np.load(ROOT / "version4/regions.npz") as audit:
        regions = torch.from_numpy(audit["regions"]).float()[:, None]
        sampling = torch.from_numpy(audit["weights"])
    if len(regions) != len(tgt_train) or len(sampling) != len(src_train):
        raise ValueError("Auditoría incompatible")
    sampled = None
    if sampling.max() > 1:
        sampler = torch.utils.data.WeightedRandomSampler(
            sampling.tolist(), 820 * 8, replacement=True, generator=torch.Generator().manual_seed(20261231)
        )
        sampled = torch.tensor(list(sampler)).reshape(820, 8)
    print(
        "datos:", len(src_train), len(src_val), len(tgt_train), len(tgt_val), flush=True
    )

    app = FaceAnalysis(
        name="buffalo_l",
        root=os.environ["ARC_ROOT"],
        allowed_modules=["recognition", "detection"],
        providers=["CUDAExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    arc = app.models["recognition"]
    centers = np.stack([prototype(arc_features(arc, x)) for x in (src_val, tgt_val)])
    ada = AdaFaceTeacher("/workspace/pretrained/adaface", args.stage != "E0").to(DEVICE)
    with torch.no_grad():
        src_embeddings = embed(ada, src_train)
        tgt_embeddings = embed(ada, tgt_train)
        reference = F.normalize(embed(ada, src_val).mean(0, keepdim=True), dim=1)
    z_src = F.normalize(src_embeddings.mean(0, keepdim=True), dim=1)
    z_tgt = F.normalize(tgt_embeddings.mean(0, keepdim=True), dim=1)
    torch.save(
        {"source": z_src.cpu(), "target": z_tgt.cpu()}, out / "identity_vectors.pt"
    )
    print(
        "AdaFace: embeddings fuente/destino separables:",
        round(float((z_src * z_tgt).sum().item()), 3),
        flush=True,
    )

    dino = DinoTeacher("/workspace/pretrained/dinov2-large", masked).to(DEVICE)

    seed_all(20261231)
    generator = Generator(image_size=256, embedding_dim=512).to(DEVICE)
    output_layer = generator.final_conv[1]
    if not isinstance(output_layer, nn.Conv2d):
        raise TypeError("La capa de diagnóstico no es una convolución")
    ema = copy.deepcopy(generator).eval().requires_grad_(False) if stable else None
    discriminator = MultiScaleDiscriminator().to(DEVICE)
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(), lr=8e-5, betas=(0.5, 0.999)
    )
    order = batches(len(tgt_train), 8)
    global_step = 0
    start_time = time.time()
    best = -float("inf")
    best_epoch = 0
    best_kind = "raw"
    history = []
    diagnostics = []
    d_losses = []
    d_updates = 0
    print(
        "parámetros generador:",
        round(sum(p.numel() for p in generator.parameters()) / 1e6, 2),
        "M",
        flush=True,
    )

    for epoch in range(20):
        generator.train()
        discriminator.train()
        metrics = {"d": 0.0, "g": 0.0, "id": 0.0, "l1": 0.0, "dino": 0.0}
        steps = 0
        active = 0
        for _ in range(41):
            idx = next(order)
            target = tgt_train[idx].to(DEVICE)
            source_idx = torch.randint(len(src_train), (len(idx),))
            if sampled is not None:
                source_idx = sampled[global_step]
            source = src_train[source_idx].to(DEVICE)
            flip = random.random() < 0.5
            target, source, mask = augment(
                target, source, train_masks[idx].to(DEVICE), flip
            )
            fake = generator(target, z_src.expand(len(idx), -1))
            discriminator.train().requires_grad_(True)
            optimizer_d.zero_grad(set_to_none=True)
            # Usar solo el centro para que el fondo no revele el video de origen.
            real_d, _ = discriminator(source[:, :, 56:232, 40:216])
            fake_d, _ = discriminator(fake.detach()[:, :, 56:232, 40:216])
            loss_d = hinge_discriminator_loss(real_d, fake_d)
            d_losses.append(float(loss_d.detach()))
            grad_d = 0.0
            if train_d(global_step):
                loss_d.backward()
                grad_d = float(nn.utils.clip_grad_norm_(
                    discriminator.parameters(), 2.0, error_if_nonfinite=True
                ))
                optimizer_d.step()
                d_updates += 1

            optimizer_g.zero_grad(set_to_none=True)
            discriminator.eval().requires_grad_(False)
            parts = {}
            target_features = []
            if not masked:
                with torch.no_grad():
                    _, target_features = discriminator(target[:, :, 56:232, 40:216])
            fake_logits, fake_features = discriminator(fake[:, :, 56:232, 40:216])
            parts["adv"] = hinge_generator_loss(fake_logits) * (
                ramp(global_step) if stable else 1.0
            )
            if masked:
                bg = 1 - mask
                parts["l1"] = masked_mean((fake - target).abs(), bg)
                # Evitar que ventanas de SSIM centradas fuera incluyan la cara.
                parts["ssim"] = masked_mean(
                    1 - stft_ssim_map(fake, target), 1 - F.max_pool2d(mask, 7, 1, 3)
                )
                parts["color"] = masked_mean(
                    F.smooth_l1_loss(
                        chroma(fake), chroma(target), beta=0.035, reduction="none"
                    ),
                    bg,
                )
                parts["lowfreq"] = masked_mean(
                    F.avg_pool2d(fake - target, 16).abs(), F.avg_pool2d(mask, 16)
                )
            else:
                parts["fm"] = feature_matching_loss(target_features, fake_features)
                parts["l1"] = F.l1_loss(fake, target)
                parts["ssim"] = 1 - stft_ssim(fake, target)
                parts["color"] = F.smooth_l1_loss(
                    chroma(fake), chroma(target), beta=0.035
                )
            cosine = (identity_embedding(ada, fake, flip) * z_src).sum(1)
            parts["id"] = (
                (1 - cosine).mean() if masked else F.relu(0.72 - cosine).mean()
            )
            half = len(idx) // 2
            real = torch.cat([source[:half], target[half:]])
            ids = torch.cat([z_src.expand(half, -1), z_tgt.expand(len(idx) - half, -1)])
            self_face = generator(real, ids)
            parts["self"] = F.l1_loss(self_face, real) + 0.2 * (
                1 - stft_ssim(self_face, real)
            )
            if global_step % 4 == 0:
                with torch.no_grad():
                    structure = dino(target[:4])
                parts["dino"] = gram_loss(dino(fake[:4]), structure)
                active += 1
            terms = {k: v * weights[k] for k, v in parts.items()}
            region = regions[idx].to(DEVICE)
            expr = expression_loss(fake, target, region.flip(3) if flip else region)
            coeff = expression_weight(terms["id"], expr, output_layer.weight)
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
                    "d/grad": float(grad_d),
                    "d/loss": loss_d.item(),
                    "id/below_margin": float((cosine.detach() < 0.72).float().mean()),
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
            if ema is not None:
                update_ema(ema, generator, global_step)

            losses = {"d": loss_d, "g": loss_g, **parts}
            for key, value in losses.items():
                metrics[key] = metrics.get(key, 0.0) + value.item()
                if global_step % 5 == 0:
                    writer.add_scalar("train/" + key, value.item(), global_step)
            steps += 1
            if global_step % 50 == 0:
                save_grid(
                    out / "steps" / f"step_{global_step:06d}.jpg",
                    [
                        [target[0], target[1]],
                        [fake[0], fake[1]],
                    ],
                )
            global_step += 1

        val_t = tgt_val.to(DEVICE)
        models = {"raw": generator}
        if ema is not None:
            models["ema"] = ema
        results = {}
        previews = {}
        for kind, model in models.items():
            results[kind], previews[kind] = validate(
                model, ada, arc, centers, reference, val_t, val_masks, z_src, z_tgt
            )
            for key, value in results[kind].items():
                writer.add_scalar(f"val_{kind}/{key}", value, epoch)
        winner = max(results, key=lambda name: results[name]["score"])
        score = results[winner]["score"]
        val_fake = previews[winner]
        save_grid(
            out / "epochs" / f"epoch_{epoch:03d}.jpg",
            [
                [val_t[i] for i in range(min(4, len(val_t)))],
                [val_fake[i] for i in range(min(4, len(val_t)))],
            ],
        )
        avg = averages(metrics, steps, active)
        history.append(
            {
                "epoch": epoch + 1,
                "step": global_step,
                "dino_steps": active,
                "train": avg,
                "validation": results,
            }
        )
        print(
            args.stage,
            epoch + 1,
            global_step,
            winner,
            round(score, 5),
            round(time.time() - start_time, 2),
            flush=True,
        )
        writer.flush()
        state = {
            "epoch": epoch,
            "step": global_step,
            "generator": generator.state_dict(),
            "stage": args.stage,
            "kind": "raw",
            "discriminator": discriminator.state_dict(),
            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": optimizer_d.state_dict(),
            "identity": {"source": z_src.cpu(), "target": z_tgt.cpu()},
            "architecture": {
                "generator": "HybridFaceSwap",
                "embedding_dim": 512,
                "image_size": 256,
            },
            "teacher": {
                "identity": "AdaFace ViT-Base KPRPE",
                "perceptual": "DINOv2 ViT-L/14",
            },
        }
        if ema is not None:
            state["ema"] = ema.state_dict()
        torch.save(state, out / "checkpoints" / "latest.pt")
        if score > best:
            best = score
            best_epoch = epoch + 1
            best_kind = winner
            torch.save(
                {
                    "generator": models[winner].state_dict(),
                    "kind": winner,
                    "identity": state["identity"],
                    "stage": args.stage,
                    "step": global_step,
                    "epoch": epoch,
                    "score": float(score),
                },
                out / "checkpoints/best.pt",
            )
        (out / "metrics.json").write_text(
            json.dumps(
                {
                    "stage": args.stage,
                    "best_epoch": best_epoch,
                    "best_kind": best_kind,
                    "best_score": best,
                    "weights": weights,
                    "history": history,
                    "diagnostics": diagnostics,
                    "d_loss_all": d_losses,
                    "d_updates": d_updates,
                    "d_low_steps": [i for i, x in enumerate(d_losses) if x < 0.25],
                    "expression_ratio_goal": 0.4,
                    "weighted_source": sampled is not None,
                    "seed": 20261231,
                    "validation_counts": [len(src_val), len(tgt_val)],
                    "elapsed_seconds": time.time() - start_time,
                },
                indent=2,
                allow_nan=False,
            )
        )
    writer.close()
    path = out / "checkpoints/best.pt"
    chosen = torch.load(path, map_location="cpu", weights_only=True)
    expected = candidate(history, True)
    if (chosen["score"], chosen["epoch"] + 1, chosen["kind"]) != expected or d_updates != 755:
        raise ValueError("E4 no pasó el control de selección")
    with (out.parent / "selection.json").open("x") as stream:
        json.dump({"stage": "E4", "score": best, "epoch": best_epoch, "kind": best_kind,
                   "step": chosen["step"], "sha256": digest(path)}, stream, indent=2)
    print("entrenamiento terminado", flush=True)


if __name__ == "__main__":
    main()
