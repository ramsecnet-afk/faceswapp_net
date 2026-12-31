"""Entrena una red de intercambio facial propia en PyTorch.

El generador y el discriminador se inicializan al azar. AdaFace y DINOv2 se usan
congelados como profesores de identidad y percepción, respectivamente. No se
descarga ni se usa un modelo de faceswap preentrenado.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "inputs" / "crops"
DEFAULT_PRETRAINED = PROJECT_ROOT / "pretrained"
from hybrid_faceswap import (
    Generator,
    MultiScaleDiscriminator,
    feature_matching_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
    stft_ssim,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AdaFaceTeacher(nn.Module):
    keypoints: Tensor

    def __init__(self, root: str) -> None:
        super().__init__()
        old = os.getcwd()
        os.chdir(root)
        sys.path.insert(0, root)
        from models import get_model
        from omegaconf import OmegaConf

        config = OmegaConf.create(yaml.safe_load(Path("pretrained_model/model.yaml").read_text()))
        model = get_model(config)
        model.load_state_dict_from_path("pretrained_model/model.pt")
        os.chdir(old)
        self.model = model.to(DEVICE).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        kp = torch.tensor([
            [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
            [41.5493, 92.3655], [70.7299, 92.2041],
        ]) / 112.0
        self.register_buffer("keypoints", kp)

    def forward(self, images: Tensor) -> Tensor:
        x = F.interpolate(images, size=(112, 112), mode="bilinear", align_corners=False, antialias=True)
        kp = self.keypoints.unsqueeze(0).expand(x.shape[0], -1, -1)
        return F.normalize(self.model(x, kp), dim=1)


class DinoTeacher(nn.Module):
    mean: Tensor
    std: Tensor

    def __init__(self, path: str) -> None:
        super().__init__()
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(path, local_files_only=True).to(DEVICE).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images: Tensor) -> list[Tensor]:
        x = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False)
        x = ((x + 1) / 2 - self.mean) / self.std
        output = self.model(pixel_values=x, output_hidden_states=True)
        grams = []
        for layer in (9, 17, 23):
            tokens = output.hidden_states[layer][:, 1:, :]
            tokens = F.normalize(tokens, dim=-1)
            grams.append(torch.bmm(tokens, tokens.transpose(1, 2)))
        return grams


def gram_loss(grams: list[Tensor], target_grams: list[Tensor]) -> Tensor:
    losses = [F.l1_loss(gram, ref) for gram, ref in zip(grams, target_grams, strict=True)]
    return torch.stack(losses).mean()


def load_folder(folder: Path) -> tuple[list[Path], Tensor]:
    paths = sorted(folder.glob("*.jpg"))
    images = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Recorte ilegible: {path.name}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        images.append(torch.from_numpy(image).permute(2, 0, 1).float() / 127.5 - 1)
    tensor = torch.stack(images)
    return paths[: len(images)], tensor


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
    view = pad[:, :, y:y+256, x:x+256]
    if random.random() < 0.4:
        view = view.mean(1, keepdim=True).expand_as(view)
    return F.interpolate(view, size=(size, size), mode="bilinear", antialias=True)


def batch_indices(n: int, batch_size: int) -> list[Tensor]:
    order = torch.randperm(n)
    return [order[i:i + batch_size] for i in range(0, n - batch_size + 1, batch_size)]


def to_uint8(images: Tensor) -> np.ndarray:
    arr = ((images.detach().clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).cpu().numpy()
    return arr[..., ::-1]


def save_grid(path: Path, columns: list[list[Tensor]]) -> None:
    """columns contiene listas de tensores CHW; cada columna es un ejemplo de la misma persona."""
    rows = min(len(col) for col in columns)
    height, width = columns[0][0].shape[-2:]
    canvas = np.zeros((rows * height, len(columns) * width, 3), dtype=np.uint8)
    for col, images in enumerate(columns):
        for row in range(rows):
            canvas[row * height:(row + 1) * height, col * width:(col + 1) * width] = to_uint8(images[row].unsqueeze(0))[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dino-every", type=int, default=4)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--pretrained-dir", type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument("--adaface-dir", type=Path, default=None)
    parser.add_argument("--dino-dir", type=Path, default=None)
    args = parser.parse_args()
    seed_all(20261231)
    torch.backends.cudnn.benchmark = True
    out = Path(args.out)
    if args.batch_size < 2 or args.dino_every < 1 or args.epochs < 1:
        parser.error("Se necesitan lotes de al menos dos, épocas e intervalo positivos")
    (out / "checkpoints").mkdir(parents=True, exist_ok=False)
    (out / "steps").mkdir(parents=True, exist_ok=True)
    (out / "epochs").mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(out / "tb_logs"))

    data = args.data_dir
    _, src_all = load_folder(data / "source")
    _, tgt_all = load_folder(data / "target")
    src_train, src_val = split_tensors(src_all)
    tgt_train, tgt_val = split_tensors(tgt_all)
    print("datos:", len(src_train), len(src_val), len(tgt_train), len(tgt_val), flush=True)

    adaface_dir = args.adaface_dir or args.pretrained_dir / "adaface"
    dino_dir = args.dino_dir or args.pretrained_dir / "dinov2-large"
    ada = AdaFaceTeacher(str(adaface_dir)).to(DEVICE)
    with torch.no_grad():
        src_embeddings = embed(ada, src_train)
        tgt_embeddings = embed(ada, tgt_train)
        reference = F.normalize(embed(ada, src_val).mean(0, keepdim=True), dim=1)
    z_src = F.normalize(src_embeddings.mean(0, keepdim=True), dim=1)
    z_tgt = F.normalize(tgt_embeddings.mean(0, keepdim=True), dim=1)
    torch.save({"source": z_src.cpu(), "target": z_tgt.cpu()}, out / "identity_vectors.pt")
    print("AdaFace: embeddings fuente/destino separables:", round(float((z_src * z_tgt).sum().item()), 3), flush=True)

    dino = DinoTeacher(str(dino_dir)).to(DEVICE)

    generator = Generator(image_size=256, embedding_dim=512).to(DEVICE)
    discriminator = MultiScaleDiscriminator().to(DEVICE)
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=8e-5, betas=(0.5, 0.999))
    start_epoch = 0
    global_step = 0
    start_time = time.time()
    best = -float("inf")
    best_epoch = 0
    if len(tgt_train) < args.batch_size:
        raise ValueError("El lote supera los datos disponibles")
    print("parámetros generador:", round(sum(p.numel() for p in generator.parameters()) / 1e6, 2), "M", flush=True)

    for epoch in range(start_epoch, args.epochs):
        generator.train()
        discriminator.train()
        metrics = {"d": 0.0, "g": 0.0, "id": 0.0, "l1": 0.0, "dino": 0.0}
        steps = 0
        tgt_order = batch_indices(len(tgt_train), args.batch_size)
        for idx in tgt_order:
            target = tgt_train[idx].to(DEVICE)
            source = src_train[torch.randint(len(src_train), (len(idx),))].to(DEVICE)
            if random.random() < 0.5:
                target = torch.flip(target, dims=[3])
                source = torch.flip(source, dims=[3])
            fake = generator(target, z_src.expand(len(idx), -1))
            discriminator.train().requires_grad_(True)
            optimizer_d.zero_grad(set_to_none=True)
            # Usar solo el centro para que el fondo no revele el video de origen.
            loss_d = critic_loss(discriminator, source[:, :, 56:232, 40:216], fake[:, :, 56:232, 40:216])
            loss_d.backward()
            nn.utils.clip_grad_norm_(discriminator.parameters(), 2.0)
            optimizer_d.step()

            optimizer_g.zero_grad(set_to_none=True)
            discriminator.eval().requires_grad_(False)
            with torch.no_grad():
                _, target_features = discriminator(target[:, :, 56:232, 40:216])
            fake_logits, fake_features = discriminator(fake[:, :, 56:232, 40:216])
            g_adv = hinge_generator_loss(fake_logits)
            g_fm = feature_matching_loss(target_features, fake_features)
            g_l1 = F.l1_loss(fake, target)
            g_ssim = 1 - stft_ssim(fake, target)
            emb_fake = ada(identity_view(fake))
            g_id = F.relu(0.72 - (emb_fake * z_src).sum(dim=1)).mean()
            half = len(idx) // 2
            real = torch.cat([source[:half], target[half:]])
            ids = torch.cat([z_src.expand(half, -1), z_tgt.expand(len(idx)-half, -1)])
            self_face = generator(real, ids)
            g_self = F.l1_loss(self_face, real) + 0.2 * (1 - stft_ssim(self_face, real))
            color = F.smooth_l1_loss(chroma(fake), chroma(target), beta=0.035)
            g_dino = torch.tensor(0.0, device=DEVICE)
            if global_step % args.dino_every == 0:
                with torch.no_grad():
                    structure = dino(target[:4])
                g_dino = gram_loss(dino(fake[:4]), structure)
            loss_g = (2.0 * g_l1 + 0.55 * g_ssim + 0.12 * g_adv + 0.5 * g_fm
                      + 2.2 * g_id + 5 * g_self + 6 * color + 1.5 * g_dino)
            loss_g.backward()
            nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            optimizer_g.step()

            losses = {"d": loss_d, "g": loss_g, "id": g_id, "l1": g_l1, "dino": g_dino}
            for key, value in losses.items():
                metrics[key] += value.item()
                if global_step % 5 == 0:
                    writer.add_scalar("train/" + key, value.item(), global_step)
            steps += 1
            if global_step % 50 == 0:
                save_grid(out / "steps" / f"step_{global_step:06d}.jpg", [
                    [target[0], target[1]], [fake[0], fake[1]],
                ])
            global_step += 1

        generator.eval()
        with torch.no_grad():
            val_t = tgt_val.to(DEVICE)
            val_fake = torch.cat([generator(t, z_src.expand(len(t), -1)) for t in val_t.split(args.batch_size)])
            val_id = embed(ada, F.interpolate(val_fake, size=(96, 96), mode="area"))
            val_score = float((val_id * reference).sum(dim=1).mean())
            val_l1 = float(F.l1_loss(val_fake, val_t))
            if not np.isfinite([val_score, val_l1]).all():
                raise ValueError("Métricas de validación no finitas")
        save_grid(out / "epochs" / f"epoch_{epoch:03d}.jpg", [
            [val_t[i] for i in range(min(4, len(val_t)))],
            [val_fake[i] for i in range(min(4, len(val_t)))],
        ])
        avg = {k: v / max(steps, 1) for k, v in metrics.items()}
        print(f"epoch {epoch+1}/{args.epochs} step {global_step} {avg} val_id={val_score:.3f} val_l1={val_l1:.3f} elapsed={time.time()-start_time:.1f}s", flush=True)
        writer.add_scalar("val/id_cosine", val_score, epoch)
        writer.add_scalar("val/l1", val_l1, epoch)
        writer.flush()
        state = {
            "epoch": epoch, "step": global_step, "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(), "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": optimizer_d.state_dict(), "identity": {"source": z_src.cpu(), "target": z_tgt.cpu()},
            "architecture": {"generator": "HybridFaceSwap", "embedding_dim": 512, "image_size": 256},
            "teacher": {"identity": "AdaFace ViT-Base KPRPE", "perceptual": "DINOv2 ViT-L/14"},
        }
        torch.save(state, out / "checkpoints" / "latest.pt")
        if is_better(val_score, val_l1, best):
            best = val_score - 0.1 * val_l1
            best_epoch = epoch + 1
            torch.save(state, out / "checkpoints" / "best.pt")
        (out / "metrics.json").write_text(json.dumps({
            "epoch": epoch + 1, "best_epoch": best_epoch, "step": global_step, "train": avg,
            "validation_counts": [len(src_val), len(tgt_val)],
            "validation": {"id_cosine": val_score, "l1": val_l1},
            "elapsed_seconds": time.time() - start_time,
        }, indent=2))
    writer.close()
    print("entrenamiento terminado", flush=True)


if __name__ == "__main__":
    main()
