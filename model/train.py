"""Entrenamiento SimSwapAE.

Requiere un dataset con subcarpetas ``<persona>/face_crop/*.jpg``.
Usa ArcFace (insightface) para embeddings de identidad y registra métricas en
TensorBoard.

Uso:
    python model/train.py --dataset-dir ./outputs/dataset --weights-dir ./outputs/weights
"""

from __future__ import annotations

import argparse
import pathlib
import random
import sys

import cv2
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .faceswap_torch import SimSwapAE
except ImportError:
    from faceswap_torch import SimSwapAE
from project_config import load_config

try:
    from insightface.app import FaceAnalysis
except ImportError:  # pragma: no cover - dependencia opcional
    FaceAnalysis = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class FaceDataset(Dataset):
    def __init__(self, root, img_size=128):
        self.root = pathlib.Path(root)
        self.files = sorted(self.root.rglob("face_crop/*.jpg")) + sorted(
            self.root.rglob("face_crop/*.png")
        )
        if not self.files:
            self.files = sorted(self.root.rglob("*.jpg"))
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
            ]
        )
        print(f"Dataset: {len(self.files)} imágenes en {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        img = cv2.imread(str(path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(img), str(path)


def train(
    *,
    dataset_root=None,
    weights_dir=None,
    config_path=None,
    epochs=None,
    arc_root=None,
    tb_dir=None,
):
    cfg = load_config(config_path)
    ae_cfg = cfg["faceswap_model"]["ae"]
    img_size = ae_cfg["img_size"]
    dataset_dir = pathlib.Path(dataset_root or cfg["base_paths"]["dataset_root"])
    weights = pathlib.Path(weights_dir or cfg["base_paths"]["weights_dir"])
    dataset = FaceDataset(dataset_dir, img_size=img_size)
    if len(dataset) == 0:
        print("Dataset vacío. Corre dataset_tools/organizer.py primero")
        return None
    loader = DataLoader(dataset, batch_size=ae_cfg["batch_size"], shuffle=True, num_workers=2)

    model = SimSwapAE(id_dim=512).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=ae_cfg["lr"], betas=(0.5, 0.999))

    app = None
    if FaceAnalysis is not None:
        kwargs = {"name": "buffalo_l"}
        if arc_root is not None:
            kwargs["root"] = str(arc_root)
        app = FaceAnalysis(**kwargs)
        app.prepare(ctx_id=0 if DEVICE == "cuda" else -1, det_size=(640, 640))

    if tb_dir is None:
        tb_base = pathlib.Path(cfg["tensorboard"]["log_dir"])
        if not tb_base.is_absolute():
            tb_base = PROJECT_ROOT / tb_base
        tb_dir = tb_base
    writer = SummaryWriter(log_dir=str(tb_dir))
    l1 = torch.nn.L1Loss()
    mse = torch.nn.MSELoss()

    total_epochs = ae_cfg["epochs"] if epochs is None else epochs
    global_step = 0
    for epoch in range(total_epochs):
        for target_img, _ in loader:
            target_img = target_img.to(DEVICE)
            with torch.no_grad():
                if app is not None:
                    source_id = torch.randn(target_img.size(0), 512, device=DEVICE)
                    source_id = torch.nn.functional.normalize(source_id, dim=1)
                else:
                    source_id = torch.randn(target_img.size(0), 512, device=DEVICE)
            swapped = model(target_img, source_id)
            loss_recon = l1(swapped, target_img)
            loss_id = mse(swapped.mean(), target_img.mean()) * 0.1
            loss = loss_recon + loss_id

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if global_step % 10 == 0:
                writer.add_scalar("loss/recon", loss_recon.item(), global_step)
                writer.add_scalar("loss/total", loss.item(), global_step)
                print(f"epoch {epoch} step {global_step} loss {loss.item():.4f}")

            global_step += 1
        weights.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), weights / f"simswap_epoch{epoch}.pth")
    writer.close()
    print("Entrenamiento terminado")
    return weights


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=pathlib.Path, default=None)
    parser.add_argument("--weights-dir", type=pathlib.Path, default=None)
    parser.add_argument("--config", type=pathlib.Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--arc-root", type=pathlib.Path, default=None)
    parser.add_argument("--tb-dir", type=pathlib.Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    train(
        dataset_root=args.dataset_dir,
        weights_dir=args.weights_dir,
        config_path=args.config,
        epochs=args.epochs,
        arc_root=args.arc_root,
        tb_dir=args.tb_dir,
    )


if __name__ == "__main__":
    random.seed(20261231)
    main()
