"""Entrenamiento SimSwapAE con videos de progreso por step y epoch.

Guarda fotogramas y genera videos MP4 con OpenCV. Registra métricas en
TensorBoard si está disponible.

Uso:
    python model/train_with_video.py --dataset-dir ./outputs/dataset --output-dir ./outputs
"""

from __future__ import annotations

import argparse
import pathlib
import random
import subprocess
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import load_config

try:
    from .faceswap_torch import SimSwapAE
except ImportError:
    from faceswap_torch import SimSwapAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class FaceDataset128(Dataset):
    def __init__(self, root, img_size=128):
        self.root = pathlib.Path(root)
        self.files = sorted(self.root.rglob("face_aligned_512/*.jpg")) + sorted(
            self.root.rglob("face_aligned_112/*.jpg")
        )
        if not self.files:
            self.files = sorted(self.root.rglob("face_crop/*.jpg"))
        self.files = self.files[:1000]
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
            ]
        )
        print(f"Dataset128: {len(self.files)} imágenes en {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        img = cv2.imread(str(path))
        if img is None:
            img = np.zeros((128, 128, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(img), str(path)


def denorm(tensor):
    x = (tensor * 0.5 + 0.5).clamp(0, 1)
    x = (x * 255).byte().cpu().numpy()
    x = np.transpose(x, (0, 2, 3, 1))
    return x[..., ::-1]


def make_grid(images, cols=4):
    if len(images) == 0:
        return np.zeros((128, 128, 3), dtype=np.uint8)
    rows = (len(images) + cols - 1) // cols
    height, width = images[0].shape[:2]
    grid = np.zeros((rows * height, cols * width, 3), dtype=np.uint8)
    for i, img in enumerate(images):
        row = i // cols
        col = i % cols
        grid[row * height : (row + 1) * height, col * width : (col + 1) * width] = img
    return grid


def frames_to_video(frames, out_path, fps=5):
    if not frames:
        print(f"No frames for {out_path}")
        return
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    for frame in frames:
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))
        out.write(frame)
    out.release()
    print(f"Video generado: {out_path} {len(frames)} frames")


def train_with_video(
    *,
    dataset_root=None,
    output_root=None,
    weights_dir=None,
    config_path=None,
    epochs=None,
):
    cfg = load_config(config_path)
    ae_cfg = cfg["faceswap_model"]["ae"]
    img_size = ae_cfg["img_size"]
    batch_size = ae_cfg["batch_size"]
    total_epochs = ae_cfg["epochs"] if epochs is None else epochs

    output_root = pathlib.Path(output_root or cfg["base_paths"]["output_root"])
    dataset_root = pathlib.Path(dataset_root or cfg["base_paths"]["dataset_root"])
    weights = pathlib.Path(weights_dir or cfg["base_paths"]["weights_dir"])

    dataset = FaceDataset128(dataset_root, img_size=img_size)
    if len(dataset) == 0:
        print("Dataset vacío")
        return None
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    model = SimSwapAE(id_dim=512).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=ae_cfg["lr"], betas=(0.5, 0.999))
    l1 = torch.nn.L1Loss()

    try:
        from torch.utils.tensorboard import SummaryWriter

        tb_root = output_root / "tb_logs" / "training_video"
        tb_root.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(tb_root))
        has_tb = True
    except Exception as exc:  # noqa: BLE001 - TensorBoard es opcional
        print(f"TensorBoard no disponible: {exc}")
        writer = None
        has_tb = False

    frames_dir = output_root / "training_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    (frames_dir / "steps").mkdir(exist_ok=True)
    (frames_dir / "epochs").mkdir(exist_ok=True)

    fixed_samples = []
    person_names = []
    for person_dir in sorted(dataset_root.iterdir()):
        if not person_dir.is_dir():
            continue
        crops = sorted((person_dir / "face_aligned_512").glob("*.jpg"))[:1]
        if not crops:
            crops = sorted((person_dir / "face_crop").glob("*.jpg"))[:1]
        if crops:
            img = cv2.imread(str(crops[0]))
            if img is not None:
                fixed_samples.append(cv2.resize(img, (img_size, img_size)))
                person_names.append(person_dir.name)
        if len(fixed_samples) >= 4:
            break
    print(f"Muestras fijas para video epoch: {person_names}")

    def samples_to_tensor(samples):
        tensors = []
        for sample in samples:
            tensor = transforms.ToTensor()(cv2.cvtColor(sample, cv2.COLOR_BGR2RGB))
            tensor = transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3)(tensor)
            tensors.append(tensor)
        return torch.stack(tensors).to(DEVICE)

    fixed_tensor = samples_to_tensor(fixed_samples) if fixed_samples else None

    global_step = 0
    step_frames = []
    epoch_frames = []
    for epoch in range(total_epochs):
        epoch_loss = 0.0
        for target_img, _ in loader:
            target_img = target_img.to(DEVICE)
            source_id = torch.randn(target_img.size(0), 512, device=DEVICE)
            source_id = torch.nn.functional.normalize(source_id, dim=1)

            swapped = model(target_img, source_id)
            loss_recon = l1(swapped, target_img)
            loss = loss_recon

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

            if global_step % 10 == 0:
                with torch.no_grad():
                    target_img_bgr = denorm(target_img[:1])[0]
                    swapped_img_bgr = denorm(swapped[:1])[0]
                    vis = np.hstack([target_img_bgr, swapped_img_bgr])
                    cv2.putText(
                        vis,
                        f"epoch {epoch} step {global_step} loss {loss.item():.4f}",
                        (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                    )
                    step_path = frames_dir / "steps" / f"step_{global_step:06d}.jpg"
                    cv2.imwrite(str(step_path), vis)
                    step_frames.append(vis)
                    if has_tb:
                        writer.add_scalar("loss/recon", loss_recon.item(), global_step)
                        writer.add_scalar("loss/total", loss.item(), global_step)
                        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                        writer.add_image("train/target_vs_swapped", vis_rgb, global_step, dataformats="HWC")
            global_step += 1

        avg_loss = epoch_loss / len(loader) if len(loader) > 0 else 0
        print(f"Epoch {epoch} avg loss {avg_loss:.4f}")
        if has_tb:
            writer.add_scalar("epoch/avg_loss", avg_loss, epoch)

        with torch.no_grad():
            if fixed_tensor is not None:
                ids = torch.randn(fixed_tensor.size(0), 512, device=DEVICE)
                ids = torch.nn.functional.normalize(ids, dim=1)
                swapped_fixed = model(fixed_tensor, ids)
                swapped_imgs = denorm(swapped_fixed)
                target_imgs = denorm(fixed_tensor)
                grid_list = []
                for target_img_bgr, swapped_img_bgr in zip(target_imgs, swapped_imgs):
                    cv2.putText(
                        target_img_bgr,
                        "target",
                        (5, 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 255, 0),
                        1,
                    )
                    cv2.putText(
                        swapped_img_bgr,
                        "swapped",
                        (5, 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 255, 0),
                        1,
                    )
                    grid_list.extend([target_img_bgr, swapped_img_bgr])
                grid = make_grid(grid_list, cols=4)
                cv2.putText(
                    grid,
                    f"EPOCH {epoch} loss {avg_loss:.4f}",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )
                epoch_path = frames_dir / "epochs" / f"epoch_{epoch:04d}.jpg"
                cv2.imwrite(str(epoch_path), grid)
                epoch_frames.append(grid)
                if has_tb:
                    grid_rgb = cv2.cvtColor(grid, cv2.COLOR_BGR2RGB)
                    writer.add_image("epoch/grid", grid_rgb, epoch, dataformats="HWC")

        weights.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), weights / f"simswap_epoch{epoch}.pth")

    step_video = output_root / "training_video_steps.mp4"
    epoch_video = output_root / "training_video_epochs.mp4"
    frames_to_video(step_frames, step_video, fps=10)
    frames_to_video(epoch_frames, epoch_video, fps=2)

    try:
        jpg_pattern = str(frames_dir / "epochs" / "epoch_%04d.jpg")
        combined = output_root / "training_epoch_timeline.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                "2",
                "-i",
                jpg_pattern,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(combined),
            ],
            check=False,
        )
        print(f"Timeline video: {combined}")
    except Exception as exc:  # noqa: BLE001 - ffmpeg es opcional
        print(f"ffmpeg timeline fail: {exc}")

    if has_tb:
        writer.close()

    print("Entrenamiento con video terminado")
    print(f"Videos: {step_video}, {epoch_video}")
    return weights


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=pathlib.Path, default=None)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    parser.add_argument("--weights-dir", type=pathlib.Path, default=None)
    parser.add_argument("--config", type=pathlib.Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    train_with_video(
        dataset_root=args.dataset_dir,
        output_root=args.output_dir,
        weights_dir=args.weights_dir,
        config_path=args.config,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    random.seed(20261231)
    main()
