"""Comparación retrospectiva de pesos sobre la reserva cronológica común."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from hybrid_faceswap import Generator
from insightface.app import FaceAnalysis
from review_video import normalize, reference
from train_hybrid import load_folder, split_tensors, to_uint8

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "inputs" / "crops"


@torch.inference_mode()
def evaluate(
    *,
    root: Path = PROJECT_ROOT,
    data_dir: Path = DEFAULT_DATA_DIR,
    versions: tuple[str, ...] = ("out", "v2"),
    arc_root: str | Path | None = None,
) -> dict:
    kwargs = {
        "name": "buffalo_l",
        "allowed_modules": ["recognition", "detection"],
        "providers": ["CUDAExecutionProvider"],
    }
    if arc_root is not None:
        kwargs["root"] = str(arc_root)
    app = FaceAnalysis(**kwargs)
    app.prepare(ctx_id=0, det_size=(640, 640))
    arc = app.models["recognition"]
    source = reference(arc, "source", 54, data_dir=data_dir)
    target = reference(arc, "target", 37, data_dir=data_dir)
    _, all_images = load_folder(data_dir / "target")
    _, validation = split_tensors(all_images)
    if len(validation) != 37:
        raise ValueError("La reserva no es la esperada")
    generator = Generator(embedding_dim=512).cuda().eval()
    report = {}
    for version in versions:
        for which in ("latest", "best"):
            path = root / version / "checkpoints" / f"{which}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            generator.load_state_dict(checkpoint["generator"])
            similarities = []
            errors = []
            for batch in validation.split(8):
                x = batch.cuda()
                swap = generator(
                    x, checkpoint["identity"]["source"].cuda().expand(len(x), -1)
                )
                recon = generator(
                    x, checkpoint["identity"]["target"].cuda().expand(len(x), -1)
                )
                errors.extend((recon - x).abs().mean((1, 2, 3)).tolist())
                crops = to_uint8(swap)[:, :224, 16:240]
                embeddings = normalize(arc.get_feat(list(np.ascontiguousarray(crops))))
                similarities.append(embeddings @ np.stack([source, target]).T)
            scores = np.vstack(similarities)
            identity = float(scores[:, 0].mean())
            error = float(np.mean(errors))
            report[f"{version}/{which}"] = {
                "epoch": checkpoint["epoch"] + 1,
                "samples": len(errors),
                "arcface_source_mean": identity,
                "arcface_target_mean": float(scores[:, 1].mean()),
                "closer_to_source": int((scores[:, 0] > scores[:, 1]).sum()),
                "l1_self_target": error,
                "arcface_minus_0.1_l1_self": identity - 0.1 * error,
            }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Raíz con las carpetas de modelos.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Carpeta con source/ y target/.")
    parser.add_argument("--versions", nargs="+", default=["out", "v2"])
    parser.add_argument("--arc-root", default=None, help="Directorio de modelos de insightface.")
    parser.add_argument("--output", type=Path, default=Path("comparison.json"))
    args = parser.parse_args(argv)
    result = json.dumps(
        evaluate(
            root=args.root,
            data_dir=args.data_dir,
            versions=tuple(args.versions),
            arc_root=args.arc_root,
        ),
        indent=2,
        allow_nan=False,
    )
    args.output.write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
