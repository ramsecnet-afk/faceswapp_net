"""Medición aislada G+D con recortes reales; no selecciona modelos ni evalúa textura."""

import argparse
import json
import statistics
import time

import architecture22 as new
import hybrid_faceswap as old
import torch
from expressions import OUT
from runtime_paths import CROP_ROOT, add_path_arguments
from torch.nn import functional as F
from train_e4 import load_folder, seed_all


def measure(net, batch: int, size: int, bf16: bool, target, source, center) -> dict:
    seed_all(20261231)
    g = net.Generator(image_size=size, embedding_dim=512).cuda().train()
    d = net.MultiScaleDiscriminator().cuda().train()
    opt_g = torch.optim.Adam(g.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(d.parameters(), lr=8e-5, betas=(0.5, 0.999))
    torch.cuda.reset_peak_memory_stats()
    times = []
    for block in range(6):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for step in range(8):
            idx = slice(step * batch, (step + 1) * batch)
            x, y = target[idx], source[idx]
            if size != 256:
                x, y = [F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False) for t in (x, y)]
            opt_g.zero_grad(set_to_none=True)
            opt_d.zero_grad(set_to_none=True)
            d.train().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                fake = g(x, center.expand(batch, -1))
                real_d, _ = d(y)
                fake_d, _ = d(fake.detach())
                loss_d = net.hinge_discriminator_loss(real_d, fake_d)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(d.parameters(), 2, error_if_nonfinite=True)
            opt_d.step()
            d.eval().requires_grad_(False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits, _ = d(fake)
                own = g(y, center.expand(batch, -1))
            loss = (0.12 * net.hinge_generator_loss(logits).float()
                    + F.l1_loss(own.float(), y) + 0.2 * (1 - net.stft_ssim(own.float(), y)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 1, error_if_nonfinite=True)
            opt_g.step()
            if fake.shape != x.shape or not torch.isfinite(loss + loss_d):
                raise RuntimeError("Paso no válido")
        torch.cuda.synchronize()
        if block:
            times.append(1000 * (time.perf_counter() - start) / 8)
    return {"size": size, "batch": batch, "bf16": bf16, "blocks_ms_per_step": times,
            "median_ms": statistics.median(times), "peak_mib": torch.cuda.max_memory_allocated() / 2**20}


def main() -> None:
    root = CROP_ROOT
    target, source = [load_folder(root / role, range(64)).cuda() for role in ("target", "source")]
    center = torch.load(OUT / "E4/identity_vectors.pt", weights_only=True, map_location="cuda")["source"]
    data: dict[str, object] = {"device": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    for key, net, batch, size, bf16 in (
        ("old", old, 8, 256, False), ("fp32", new, 8, 256, False),
        ("bf16", new, 8, 256, True), ("scale", new, 2, 512, True),
    ):
        row = measure(net, batch, size, bf16, target, source, center)
        data[key] = row
        print(key, row, flush=True)
    with (OUT / "benchmark22.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.parse_args()
    main()
