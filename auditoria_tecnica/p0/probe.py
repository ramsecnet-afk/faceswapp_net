"""Prueba aislada CUDA de las nueve pérdidas de G sin pasos de optimización."""

import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import continuation
import contracts
from runtime_p0 import ROOT, FloatHead, base, joint, net, norm


def check(mixed: bool = False, head_fp32: bool = False) -> dict:
    base.seed_all(20261231)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    conv = getattr(torch.backends.cudnn, "conv", None)
    if conv is None:
        raise RuntimeError("Se requiere control de precisión de convoluciones")
    conv.fp32_precision = "ieee"
    g = net.Generator(embedding_dim=512).cuda().eval()
    if head_fp32:
        g.final_conv = FloatHead(*g.final_conv).eval()
    d = net.MultiScaleDiscriminator().cuda().eval().requires_grad_(False)
    ada = base.AdaFaceTeacher(str(ROOT / "pretrained" / "adaface")).cuda().eval()
    dino = base.DinoTeacher(str(ROOT / "pretrained" / "dinov2-large"), True).cuda().eval()
    frozen = [p for module in (ada, dino, d) for p in module.parameters()]
    assert not any(p.requires_grad for p in frozen)
    layer = g.final_conv[1]
    assert isinstance(layer, torch.nn.Conv2d)
    w = layer.weight
    weights = joint.weights_for_run()
    x, y = torch.rand(2, 2, 3, 256, 256, device="cuda").mul(2).sub(1)
    z1, z2 = F.normalize(torch.randn(2, 512, device="cuda"), dim=1)
    mask = x.new_zeros(2, 1, 256, 256)
    mask[..., 32:224, 40:216] = 1
    region = torch.zeros_like(mask)
    region[..., 96:112, 64:192] = 1
    region[..., 168:184, 80:176] = 1
    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed)

    with amp():
        raw = g(x, z1.expand(2, -1))
        f = raw.float()
        r = g(y, z2.expand(2, -1)).float()
        own = g(torch.cat([y[:1], x[1:]]), torch.stack([z1, z2])).float()
    assert raw.dtype == (torch.bfloat16 if mixed and not head_fp32 else torch.float32)
    own_ref = torch.cat([y[:1], x[1:]])

    # Control negativo: D recién creado en eval aún tiene vectores espectrales aleatorios.
    def adversarial() -> torch.Tensor:
        return torch.stack([net.hinge_generator_loss(d(t[:, :, 56:232, 40:216])[0])
                            for t in (f, r)]).mean() * weights["adv"]

    cold = norm(torch.autograd.grad(adversarial(), w, retain_graph=True)[0])
    with torch.no_grad(), amp():
        # Solo se actualizan los buffers de normalización de esta instancia efímera.
        d.train()
        for sample in (y, f, x, r):
            d(sample[:, :, 56:232, 40:216])
        d.eval()

    def direction(fake: torch.Tensor, real: torch.Tensor, z: torch.Tensor) -> dict:
        with amp():
            logits, _ = d(fake[:, :, 56:232, 40:216])
        return {
            "adv": net.hinge_generator_loss(logits) * base.ramp(200),
            "l1": base.masked_mean((fake - real).abs(), 1 - mask),
            "ssim": base.masked_mean(1 - net.stft_ssim_map(fake, real), 1 - F.max_pool2d(mask, 7, 1, 3)),
            "color": base.masked_mean(F.smooth_l1_loss(
                base.chroma(fake), base.chroma(real), beta=0.035, reduction="none"), 1 - mask),
            "lowfreq": base.masked_mean(F.avg_pool2d(fake - real, 16).abs(), F.avg_pool2d(mask, 16)),
            "id": (1 - (base.identity_embedding(ada, fake, False) * z).sum(1)).mean(),
            "expression": base.expression_loss(fake, real, region),
        }

    left, right = direction(f, x, z1), direction(r, y, z2)
    parts = {k: (v + right[k]) / 2 for k, v in left.items()}
    parts["self"] = F.l1_loss(own, own_ref) + 0.2 * (1 - net.stft_ssim_map(own, own_ref).mean())
    perceptual = continuation.perceptual(200, dino, f, r, x, y)
    assert perceptual is not None
    parts["dino"] = perceptual
    with torch.no_grad():
        grams = dino(torch.cat([f, r]))
        historical = (base.gram_loss([a[:2] for a in grams], dino(x))
                      + base.gram_loss([a[2:] for a in grams], dino(y))) / 2
    torch.testing.assert_close(parts["dino"], historical)
    assert contracts.gradients({"old": historical}, w)["old"] == "disconnected"
    weights["expression"] = joint.calibrate_expression(weights["id"] * parts["id"], parts["expression"], w)
    terms = {k: v * weights[k] for k, v in parts.items()}
    assert set(terms) == set(weights) and len(terms) == 9
    stats = contracts.gradients(terms, w)
    gradients = {k: t for k, t in stats.items() if isinstance(t, torch.Tensor)}
    failures = {k: t for k, t in stats.items() if isinstance(t, str)}
    assert not failures, failures
    df, dr = torch.autograd.grad(terms["dino"], (f, r), retain_graph=True)
    assert all(torch.isfinite(t).all() and norm(t) > 0 for t in (df, dr))
    total = torch.stack(list(terms.values())).sum()
    zero = torch.stack([t if k != "dino" else t * 0 for k, t in terms.items()]).sum()
    full = torch.autograd.grad(total, w, retain_graph=True)[0]
    muted = torch.autograd.grad(zero, w)[0]
    summed = torch.stack(list(gradients.values())).sum(0)
    residual = norm(full - summed) / norm(full)
    delta = norm(full - muted - gradients["dino"]) / norm(gradients["dino"])
    if not mixed:
        assert residual < 1e-4 and delta < 1e-3, (residual, delta)
    assert torch.isfinite(full).all() and torch.isfinite(muted).all()
    assert all(p.grad is None for p in frozen)
    sources = [Path(m.__file__ or "") for m in (net, base, joint, contracts, continuation)]
    sources.append(Path(__file__))
    return {
        "seed": 20261231, "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
        "dtype": str(w.dtype), "batch_per_direction": len(x), "optimizer_steps": 0,
        "conv_precision": conv.fp32_precision,
        "generator_output": str(raw.dtype),
        "autocast_bf16": mixed, "head_fp32": head_fp32,
        "passes_ieee_limits": residual < 1e-4 and delta < 1e-3,
        "cold_adversarial_gradient_norm": cold, "spectral_init_forwards": 4,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "terms": {k: {"loss": v.item(), "weight": weights[k], "weighted_gradient_norm": norm(gradients[k])}
                  for k, v in parts.items()},
        "dino_historical_scalar": historical.item(), "dino_output_norms": [norm(df), norm(dr)],
        "relative_sum_error": residual, "relative_ablation_error": delta,
        "total_gradient_norm": norm(full), "frozen_parameters_with_grad": sum(p.grad is not None for p in frozen),
    }


if __name__ == "__main__":
    result = check()
    with Path("probe.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
