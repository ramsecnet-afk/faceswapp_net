"""Entrenador de diagnóstico: solo datos sintéticos y derivadas, sin optimización."""

import argparse
import copy
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

import continuation
import contracts
from runtime_p0 import ROOT, FloatHead, base, joint, net, norm


def digest(module: nn.Module) -> str:
    h = hashlib.sha256()
    for key, value in module.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class ReplayAda(base.AdaFaceTeacher):
    """La vista aumentada entra desde CPU; la red y los puntos permanecen en CUDA."""

    def forward(self, images: Tensor, points: Tensor | None = None) -> Tensor:
        if points is None or images.is_cuda:
            raise ValueError("Se requiere una vista CPU con puntos alineados")
        view = F.interpolate(images, (112, 112), mode="bilinear", align_corners=False, antialias=True)
        return F.normalize(self.model(view.to(points.device), points), dim=1)


def grad_digest(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in module.named_parameters():
        assert p.grad is not None, name
        h.update(p.grad.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Trainer:
    def __init__(self, batch: int) -> None:
        self.g = net.Generator(embedding_dim=512).cuda()
        self.g.final_conv = FloatHead(*self.g.final_conv)
        self.d = net.MultiScaleDiscriminator().cuda()
        self.ema = copy.deepcopy(self.g).eval().requires_grad_(False)
        self.ada = ReplayAda(str(ROOT / "pretrained" / "adaface")).cuda().eval()
        self.dino = base.DinoTeacher(str(ROOT / "pretrained" / "dinov2-large"), True).cuda().eval()
        self.weights = joint.weights_for_run()
        self.streams = [joint.Stream(n, batch) for n in (7, 11)]
        self.models = {"g": self.g, "d": self.d, "ema": self.ema}
        self.components: dict = dict(self.models)
        for name, model in (("opt_g", self.g), ("opt_d", self.d)):
            opt = torch.optim.Adam(model.parameters(), lr=0.0002)
            # Estado artificial no vacío para comprobar la ruta de restauración.
            p = next(model.parameters())
            opt.state[p] = dict(step=torch.tensor(7.), exp_avg=torch.ones_like(p),
                                exp_avg_sq=torch.full_like(p, 2.))
            self.components[name] = opt

    def state(self) -> dict:
        result = {name: digest(model) for name, model in self.models.items()}
        for key in ("opt_g", "opt_d"):
            opt = self.components[key]
            slot = opt.state[opt.param_groups[0]["params"][0]]
            assert slot["exp_avg"].eq(1).all() and slot["exp_avg_sq"].eq(2).all()
            result[key] = str((slot["step"].item(), opt.param_groups[0]["lr"]))
        return result

    def direction(self, fake: Tensor, real: Tensor, z: Tensor, mask: Tensor,
                  region: Tensor, flip: bool, step: int) -> dict[str, Tensor]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = self.d(fake[:, :, 56:232, 40:216])
        color = F.smooth_l1_loss(base.chroma(fake), base.chroma(real), beta=0.035, reduction="none")
        return {
            "adv": net.hinge_generator_loss(logits) * base.ramp(step),
            "l1": base.masked_mean((fake - real).abs(), 1 - mask),
            "ssim": base.masked_mean(1 - net.stft_ssim_map(fake, real), 1 - F.max_pool2d(mask, 7, 1, 3)),
            "color": base.masked_mean(color, 1 - mask),
            "lowfreq": base.masked_mean(F.avg_pool2d(fake - real, 16).abs(), F.avg_pool2d(mask, 16)),
            "id": (1 - (base.identity_embedding(self.ada, fake.cpu(), flip) * z).sum(1)).mean(),
            "expression": base.expression_loss(fake, real, region),
        }

    def step(self, step: int) -> dict:
        indices = [s.next() for s in self.streams]
        n = len(indices[0])
        draws = [random.random(), float(np.random.rand())]
        flip = draws[0] < 0.5
        x, y = [torch.rand(n, 3, 256, 256, device="cuda") * 1.8 - 0.9
                + idx.cuda()[:, None, None, None] / 128 for idx in indices]
        z1, z2 = F.normalize(torch.randn(2, 512, device="cuda"), dim=1)
        mask = x.new_zeros(n, 1, 256, 256)
        mask[..., 32:224, 40:216] = 1
        region = torch.zeros_like(mask)
        region[..., 96:112, 64:192] = 1
        region[..., 168:184, 80:176] = 1
        if flip:
            x, y, mask, region = (v.flip(3) for v in (x, y, mask, region))
        ref = torch.cat([y[:n//2], x[n//2:]])
        ids = torch.cat([z1.expand(n//2, -1), z2.expand(n//2, -1)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f, r = self.g(x, z1.expand(n, -1)), self.g(y, z2.expand(n, -1))
            own = self.g(ref, ids)
        self.d.train().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a, b, c, d = [self.d(v[:, :, 56:232, 40:216])[0] for v in (y, f.detach(), x, r.detach())]
            critic = (net.hinge_discriminator_loss(a, b) + net.hinge_discriminator_loss(c, d)) / 2
        critic.backward()
        d_hash = grad_digest(self.d)
        d_norm = nn.utils.clip_grad_norm_(self.d.parameters(), 2., error_if_nonfinite=True)
        assert d_norm > 0 and all(p.grad is None for p in self.g.parameters())
        self.d.zero_grad(set_to_none=True)
        self.d.eval().requires_grad_(False)
        left = self.direction(f, x, z1, mask, region, flip, step)
        right = self.direction(r, y, z2, mask, region, flip, step)
        parts = {k: (v + right[k]) / 2 for k, v in left.items()}
        parts["self"] = F.l1_loss(own, ref) + 0.2 * (1 - net.stft_ssim_map(own, ref).mean())
        perceptual = continuation.perceptual(step, self.dino, f, r, x, y)
        if perceptual is not None:
            parts["dino"] = perceptual
        layer = self.g.final_conv[1]
        assert isinstance(layer, nn.Conv2d)
        w = layer.weight
        weights = dict(self.weights)
        weights["expression"] = joint.calibrate_expression(parts["id"] * weights["id"], parts["expression"], w)
        terms = {k: t * weights[k] for k, t in parts.items()}
        stats = contracts.gradients(terms, w)
        grads = {k: t for k, t in stats.items() if isinstance(t, Tensor)}
        assert grads.keys() == terms.keys(), terms.keys() - grads.keys()
        total = torch.stack(list(terms.values())).sum()
        full = torch.autograd.grad(total, w, retain_graph=True)[0]
        error = norm(full - torch.stack(list(grads.values())).sum(0)) / norm(full)
        delta = None
        if perceptual is not None:
            muted = torch.stack([v for k, v in terms.items() if k != "dino"]).sum()
            without = torch.autograd.grad(muted, w, retain_graph=True)[0]
            delta = norm(full - without - grads["dino"]) / norm(grads["dino"])
        total.backward()
        g_hash = grad_digest(self.g)
        g_norm = nn.utils.clip_grad_norm_(self.g.parameters(), 1., error_if_nonfinite=True)
        assert g_norm > 0
        assert all(p.grad is None for m in (self.d, self.ada, self.dino) for p in m.parameters())
        self.g.zero_grad(set_to_none=True)
        return {"step": step, "indices": [i.tolist() for i in indices], "draws": draws,
                "losses": {k: v.item() for k, v in parts.items()} | {"critic": critic.item()},
                "norms": {k: norm(t) for k, t in grads.items()}, "sum_error": error,
                "ablation_error": delta, "g_norm": g_norm.item(), "d_norm": d_norm.item(),
                "g_grad_sha256": g_hash, "d_grad_sha256": d_hash}


def main() -> None:
    if not __debug__:
        raise RuntimeError("Las comprobaciones requieren Python sin -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["continuous", "restored"])
    parser.add_argument("seed", type=int)
    parser.add_argument("batch", type=int, choices=[2, 4])
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    conv = getattr(torch.backends.cudnn, "conv", None)
    assert conv is not None
    conv.fp32_precision = "ieee"
    base.seed_all(args.seed if args.mode == "continuous" else args.seed + 1)
    trainer = Trainer(args.batch)
    meta = {"step": 200, "seed": args.seed, "batch": args.batch, "optimizer_steps": 0}
    path = Path("synthetic.pt")
    if args.mode == "continuous":
        trainer.step(199)
        continuation.save_state(path, trainer.components, trainer.streams, meta)
    else:
        for name in ("opt_g", "opt_d"):
            trainer.components[name].state.clear()
        restored = continuation.restore_state(path, trainer.components, trainer.streams)
        assert restored == meta
    record = {"pid": os.getpid(), "meta": meta, "state": trainer.state(),
              "rows": [trainer.step(i) for i in (200, 201)]}
    with Path(f"{args.mode}.json").open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        main()
