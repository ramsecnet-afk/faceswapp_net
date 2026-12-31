"""Generador de intercambio facial híbrido, sin pesos preentrenados.

Idea propia construida con bloques conocidos: U-Net convolucional, cuellos de
identidad con FiLM, autoatención sobre tokens espaciales y discriminadores
PatchGAN multiescala. Todo se inicializa aleatoriamente y se entrena en PyTorch.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=8 if channels >= 8 else 4, num_channels=channels)


class ConvAct(nn.Sequential):
    def __init__(self, channels_in: int, channels_out: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(channels_in, channels_out, 4 if stride == 2 else 3, stride, 1),
            group_norm(channels_out),
            nn.GELU(),
        )


class IdentityEncoder(nn.Module):
    """Codifica identidad de una cara real; se entrena con etiquetas del dataset."""

    def __init__(self, embedding_dim: int = 256, classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ConvAct(3, 32, 2),
            ConvAct(32, 64, 2),
            ConvAct(64, 128, 2),
            ConvAct(128, 256, 2),
            ConvAct(256, 256, 2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, embedding_dim),
        )
        self.head = nn.Linear(embedding_dim, classes)

    def encode(self, image: Tensor) -> Tensor:
        return F.normalize(self.net(image), dim=1)

    def classify(self, embedding: Tensor) -> Tensor:
        return self.head(embedding)

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor]:
        embedding = self.encode(image)
        return embedding, self.classify(embedding)


class FiLMBlock(nn.Module):
    """Residual convolucional con normalización y modulación condicionada por identidad."""

    def __init__(self, channels: int, embedding_dim: int) -> None:
        super().__init__()
        self.norm = group_norm(channels)
        self.conv_in = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv_out = nn.Conv2d(channels, channels, 3, padding=1)
        self.gamma = nn.Linear(embedding_dim, channels)
        self.beta = nn.Linear(embedding_dim, channels)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)

    def forward(self, image: Tensor, identity: Tensor) -> Tensor:
        gamma = torch.tanh(self.gamma(identity)).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta(identity).unsqueeze(-1).unsqueeze(-1)
        h = self.norm(image) * (1 + gamma) + beta
        return image + self.conv_out(F.gelu(self.conv_in(h)))


class SpatialIdentityAttention(nn.Module):
    """Atención conjunta: tokens de la cara destino consultan un token de identidad."""

    def __init__(
        self, channels: int = 512, heads: int = 8, embedding_dim: int = 512
    ) -> None:
        super().__init__()
        self.identity_token = nn.Linear(embedding_dim, channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )

    def forward(self, feature: Tensor, identity: Tensor) -> Tensor:
        batch, channels, height, width = feature.shape
        tokens = feature.flatten(2).transpose(1, 2)
        identity_token = self.identity_token(identity).unsqueeze(1)
        joint = torch.cat([identity_token, tokens], dim=1)
        attended, _ = self.attention(joint, joint, joint, need_weights=False)
        attended = self.norm1(joint + attended)[:, 1:, :]
        out = self.norm2(attended + self.ffn(attended))
        return out.transpose(1, 2).reshape(batch, channels, height, width)


class Generator(nn.Module):
    """U-Net condicionada por una representación de identidad extraída de la fuente."""

    def __init__(self, image_size: int = 256, embedding_dim: int = 256) -> None:
        super().__init__()
        self.image_size = image_size
        self.enc64 = ConvAct(3, 64, 2)
        self.enc128 = ConvAct(64, 128, 2)
        self.enc256 = ConvAct(128, 256, 2)
        self.enc512 = ConvAct(256, 512, 2)
        self.attention = SpatialIdentityAttention(512, 8, embedding_dim)
        self.up512 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvAct(512, 256),
        )
        self.fuse256 = FiLMBlock(256 + 256, embedding_dim)
        self.up256 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvAct(512, 128),
        )
        self.fuse128 = FiLMBlock(128 + 128, embedding_dim)
        self.up128 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvAct(256, 64),
        )
        self.fuse64 = FiLMBlock(64 + 64, embedding_dim)
        self.up64 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvAct(128, 32),
        )
        self.final_film = FiLMBlock(32, embedding_dim)
        self.final_conv = nn.Sequential(
            ConvAct(32, 32),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, target: Tensor, identity: Tensor) -> Tensor:
        e64 = self.enc64(target)
        e128 = self.enc128(e64)
        e256 = self.enc256(e128)
        e512 = self.enc512(e256)
        bottleneck = self.attention(e512, identity)
        d256 = self.fuse256(torch.cat([self.up512(bottleneck), e256], dim=1), identity)
        d128 = self.fuse128(torch.cat([self.up256(d256), e128], dim=1), identity)
        d64 = self.fuse64(torch.cat([self.up128(d128), e64], dim=1), identity)
        d32 = self.final_conv(self.final_film(self.up64(d64), identity))
        if d32.shape[-2:] != target.shape[-2:]:
            d32 = F.interpolate(
                d32, size=target.shape[-2:], mode="bilinear", align_corners=False
            )
        return d32


class PatchDiscriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        self.conv0 = sn(nn.Conv2d(3, 64, 4, 2, 1))
        self.conv1 = sn(nn.Conv2d(64, 128, 4, 2, 1))
        self.conv2 = sn(nn.Conv2d(128, 256, 4, 2, 1))
        self.conv3 = sn(nn.Conv2d(256, 512, 4, 1, 1))
        self.head = sn(nn.Conv2d(512, 1, 4, 1, 1))
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, image: Tensor) -> tuple[Tensor, list[Tensor]]:
        features: list[Tensor] = []
        x = self.act(self.conv0(image))
        features.append(x)
        x = self.act(self.conv1(x))
        features.append(x)
        x = self.act(self.conv2(x))
        features.append(x)
        x = self.act(self.conv3(x))
        features.append(x)
        return self.head(x), features


class MultiScaleDiscriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.down = PatchDiscriminator()
        self.up = PatchDiscriminator()

    def forward(self, image: Tensor) -> tuple[list[Tensor], list[list[Tensor]]]:
        logits_down, features_down = self.down(image)
        half = F.interpolate(
            image, scale_factor=0.5, mode="bilinear", align_corners=False
        )
        logits_up, features_up = self.up(half)
        return [logits_down, logits_up], [features_down, features_up]


def stft_ssim(image: Tensor, target: Tensor) -> Tensor:
    return stft_ssim_map(image, target).mean()


def local_variance(second: Tensor, mean: Tensor) -> Tensor:
    return (second - mean.pow(2)).clamp_min(0.0)


def stft_ssim_map(image: Tensor, target: Tensor) -> Tensor:
    """SSIM local con ventanas uniformes; no depende de modelos ni paquetes externos."""
    image, target = (image.float() + 1) / 2, (target.float() + 1) / 2
    window = 7
    padding = window // 2
    average = nn.AvgPool2d(window, stride=1, padding=padding, count_include_pad=False)
    mu_x = average(image)
    mu_y = average(target)
    var_x = local_variance(average(image * image), mu_x)
    var_y = local_variance(average(target * target), mu_y)
    cov = average(image * target) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    similarity = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / (
        (mu_x.pow(2) + mu_y.pow(2) + c1) * (var_x + var_y + c2)
    )
    return similarity


def hinge_discriminator_loss(
    real_logits: list[Tensor], fake_logits: list[Tensor]
) -> Tensor:
    losses = [
        F.relu(1 - real).mean() + F.relu(1 + fake).mean()
        for real, fake in zip(real_logits, fake_logits, strict=True)
    ]
    return torch.stack(losses).mean()


def hinge_generator_loss(fake_logits: list[Tensor]) -> Tensor:
    return torch.stack([-fake.mean() for fake in fake_logits]).mean()


def feature_matching_loss(
    real_features: list[list[Tensor]], fake_features: list[list[Tensor]]
) -> Tensor:
    losses: list[Tensor] = []
    for real_scale, fake_scale in zip(real_features, fake_features, strict=True):
        for real, fake in zip(real_scale, fake_scale, strict=True):
            losses.append(F.l1_loss(fake, real.detach()))
    return torch.stack(losses).mean() if losses else torch.tensor(0.0)
