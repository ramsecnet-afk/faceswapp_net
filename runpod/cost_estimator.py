"""Estimador de costo RunPod para menos de 2 USD."""

from __future__ import annotations

import argparse

DEFAULT_FRAMES = 154 * 30  # 4620
SEC_PER_FRAME = {
    "insightface_only": 0.04,
    "insightface+gfpgan": 0.12,
    "simswap_ae+gfpgan": 0.18,
}
GPU_PRICE = {
    "RTX 4090": 0.44,
    "RTX A4000": 0.39,
    "A100 40GB": 1.20,
    "A100 80GB": 1.89,
}


def estimate_cost(frames: int, sec_per_frame: float, price_per_hour: float) -> float:
    """Devuelve el costo estimado en USD para un video."""
    hours = frames * sec_per_frame / 3600
    return hours * price_per_hour


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES, help="Número total de fotogramas.")
    parser.add_argument("--fps", type=float, default=30.0, help="Fotogramas por segundo del video.")
    parser.add_argument("--budget", type=float, default=2.0, help="Presupuesto máximo en USD.")
    args = parser.parse_args(argv)
    duration = args.frames / args.fps if args.fps else 0
    print(f"Video: {args.frames} frames ({duration:.1f}s @{args.fps:g}fps)")
    for mode, spf in SEC_PER_FRAME.items():
        print(f"\nModo {mode} @ {spf}s/frame:")
        for gpu, price in GPU_PRICE.items():
            hours = args.frames * spf / 3600
            cost = hours * price
            status = f"OK <${args.budget:g}" if cost <= args.budget else "EXCEDE"
            print(f"  {gpu:15} ${price}/h -> {hours*60:.1f} min -> ${cost:.3f} [{status}]")

    print(
        "\nRecomendación: usar RTX 4090 + insightface_only o +gfpgan, "
        "batch processing, early exit si la confianza es baja"
    )
    print("Si el presupuesto se excede: procesar a 15 fps e interpolar, o recortar el video")


if __name__ == "__main__":
    main()
