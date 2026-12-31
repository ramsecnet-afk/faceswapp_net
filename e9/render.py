"""Render E9 con las máscaras y composición históricas."""
import sys

import render_final as legacy
import torch

OUT = legacy.ROOT / "version9"


def load():
    hashes = {name: h for h, name in (line.split() for line in
              (OUT / "final26/SHA256SUMS").read_text().splitlines())}
    for name in ("checkpoints/best.pt", "identity_vectors.pt"):
        if legacy.digest(OUT / name) != hashes[name]:
            raise ValueError(name)
    model = legacy.Generator(image_size=256, embedding_dim=512).cuda().eval()
    model.load_state_dict(torch.load(legacy.CHECKPOINT, map_location="cpu", weights_only=True))
    ids = torch.load(OUT / "identity_vectors.pt", map_location="cpu", weights_only=True)
    return model, {}, ids["source"].cuda(), ids["target"].cuda()


if __name__ == "__main__":
    legacy.CHECKPOINT = OUT / "checkpoints/best.pt"
    legacy.load_generator = load
    legacy.cv2.setNumThreads(2)
    if sys.argv[1:] == ["song"]:
        legacy.render_song(OUT / "final/song.mp4")
    else:
        raise ValueError("Se requiere song")
