"""Hoja privada de revisión usando solo fotogramas de la canción (video 2)."""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
from c2_experiment import CACHE, ROWS, TARGET
from expressions import ROOT
from runtime_paths import add_path_arguments

FINAL = ROOT / "version5/final"


def main() -> None:
    cv2.setNumThreads(2)
    paths = [
        TARGET,
        str(ROOT / "controlled/C_lab_adaptativo.mp4"),
        str(ROOT / "version4/E3_tight.mp4"),
        str(FINAL / "video1_to_2.mp4"),
    ]
    streams = [cv2.VideoCapture(str(p)) for p in paths]
    with np.load(CACHE) as cache:
        matrices = cache["matrices"]
    probes = {30 * s + 15 for s in ROWS}
    rows = []
    for i in range(max(probes) + 1):
        frames = [s.read()[1] for s in streams]
        if any(f is None for f in frames):
            raise RuntimeError(i)
        if i not in probes:
            continue
        matrix = matrices[i].copy()
        matrix[:, 2] += 48
        crops = [cv2.warpAffine(f, matrix, (352, 352)) for f in frames]
        tiles = [cv2.resize(c, (220, 220), interpolation=cv2.INTER_AREA) for c in crops]
        rows.append(np.hstack(tiles))
    for s in streams:
        s.release()
    if not cv2.imwrite(str(FINAL / "review_song.png"), np.vstack(rows)):
        raise OSError("No se pudo guardar la hoja")
    (FINAL / "review_song.json").write_text(
        json.dumps({"columns": ["original", "C", "E3_tight", "F"], "rows": list(ROWS)})
    )
    print("hoja guardada", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.parse_args()
    main()
