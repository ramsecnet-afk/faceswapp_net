"""Material sintético: movimiento, oclusión, pérdida de seguimiento y audio."""

import math
import struct
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT, FPS, FRAMES = 160, 120, 30, 90
OFFSET = 0.2
OCCLUDED = tuple(range(30, 35))
LOST = tuple(range(60, 65))
YELLOW = (20, 220, 240)
CYAN = (255, 255, 0)


def frame(index: int) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 35, dtype=np.uint8)
    x, y = 10 + index, 40
    if index not in LOST:
        cv2.rectangle(image, (x, y), (x + 23, y + 23), YELLOW, -1)
    if index in OCCLUDED:
        cv2.rectangle(image, (x, y), (x + 23, y + 23), (0, 0, 0), -1)
    return image


def target_visible(image: np.ndarray) -> bool:
    blue, green, red = cv2.split(image)
    mask = (red > 160) & (green > 150) & (blue < 100)
    return int(mask.sum()) >= 200


def mark_processed(image: np.ndarray) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (5, 5), (14, 14), CYAN, -1)
    return result


def is_marked(image: np.ndarray) -> bool:
    return float(image[5:15, 5:15].mean()) > 100


def make_source(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    wav = directory / "tone.wav"
    seconds = FRAMES / FPS + OFFSET
    rate = 48000
    samples = [
        int(8000 * math.sin(2 * math.pi * 440 * index / rate))
        for index in range(int(round(rate * seconds)))
    ]
    with wave.open(str(wav), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    video_only = directory / "video_only.mp4"
    command = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
        "-pix_fmt", "yuv420p", str(video_only),
    ]
    result = subprocess.run(
        command, input=b"".join(frame(i).tobytes() for i in range(FRAMES)),
        capture_output=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode())
    output = directory / "source.mp4"
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-itsoffset", str(OFFSET), "-i", str(video_only),
         "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
         "-c:a", "aac", "-b:a", "96k", "-shortest", str(output)],
        capture_output=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode())
    return output
