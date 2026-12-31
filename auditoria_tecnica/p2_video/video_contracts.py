"""Contrato seguro de lectura, codificación y remux con audio original."""

import json
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np


class VideoReadError(RuntimeError):
    """Falla de lectura o forma inconsistente en un fotograma."""


@contextmanager
def open_captures(paths):
    captures = []
    try:
        for path in paths:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                capture.release()
                raise ValueError(f"No se pudo abrir: {path}")
            captures.append(capture)
        yield captures
    finally:
        for capture in captures:
            capture.release()


def read_frame(capture, shape: tuple[int, int, int], index: int) -> np.ndarray:
    ok, frame = capture.read()
    if not ok or frame is None:
        raise VideoReadError(f"lectura fallida en fotograma {index}")
    if frame.shape != shape:
        raise VideoReadError(f"forma inesperada en fotograma {index}: {frame.shape}")
    return frame


def probe_media(path: Path) -> dict:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        text=True,
    )
    data = json.loads(raw)

    def first(kind: str) -> dict:
        matches = [item for item in data["streams"] if item["codec_type"] == kind]
        if not matches:
            raise ValueError(f"Falta pista {kind}: {path}")
        return matches[0]

    def fraction(value: str) -> float:
        num, den = value.split("/")
        return float(num) / float(den)

    video, audio = first("video"), first("audio")
    return {
        "video": {
            "width": int(video["width"]), "height": int(video["height"]),
            "frame_count": int(video["nb_frames"]), "fps": fraction(video["avg_frame_rate"]),
            "start_time": float(video.get("start_time") or 0.0),
            "duration": float(video.get("duration") or 0.0),
            "codec": video["codec_name"],
        },
        "audio": {
            "codec": audio["codec_name"], "sample_rate": int(audio["sample_rate"]),
            "channels": int(audio["channels"]),
            "start_time": float(audio.get("start_time") or 0.0),
            "duration": float(audio.get("duration") or 0.0),
        },
    }


def video_start(path: Path) -> float:
    return max(0.0, probe_media(path)["video"]["start_time"])


def video_frame_times(path: Path) -> list[float]:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(path)],
        text=True,
    )
    values = []
    for line in raw.splitlines():
        token = line.strip().rstrip(",")
        if token:
            values.append(float(token))
    return values


def audio_hash(path: Path) -> str:
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-c:a", "copy",
         "-f", "streamhash", "-hash", "sha256", "-"],
        capture_output=True, text=True, check=True,
    )
    match = re.search(r"SHA256=([0-9a-f]{64})", result.stdout)
    if match is None:
        raise RuntimeError(f"No se pudo calcular el hash de audio: {result.stderr}")
    return match.group(1)


def partial_path(out: Path) -> Path:
    return out.with_name(f"{out.stem}.partial{out.suffix}")


def encoder_command(
    out: Path, width: int, height: int, rate: str | int | float, audio_source: Path, offset: float = 0.0
) -> list[str]:
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(rate), "-i", "pipe:0",
        "-i", str(audio_source),
    ]
    if offset > 0:
        command.extend(["-vf", f"setpts=PTS+{offset:.6f}/TB"])
    command.extend([
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(out),
    ])
    return command


def encode_frames(
    out: Path,
    frames,
    width: int,
    height: int,
    fps: str | int | float,
    audio_source: Path,
    offset: float = 0.0,
) -> int:
    """Escribe un MP4 atómico; ante error termina FFmpeg y borra lo parcial."""
    out = Path(out)
    partial = partial_path(out)
    if out.exists() or partial.exists():
        raise FileExistsError(out)
    if not Path(audio_source).is_file():
        raise FileNotFoundError(audio_source)
    command = encoder_command(partial, width, height, fps, audio_source, offset)
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        try:
            if process.stdin is None:
                raise RuntimeError("FFmpeg no abrió stdin")
            count = 0
            for index, frame in enumerate(frames):
                array = np.asarray(frame)
                if array.dtype != np.uint8 or array.shape != (height, width, 3):
                    raise ValueError(
                        f"forma o dtype inválidos en fotograma {index}: {array.shape}, {array.dtype}"
                    )
                process.stdin.write(array.tobytes())
                count += 1
            process.stdin.close()
            code = process.wait()
            if code:
                errors.seek(0)
                message = errors.read().decode(errors="replace")[-1000:]
                raise RuntimeError(f"FFmpeg falló ({code}): {message}")
            if count == 0:
                raise ValueError("No hay fotogramas")
            if out.exists():
                raise FileExistsError(out)
            partial.replace(out)
            return count
        except BaseException:
            if process.stdin is not None and not process.stdin.closed:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            partial.unlink(missing_ok=True)
            raise
