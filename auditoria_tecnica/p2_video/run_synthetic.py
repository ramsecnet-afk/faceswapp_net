"""Evidencia reproducible de la cadena de video con audio sintético."""

import json
import subprocess
import sys
from pathlib import Path

import video_contracts as vc
from synthetic_media import (
    FPS,
    FRAMES,
    HEIGHT,
    LOST,
    OCCLUDED,
    WIDTH,
    frame,
    is_marked,
    make_source,
    mark_processed,
    target_visible,
)


def legacy_offset_command(out: Path, audio: Path, offset: float) -> list[str]:
    return [
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-itsoffset", f"{offset:.6f}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS), "-i", "pipe:0", "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
        str(out),
    ]


def run(directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    source = make_source(directory)
    result = directory / "result.mp4"
    processed, skipped = [], []
    with vc.open_captures([source]) as [capture]:
        def frames():
            for index in range(FRAMES):
                image = vc.read_frame(capture, (HEIGHT, WIDTH, 3), index)
                if target_visible(image):
                    processed.append(index)
                    image = mark_processed(image)
                else:
                    skipped.append(index)
                yield image

        written = vc.encode_frames(
            result, frames(), WIDTH, HEIGHT, FPS, audio_source=source,
            offset=vc.video_start(source),
        )
    source_info = vc.probe_media(source)
    result_info = vc.probe_media(result)
    source_times = vc.video_frame_times(source)
    result_times = vc.video_frame_times(result)
    source_hash, result_hash = vc.audio_hash(source), vc.audio_hash(result)
    marked = []
    with vc.open_captures([result]) as [capture]:
        for index in range(FRAMES):
            marked.append(is_marked(vc.read_frame(capture, (HEIGHT, WIDTH, 3), index)))

    legacy = directory / "legacy_offset.mp4"
    raw_frames = []
    for index in range(FRAMES):
        image = frame(index)
        raw_frames.append((mark_processed(image) if target_visible(image) else image).tobytes())
    subprocess.run(legacy_offset_command(legacy, source, source_info["video"]["start_time"]),
                   input=b"".join(raw_frames), check=True, capture_output=True)
    legacy_info = vc.probe_media(legacy)

    assert written == FRAMES and len(source_times) == len(result_times) == FRAMES
    assert skipped == list(OCCLUDED) + list(LOST)
    assert all(marked[i] for i in processed) and not any(marked[i] for i in skipped)
    assert source_hash == result_hash
    assert result_info["video"]["start_time"] == source_info["video"]["start_time"]
    assert all(result_times[i + 1] > result_times[i] for i in range(FRAMES - 1))
    assert legacy_info["video"]["start_time"] == 0.0
    return {
        "dimensions": [WIDTH, HEIGHT], "frames": FRAMES, "fps": FPS,
        "events": {"occluded": list(OCCLUDED), "tracking_lost": list(LOST)},
        "processing": {"processed": len(processed), "skipped": len(skipped), "errors": 0},
        "source": source_info, "output": result_info, "frames_written": written,
        "audio": {"source_sha256": source_hash, "output_sha256": result_hash,
                  "packet_stream_identical": source_hash == result_hash},
        "timestamps": {
            "source_start": source_times[0], "output_start": result_times[0],
            "max_abs_difference_seconds": max(abs(a - b) for a, b in
                                              zip(source_times, result_times, strict=True)),
            "strictly_increasing": True,
        },
        "markers": {"processed_marked": sum(marked), "skipped_unmarked": len(skipped)},
        "offset_experiment": {
            "legacy_itsoffset_video_start": legacy_info["video"]["start_time"],
            "current_setpts_video_start": result_info["video"]["start_time"],
            "source_video_start": source_info["video"]["start_time"],
        },
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Uso: python run_synthetic.py CARPETA")
    folder = Path(sys.argv[1])
    record = run(folder)
    with (folder / "synthetic_report.json").open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    print(json.dumps(record, indent=2))
