import cv2
import numpy as np
import pytest
import video_contracts as vc
from synthetic_media import (
    FPS,
    FRAMES,
    HEIGHT,
    LOST,
    OCCLUDED,
    WIDTH,
    is_marked,
    make_source,
    mark_processed,
    target_visible,
)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return make_source(tmp_path_factory.mktemp("clip"))


class FakeCapture:
    def __init__(self, opened: bool = True) -> None:
        self.opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def read(self):
        return False, None

    def release(self) -> None:
        self.released = True


def test_read_failure_releases_all_opened(monkeypatch):
    first, second = FakeCapture(), FakeCapture()
    pool = [first, second]
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: pool.pop(0))
    with pytest.raises(vc.VideoReadError, match="lectura"):
        with vc.open_captures(["a.mp4", "b.mp4"]) as streams:
            vc.read_frame(streams[0], (HEIGHT, WIDTH, 3), 0)
    assert first.released and second.released


def test_open_failure_releases_previous(monkeypatch):
    first, second = FakeCapture(), FakeCapture(opened=False)
    pool = [first, second]
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: pool.pop(0))
    with pytest.raises(ValueError, match="No se pudo abrir"):
        with vc.open_captures(["a.mp4", "b.mp4"]):
            pass
    assert first.released and second.released


def test_synthetic_roundtrip(source, tmp_path, monkeypatch):
    info = vc.probe_media(source)
    video, audio = info["video"], info["audio"]
    assert (video["frame_count"], video["width"], video["height"]) == (FRAMES, WIDTH, HEIGHT)
    assert video["fps"] == pytest.approx(FPS)
    assert video["start_time"] == pytest.approx(0.2, abs=0.03)
    assert audio["codec"] == "aac" and audio["start_time"] == pytest.approx(0.0, abs=0.02)
    source_audio_hash = vc.audio_hash(source)
    source_times = vc.video_frame_times(source)
    assert len(source_times) == FRAMES

    processed, skipped = [], []
    out = tmp_path / "result.mp4"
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
            out, frames(), WIDTH, HEIGHT, FPS, audio_source=source,
            offset=vc.video_start(source),
        )
    assert written == FRAMES
    assert skipped == list(OCCLUDED) + list(LOST)
    assert len(processed) == 80

    result = vc.probe_media(out)
    rv, ra = result["video"], result["audio"]
    assert (rv["frame_count"], rv["width"], rv["height"]) == (FRAMES, WIDTH, HEIGHT)
    assert rv["fps"] == pytest.approx(FPS)
    assert rv["start_time"] == pytest.approx(video["start_time"], abs=0.03)
    assert ra["start_time"] == pytest.approx(audio["start_time"], abs=0.02)
    assert ra["duration"] == pytest.approx(audio["duration"], abs=0.06)
    assert vc.audio_hash(out) == source_audio_hash
    result_times = vc.video_frame_times(out)
    assert len(result_times) == FRAMES
    assert max(abs(a - b) for a, b in zip(source_times, result_times, strict=True)) < 0.02
    assert all(result_times[i + 1] > result_times[i] for i in range(FRAMES - 1))

    marks = []
    with vc.open_captures([out]) as [capture]:
        for index in range(FRAMES):
            frame = vc.read_frame(capture, (HEIGHT, WIDTH, 3), index)
            marks.append((target_visible(frame), is_marked(frame)))
    assert all(is_marked for _, is_marked in (marks[i] for i in processed))
    assert not any(is_marked for _, is_marked in (marks[i] for i in skipped))


def test_encode_failure_removes_partial_and_stops_process(source, tmp_path, monkeypatch):
    out = tmp_path / "broken.mp4"
    processes = []
    original = vc.subprocess.Popen

    def track(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(vc.subprocess, "Popen", track)

    def broken():
        yield np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        yield np.zeros((HEIGHT, WIDTH - 1, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="forma"):
        vc.encode_frames(out, broken(), WIDTH, HEIGHT, FPS, source)
    assert not out.exists() and not vc.partial_path(out).exists()
    assert len(processes) == 1 and processes[0].poll() is not None


def test_existing_output_is_not_overwritten(source, tmp_path):
    out = tmp_path / "existing.mp4"
    out.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        vc.encode_frames(out, iter(()), WIDTH, HEIGHT, FPS, source)
    assert out.read_bytes() == b"keep"
