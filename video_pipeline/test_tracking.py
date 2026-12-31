"""Pruebas del tracking y la configuración compartida del pipeline de video."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from video_pipeline import config
from video_pipeline.tracking import FaceTracker, FaceTrackerKalman, iou


class IouTests(unittest.TestCase):
    def test_identical_boxes(self) -> None:
        self.assertAlmostEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0, places=4)

    def test_disjoint_and_partial_boxes(self) -> None:
        self.assertEqual(iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 15, 10]), 50 / 150, places=4)


class FaceTrackerTests(unittest.TestCase):
    def test_ema_smoothing_and_new_tracks(self) -> None:
        tracker = FaceTracker()
        first = tracker.update([[0, 0, 10, 10]])
        self.assertEqual(first[0]["bbox"], [0, 0, 10, 10])
        second = tracker.update([[2, 0, 12, 10]])
        self.assertEqual(second[0]["bbox"], [0.8, 0.0, 10.8, 10.0])
        self.assertEqual(second[0]["age"], 0)
        third = tracker.update([[100, 100, 110, 110]])
        self.assertIn(1, third)
        self.assertEqual(third[0]["bbox"], [0.8, 0.0, 10.8, 10.0])

    def test_tracks_expire_after_max_age(self) -> None:
        tracker = FaceTracker(max_age=1)
        tracker.update([[0, 0, 10, 10]])
        tracker.update([])
        self.assertIn(0, tracker.tracks)
        tracker.update([])
        self.assertNotIn(0, tracker.tracks)


class KalmanTrackerTests(unittest.TestCase):
    def test_smooths_bbox_and_kps_and_returns_list(self) -> None:
        tracker = FaceTrackerKalman(alpha=0.5)
        marker = object()
        first = {
            "bbox": [0, 0, 10, 10],
            "kps": [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]],
            "face_obj": marker,
        }
        tracks = tracker.update([first])
        self.assertIsInstance(tracks, list)
        self.assertEqual(tracks[0]["bbox"], [0, 0, 10, 10])
        second = {
            "bbox": [2, 0, 12, 10],
            "kps": [[3, 2], [5, 4], [7, 6], [9, 8], [11, 10]],
            "face_obj": "nuevo",
        }
        tracks = tracker.update([second])
        self.assertEqual(tracks[0]["bbox"], [1.0, 0.0, 11.0, 10.0])
        self.assertEqual(tracks[0]["kps"][0], [2.0, 2.0])
        self.assertEqual(tracks[0]["face_obj"], "nuevo")

    def test_kalman_tracks_expire(self) -> None:
        tracker = FaceTrackerKalman(max_age=0)
        tracker.update([{"bbox": [0, 0, 10, 10], "kps": [[0, 0]] * 5, "face_obj": None}])
        self.assertEqual(tracker.update([]), [])


class ConfigTests(unittest.TestCase):
    def test_default_config_is_generic_and_has_expected_sections(self) -> None:
        cfg = config.load_base_config()
        self.assertEqual(cfg["project"], "faceswapp_net")
        self.assertIn("base_paths", cfg)
        self.assertIn("video", cfg)
        self.assertEqual(cfg["base_paths"]["video_input"], str(config.PROJECT_ROOT / "inputs/video.mp4"))
        self.assertEqual(cfg["base_paths"]["people_dir"], str(config.PROJECT_ROOT / "inputs/people"))

    def test_runtime_overrides_use_explicit_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_file = Path(tmp) / "config.yaml"
            config_file.write_text(
                "base_paths:\n"
                "  people_dir: ./people\n"
                "  video_input: ./video.mp4\n"
                "  output_root: ./out\n",
                encoding="utf-8",
            )
            cfg = config.load_runtime_config(
                config_path=config_file,
                video_path=Path(tmp) / "custom.mp4",
                output_root=Path(tmp) / "custom_out",
            )
            self.assertEqual(cfg["base_paths"]["video_input"], str((Path(tmp) / "custom.mp4").resolve()))
            self.assertEqual(cfg["base_paths"]["output_root"], str((Path(tmp) / "custom_out").resolve()))
            self.assertEqual(cfg["base_paths"]["dataset_root"], str((config.PROJECT_ROOT / "outputs/dataset").resolve()))
            self.assertEqual(cfg["base_paths"]["weights_dir"], str((config.PROJECT_ROOT / "outputs/weights").resolve()))

    def test_runtime_config_defaults_fill_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_file = Path(tmp) / "config.yaml"
            config_file.write_text("base_paths: {}\n", encoding="utf-8")
            cfg = config.load_runtime_config(config_path=config_file)
            self.assertEqual(cfg["base_paths"]["people_dir"], str((config.PROJECT_ROOT / "inputs/people").resolve()))
            self.assertEqual(cfg["base_paths"]["output_root"], str((config.PROJECT_ROOT / "outputs").resolve()))


if __name__ == "__main__":
    unittest.main()
