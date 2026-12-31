import unittest

import numpy as np


class ReviewTests(unittest.TestCase):
    def test_identity_reference_prevents_weighting_by_norm(self) -> None:
        import review_video

        center = review_video.prototype(np.array([[1.0, 0.0], [0.0, 10.0]]))
        np.testing.assert_allclose(center, [2**-0.5, 2**-0.5], atol=1e-6)

    def test_color_rejects_green_despite_equal_brightness(self) -> None:
        import review_video

        face = np.full((64, 64, 3), 120, dtype=np.uint8)
        green = face.copy()
        green[10:32, 10:32] = (80, 160, 120)
        self.assertGreater(review_video.chroma_error(face, green), 20)
        self.assertAlmostEqual(review_video.chroma_error(face, face + 30), 0.0)

    def test_motion_detects_freeze_with_moving_target(self) -> None:
        import review_video

        dark = np.zeros((32, 32), np.uint8)
        light = dark + 100
        self.assertTrue(review_video.frozen(dark, light, light, light))
        self.assertFalse(review_video.frozen(dark, dark, light, light))
        self.assertFalse(review_video.frozen(dark, light, dark, light))
