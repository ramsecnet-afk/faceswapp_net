"""Pruebas del estimador de costo de RunPod."""

from __future__ import annotations

import contextlib
import io
import unittest

from runpod import cost_estimator


class CostEstimatorTests(unittest.TestCase):
    def test_estimate_cost_formula(self) -> None:
        self.assertEqual(cost_estimator.estimate_cost(3600, 1.0, 2.0), 2.0)
        self.assertAlmostEqual(cost_estimator.estimate_cost(4620, 0.12, 0.44), 0.06776)

    def test_main_prints_report_without_side_effects(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            cost_estimator.main([])
        output = buffer.getvalue()
        self.assertIn("Video: 4620 frames (154.0s @30fps)", output)
        self.assertIn("Modo insightface_only @ 0.04s/frame:", output)
        self.assertIn("RTX 4090", output)
        self.assertIn("[OK <$2]", output)


if __name__ == "__main__":
    unittest.main()
