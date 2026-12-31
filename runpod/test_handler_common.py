"""Pruebas de las utilidades compartidas de los handlers de RunPod."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runpod import handler_common


class HandlerCommonTests(unittest.TestCase):
    def test_validate_person_accepts_names_and_spaces(self) -> None:
        self.assertEqual(handler_common.validate_person("valentina nappi"), "valentina nappi")
        self.assertEqual(handler_common.validate_person("persona 123"), "persona 123")

    def test_validate_person_rejects_invalid_values(self) -> None:
        for value in ("", "../evil", "a/b", "a_b", None, 123):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Identificador"):
                handler_common.validate_person(value)

    def test_reject_remote_downloads(self) -> None:
        for field in ("video_url", "people_url"):
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "Descargas remotas deshabilitadas"),
            ):
                handler_common.reject_remote_downloads({field: "https://example.org/a"})
        handler_common.reject_remote_downloads({})
        handler_common.reject_remote_downloads({"video_url": "", "people_url": None})

    def test_load_config_reads_active_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.yaml"
            config.write_text("runpod:\n  max_budget_dollars: 2.0\n", encoding="utf-8")
            with patch.object(handler_common, "CONFIG_PATH", config):
                self.assertEqual(
                    handler_common.load_config(),
                    {"runpod": {"max_budget_dollars": 2.0}},
                )


if __name__ == "__main__":
    unittest.main()
