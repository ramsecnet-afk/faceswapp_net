"""Pruebas sin red ni proveedor real para los puntos de entrada históricos."""

import ast
import runpy
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


class SuspensionTests(unittest.TestCase):
    def test_launcher_cannot_erase_state_or_contact_provider(self):
        tree = ast.parse(Path(__file__).with_name("runpod_faceswap.py").read_text())
        calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        self.assertNotIn("STATE.unlink", calls)
        self.assertNotIn("urllib.request.urlopen", calls)
        self.assertTrue(any(isinstance(n, ast.Raise) for n in tree.body))

    def test_handlers_reject_remote_requests_before_loading_config(self):
        for name in ("handler.py", "handler_full.py"):
            modules = {key: MagicMock() for key in ("runpod", "cv2", "yaml")}
            with patch.dict("sys.modules", modules):
                scope = runpy.run_path(str(Path(__file__).with_name(name)))
            for field in ("people_url", "video_url"):
                with (
                    self.subTest(name=name, field=field),
                    patch("builtins.open", side_effect=AssertionError("Acceso prematuro")),
                    self.assertRaises(ValueError),
                ):
                    scope["handler"]({"input": {field: "https://example.org/a"}})
