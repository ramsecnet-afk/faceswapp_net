"""Pruebas de E/S segura sin red ni dependencias del proyecto."""

from __future__ import annotations

import socket
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from runpod.safe_io import download_limited, safe_extract_zip, validate_public_url


def _fake_dns(address: str):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443))]


class SafeUrlTests(unittest.TestCase):
    def test_download_disabled_before_dns(self) -> None:
        with patch("socket.getaddrinfo", return_value=[]) as dns:
            with self.assertRaisesRegex(ValueError, "deshabilitadas"):
                download_limited("https://example.org/a", "unused", 10)
            dns.assert_not_called()

    def test_rejects_scheme_credentials_and_ports(self) -> None:
        for url in (
            "file:///etc/passwd",
            "ftp://example.com/x",
            "http://user:pass@example.com/x",
            "http://example.com:8080/x",
        ):
            with self.assertRaises(ValueError):
                validate_public_url(url)

    def test_rejects_private_and_loopback(self) -> None:
        for address in ("127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "192.168.1.1"):
            with (
                patch("socket.getaddrinfo", return_value=_fake_dns(address)),
                self.assertRaises(ValueError),
            ):
                validate_public_url("https://example.com/video.mp4")

    def test_accepts_public_address(self) -> None:
        with patch("socket.getaddrinfo", return_value=_fake_dns("93.184.216.34")):
            self.assertEqual(
                validate_public_url("https://example.com/video.mp4"),
                "https://example.com/video.mp4",
            )


class SafeZipTests(unittest.TestCase):
    def test_exact_limit_and_relative_path(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            base = Path(tmp)
            with zipfile.ZipFile(base / "ok.zip", "w") as archive:
                archive.writestr("a", b"12")
                archive.writestr("b", b"34")
            self.assertEqual(safe_extract_zip(base / "ok.zip", base / "out", max_uncompressed=4), 2)
            self.assertEqual((base / "out/b").read_bytes(), b"34")

    def test_late_failure_keeps_destination_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with zipfile.ZipFile(base / "bad.zip", "w") as archive:
                archive.writestr("a", b"1")
                archive.writestr("b", b"2345")
            with self.assertRaises(ValueError):
                safe_extract_zip(base / "bad.zip", base / "out", max_uncompressed=4)
            self.assertEqual(list(base.iterdir()), [base / "bad.zip"])

    def test_rejects_traversal_and_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            bad = base / "bad.zip"
            with zipfile.ZipFile(bad, "w") as archive:
                archive.writestr("../evil.txt", "x")
            with self.assertRaises(ValueError):
                safe_extract_zip(bad, base / "out1")
            self.assertFalse((base / "evil.txt").exists())
            link = base / "link.zip"
            with zipfile.ZipFile(link, "w") as archive:
                info = zipfile.ZipInfo("link")
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(info, "/etc/passwd")
            with self.assertRaises(ValueError):
                safe_extract_zip(link, base / "out2")

    def test_rejects_oversize_and_extracts_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            good = base / "good.zip"
            with zipfile.ZipFile(good, "w") as archive:
                archive.writestr("folder/file.txt", "hola")
            with self.assertRaises(ValueError):
                safe_extract_zip(good, base / "too_small", max_uncompressed=1)
            safe_extract_zip(good, base / "clean")
            self.assertEqual((base / "clean/folder/file.txt").read_text(), "hola")


if __name__ == "__main__":
    unittest.main()
