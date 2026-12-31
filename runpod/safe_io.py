"""ZIP locales con límites. Descargas de los handlers históricos suspendidas."""

from __future__ import annotations

import ipaddress
import socket
import stat
import tempfile
import urllib.parse
import zipfile
from pathlib import Path

ALLOWED_PORTS = {80, 443}
CHUNK = 1024 * 1024


def _public_address(host: str, port: int) -> None:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError("No se pudo resolver el host") from exc
    if not infos:
        raise ValueError("Host sin direcciones")
    for info in infos:
        address = info[4][0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError as exc:
            raise ValueError("Dirección de host inválida") from exc
        if (
            not ip.is_global
            or ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError("El host resuelve a una dirección no pública")


def validate_public_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Esquema no permitido")
    if not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("URL inválida o con credenciales")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port not in ALLOWED_PORTS:
        raise ValueError("Puerto no permitido")
    _public_address(parsed.hostname, port)
    return url


def download_limited(
    url: str, destination: str | Path, max_bytes: int, timeout: float = 30.0
) -> int:
    """Conserva la firma anterior y rechaza entradas remotas antes de resolver DNS."""
    raise ValueError("Descargas remotas deshabilitadas; usar archivos locales verificados")


def safe_extract_zip(
    zip_path: str | Path,
    destination: str | Path,
    max_files: int = 10_000,
    max_uncompressed: int = 1024**3,
    max_ratio: float = 1000.0,
) -> int:
    """Extrae un ZIP en un directorio nuevo, sin sobrescribir, saltos de ruta ni enlaces."""
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise ValueError("El destino de extracción debe ser nuevo")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp).resolve() / "data"
        root.mkdir(mode=0o700)
        count = _extract(zip_path, root, max_files, max_uncompressed, max_ratio)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        root.rename(dest)
        return count


def _extract(
    zip_path: str | Path, root: Path, max_files: int, max_uncompressed: int, max_ratio: float
) -> int:
    count = 0
    declared = 0
    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()
        if len(infos) > max_files:
            raise ValueError("Demasiados archivos en el ZIP")
        for info in infos:
            count += 1
            if info.flag_bits & 0x1:
                raise ValueError("ZIP cifrado no permitido")
            name = info.filename
            if not name or "\\" in name or name.startswith("/"):
                raise ValueError("Nombre de archivo no permitido")
            parts = Path(name).parts
            if ".." in parts:
                raise ValueError("Ruta fuera del destino")
            target = (root / name).resolve()
            if target != root and root not in target.parents:
                raise ValueError("Ruta fuera del destino")
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError("Enlace simbólico no permitido")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            kind = stat.S_IFMT(mode)
            if kind and kind != stat.S_IFREG:
                raise ValueError("Tipo de archivo no permitido")
            declared += info.file_size
            if declared > max_uncompressed:
                raise ValueError("ZIP demasiado grande descomprimido")
            if (
                info.file_size > 1_000_000
                and info.compress_size > 0
                and info.file_size / info.compress_size > max_ratio
            ):
                raise ValueError("Relación de compresión sospechosa")
            target.parent.mkdir(parents=True, exist_ok=True)
            written = 0
            with archive.open(info) as source, target.open("xb") as sink:
                while True:
                    chunk = source.read(CHUNK)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > info.file_size:
                        raise ValueError("Contenido mayor que el declarado o límite")
                    sink.write(chunk)
            if written != info.file_size:
                raise ValueError("Entrada ZIP incompleta")
    return count
