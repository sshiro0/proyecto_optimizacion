"""Lectura de los archivos raw almacenados, con suma de verificación en cada lectura.

Los archivos de ``datasets/data`` están versionados en el repositorio y
``SHA256SUMS`` registra el resumen de cada uno. Ningún provider toca ese
directorio directamente: pasa por :class:`VendoredFile`, que verifica el archivo
contra el manifiesto antes de entregar sus bytes, y falla con claridad cuando
el archivo falta, ha cambiado o no está en la lista.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from .base import DatasetError

DATA_DIR = Path(__file__).resolve().parent / "data"
MANIFEST_NAME = "SHA256SUMS"


class SourceError(DatasetError):
    """Se lanza cuando un archivo almacenado falta, no está en la lista o corrupto."""


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(manifest_path: Path | None = None) -> dict[str, str]:
    """Analiza un manifiesto con formato sha256sum en ``{filename: digest}``.

    Las líneas en blanco y los comentarios ``#`` se ignoran. Un manifiesto
    ausente se lee como vacío.
    """
    path = manifest_path or (DATA_DIR / MANIFEST_NAME)
    entries: dict[str, str] = {}
    if not path.exists():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(maxsplit=1)
        if len(parts) != 2:
            raise SourceError(f"línea de manifiesto mal formada en {path}: {line!r}")
        digest = parts[0].lower()
        filename = parts[1].strip().lstrip("*")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise SourceError(f"resumen mal formado en {path}: {line!r}")
        entries[filename] = digest
    return entries


def expected_sha256(filename: str, manifest_path: Path | None = None) -> str:
    """Resumen registrado para ``filename`` en el manifiesto."""
    path = manifest_path or (DATA_DIR / MANIFEST_NAME)
    entries = read_manifest(path)
    try:
        return entries[filename]
    except KeyError:
        raise SourceError(f"{filename} no está en la lista de {path}") from None


@dataclass(frozen=True)
class VendoredFile:
    """Un archivo raw versionado en el repositorio y verificado contra el manifiesto."""

    filename: str
    description: str = ""
    directory: Path = DATA_DIR

    @property
    def path(self) -> Path:
        return self.directory / self.filename

    @property
    def manifest_path(self) -> Path:
        return self.directory / MANIFEST_NAME

    def digest(self) -> str:
        if not self.path.exists():
            raise SourceError(f"archivo almacenado no encontrado: {self.path}")
        return sha256_file(self.path)

    def verify(self) -> str:
        """Comprueba el archivo contra el manifiesto y devuelve el resumen."""
        expected = expected_sha256(self.filename, self.manifest_path)
        actual = self.digest()
        if actual != expected:
            raise SourceError(
                f"suma de verificación discrepante para {self.path}: "
                f"se esperaba {expected}, se obtuvo {actual}"
            )
        return actual

    def read_bytes(self) -> bytes:
        self.verify()
        return self.path.read_bytes()

    def read_text(self, encoding: str = "utf-8") -> str:
        raw = self.read_bytes()
        if self.filename.endswith(".gz"):
            raw = gzip.decompress(raw)
        return raw.decode(encoding)

    def read_rows(
        self,
        *,
        delimiter: str | None = ",",
        header: bool = False,
        encoding: str = "utf-8",
    ) -> list[list[str]]:
        """Divide el archivo en filas de campos de texto sin procesar.

        ``delimiter=None`` divide por cualquier espacio en blanco.
        """
        rows: list[list[str]] = []
        for line in self.read_text(encoding=encoding).splitlines():
            if not line.strip():
                continue
            if delimiter is None:
                row = line.split()
            else:
                row = [field.strip() for field in line.split(delimiter)]
            rows.append(row)
        if header and rows:
            rows = rows[1:]
        return rows

    def read_csv(self, *, encoding: str = "utf-8") -> tuple[list[str], list[list[str]]]:
        """Analiza un archivo CSV con encabezado y campos entre comillas.

        Devuelve ``(header, rows)``; el encabezado queda vacío cuando el archivo
        no tiene fila de encabezado.
        """
        reader = csv.reader(io.StringIO(self.read_text(encoding=encoding)))
        rows = [row for row in reader if row]
        if not rows:
            return [], []
        return rows[0], rows[1:]
