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
    """Raised when a vendored file is missing, unlisted or corrupted."""


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(manifest_path: Path | None = None) -> dict[str, str]:
    """Parse a sha256sum-style manifest into ``{filename: digest}``.

    Blank lines and ``#`` comments are ignored. A missing manifest reads as empty.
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
            raise SourceError(f"malformed manifest line in {path}: {line!r}")
        digest = parts[0].lower()
        filename = parts[1].strip().lstrip("*")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise SourceError(f"malformed digest in {path}: {line!r}")
        entries[filename] = digest
    return entries


def expected_sha256(filename: str, manifest_path: Path | None = None) -> str:
    """Digest recorded for ``filename`` in the manifest."""
    path = manifest_path or (DATA_DIR / MANIFEST_NAME)
    entries = read_manifest(path)
    try:
        return entries[filename]
    except KeyError:
        raise SourceError(f"{filename} is not listed in {path}") from None


@dataclass(frozen=True)
class VendoredFile:
    """A raw file committed to the repository and checked against the manifest."""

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
            raise SourceError(f"vendored file not found: {self.path}")
        return sha256_file(self.path)

    def verify(self) -> str:
        """Check the file against its manifest entry and return the digest."""
        expected = expected_sha256(self.filename, self.manifest_path)
        actual = self.digest()
        if actual != expected:
            raise SourceError(
                f"checksum mismatch for {self.path}: "
                f"expected {expected}, got {actual}"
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
        """Split the file into rows of raw string fields.

        ``delimiter=None`` splits on arbitrary whitespace.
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
        """Parse a CSV file with a header row, honouring quoted fields.

        Returns ``(header, rows)``; the header is empty when the file has no
        header row.
        """
        reader = csv.reader(io.StringIO(self.read_text(encoding=encoding)))
        rows = [row for row in reader if row]
        if not rows:
            return [], []
        return rows[0], rows[1:]
