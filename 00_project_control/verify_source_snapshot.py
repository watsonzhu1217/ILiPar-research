"""Verify source ZIP entries and SHA-256 values against the local manifest."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "00_project_control"
ZIP = CONTROL / "source_snapshot_2026-11-24.zip"
MANIFEST = CONTROL / "SOURCE_SNAPSHOT_MANIFEST.md"
ROW = re.compile(r"^\| `([^`]+)` \| (\d+) \| `([0-9a-f]{64})` \|$")


def main() -> None:
    manifest = MANIFEST.read_bytes()
    records = [match.groups() for line in manifest.decode("utf-8").splitlines()
               if (match := ROW.fullmatch(line))]
    with zipfile.ZipFile(ZIP) as archive:
        assert archive.testzip() is None
        assert archive.read("00_project_control/SOURCE_SNAPSHOT_MANIFEST.md") == manifest
        expected = {path for path, _, _ in records}
        expected.add("00_project_control/SOURCE_SNAPSHOT_MANIFEST.md")
        assert set(archive.namelist()) == expected
        for relative, size, digest in records:
            packed = archive.read(relative)
            assert len(packed) == int(size)
            assert hashlib.sha256(packed).hexdigest() == digest
            assert packed == (ROOT / relative).read_bytes()
    print(f"verified source files: {len(records)}")
    print(f"ZIP bytes: {ZIP.stat().st_size}")
    print(f"ZIP SHA-256: {hashlib.sha256(ZIP.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
