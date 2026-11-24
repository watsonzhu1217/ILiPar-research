"""Build a small, byte-preserving source ZIP from explicit source directories.

Run once from any cwd. This script never reads datasets, weights or environments.
It refuses to replace an existing ZIP or manifest.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "00_project_control"
ZIP_PATH = CONTROL / "source_snapshot_2026-11-24.zip"
MANIFEST_PATH = CONTROL / "SOURCE_SNAPSHOT_MANIFEST.md"

SOURCE_DIRS = (
    "LiPar-main/DWParNet",
    "LiPar-main/STParNet",
    "LiPar-main/DataProcessing",
    "LiPar-main/ResouceAdaptationModel",
    "LiPar-main/new/DW_new",
    "LiPar-main/new/ST_new",
    "LiPar-main_new/LiPar-main/DWParNet",
    "LiPar-main_new/LiPar-main/STParNet",
    "LiPar-main_new/LiPar-main/DataProcessing",
    "LiPar-main_new/LiPar-main/ResouceAdaptationModel",
)
EXTRA_FILES = (
    "LiPar-main/new/algorithm_new.py",
    "LiPar-main/test_for_all.py",
    "LiPar-main/test_model_DW.py",
    "LiPar-main/test_model_ST.py",
    "LiPar-main/README.md",
    "LiPar-main/README_new.md",
    "LiPar-main_new/LiPar-main/README_new.md",
    "dwpar_smoke_test.py",
    "04_data_split_audit/data_audit_probe.py",
    "00_project_control/build_source_snapshot.py",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    if ZIP_PATH.exists() or MANIFEST_PATH.exists():
        raise FileExistsError("Snapshot ZIP or manifest already exists; refusing overwrite")

    selected = set(EXTRA_FILES)
    for directory in SOURCE_DIRS:
        selected.update(
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / directory).glob("*.py")
            if path.is_file()
        )

    entries: list[tuple[str, bytes]] = []
    for relative in sorted(selected):
        path = ROOT / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked source: {relative}")
        if path.suffix.lower() not in {".py", ".md"}:
            raise ValueError(f"Unexpected source extension: {relative}")
        payload = path.read_bytes()
        if len(payload) > 1_000_000:
            raise ValueError(f"Source exceeds 1 MB safety cap: {relative}")
        entries.append((relative, payload))

    total = sum(len(payload) for _, payload in entries)
    lines = [
        "# SOURCE_SNAPSHOT_MANIFEST",
        "",
        "只含以下原始相对路径的源码与 README；不含数据、权重、环境或历史压缩包。",
        "构建脚本：`00_project_control/build_source_snapshot.py`。",
        f"文件数：{len(entries)}；未压缩源码字节数：{total}。",
        "",
        "| 相对路径 | 字节数 | SHA-256 |",
        "|---|---:|---|",
    ]
    lines.extend(
        f"| `{relative}` | {len(payload)} | `{sha256(payload)}` |"
        for relative, payload in entries
    )
    lines += [
        "",
        "SHA-256 按源码原始字节计算；ZIP 中以相同字节保存，不修改源码。",
        "此清单本身也放在 ZIP 的 `00_project_control/` 路径下。",
        "",
    ]
    manifest = "\n".join(lines).encode("utf-8")

    with zipfile.ZipFile(ZIP_PATH, "x", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as archive:
        for relative, payload in entries:
            archive.writestr(relative, payload)
        archive.writestr("00_project_control/SOURCE_SNAPSHOT_MANIFEST.md", manifest)

    MANIFEST_PATH.write_bytes(manifest)
    print(f"ZIP: {ZIP_PATH}")
    print(f"ZIP bytes: {ZIP_PATH.stat().st_size}")
    print(f"ZIP SHA-256: {sha256(ZIP_PATH.read_bytes())}")
    print(f"Source files: {len(entries)}, source bytes: {total}")


if __name__ == "__main__":
    main()
