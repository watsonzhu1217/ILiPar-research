"""List intended Git candidates without invoking Git or traversing dataset trees."""

from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "00_project_control" / "GIT_CANDIDATES.tsv"
ROOTS = (
    "LiPar-main", "LiPar-main_new", "00_project_control",
    "01_legacy_audit", "02_reproduction_plan", "03_dwpar_smoke",
    "04_data_split_audit",
)
EXCLUDED_DIRS = {
    ".git", ".idea", ".pytest_cache", "__pycache__", ".mypy_cache",
    ".ruff_cache", "OriginalDataset", "PreprocessedData",
    "data_sequential_img", "weight_res_seq", "checkpoints", "runs",
    "logs", "outputs", "results",
}
ALLOWED_SUFFIXES = {".py", ".md", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".json"}


def allowed(path: Path) -> bool:
    return (path.suffix.lower() in ALLOWED_SUFFIXES or
            path.name.startswith(("README", "requirements", "constraints")) and
            path.suffix.lower() in {"", ".txt"})


def main() -> None:
    items = [ROOT / ".gitignore", ROOT / ".gitattributes",
             ROOT / "dwpar_smoke_test.py"]
    for relative in ROOTS:
        for current, dirs, files in os.walk(ROOT / relative):
            dirs[:] = [name for name in dirs if name not in EXCLUDED_DIRS]
            for name in files:
                path = Path(current) / name
                if allowed(path):
                    items.append(path)

    rows = sorted({path.relative_to(ROOT).as_posix(): path.stat().st_size
                   for path in items}.items())
    lines = ["relative_path\tbytes"]
    lines.extend(f"{name}\t{size}" for name, size in rows)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"candidate count: {len(rows)}")
    print(f"candidate total bytes: {sum(size for _, size in rows)}")
    print(f"largest candidate: {max(rows, key=lambda row: row[1])}")
    print(f"list: {OUTPUT}")


if __name__ == "__main__":
    main()
