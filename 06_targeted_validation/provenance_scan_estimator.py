"""Bounded CSV parsing estimate: first 50,000 rows of each of ten files only."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).with_name("scan_estimate_results.json")
ROW_LIMIT = 50_000
FILES = (
    ("raw", "LiPar-main/OriginalDataset/normal.csv"),
    ("raw", "LiPar-main/OriginalDataset/DoS_Attack_dataset.csv"),
    ("raw", "LiPar-main/OriginalDataset/Fuzzy_Attack_dataset.csv"),
    ("raw", "LiPar-main/OriginalDataset/Spoofing_the_drive_gear_dataset.csv"),
    ("raw", "LiPar-main/OriginalDataset/Spoofing_the_RPM_gauge_dataset.csv"),
    ("processed", "LiPar-main/DataProcessing/PreprocessedData/normal_dataset.csv"),
    ("processed", "LiPar-main/DataProcessing/PreprocessedData/DoS_dataset.csv"),
    ("processed", "LiPar-main/DataProcessing/PreprocessedData/Fuzzy_dataset.csv"),
    ("processed", "LiPar-main/DataProcessing/PreprocessedData/Gear_dataset.csv"),
    ("processed", "LiPar-main/DataProcessing/PreprocessedData/RPM_dataset.csv"),
)


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    rows = []
    for kind, relative in FILES:
        path = ROOT / relative
        sampled_bytes = 0
        sampled_rows = 0
        started = time.perf_counter()
        with path.open("rb") as stream:
            for _ in range(ROW_LIMIT):
                line = stream.readline()
                if not line:
                    break
                sampled_bytes += len(line)
                parsed = next(csv.reader((line.decode("utf-8-sig"),)))
                if not parsed:
                    raise ValueError(f"Empty row in {path}")
                sampled_rows += 1
        elapsed = time.perf_counter() - started
        rows.append({"kind": kind, "path": relative, "full_bytes": path.stat().st_size,
                     "sample_rows": sampled_rows, "sample_bytes": sampled_bytes,
                     "sample_seconds": elapsed,
                     "projected_full_read_parse_seconds": elapsed * path.stat().st_size / sampled_bytes})
    data = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\06_targeted_validation\provenance_scan_estimator.py'",
        "method": "csv.reader over at most the first 50,000 binary lines of each file; no full scan, no hashing or output manifest",
        "row_limit_per_file": ROW_LIMIT,
        "files": rows,
        "total_full_bytes": sum(row["full_bytes"] for row in rows),
        "total_sample_bytes": sum(row["sample_bytes"] for row in rows),
        "total_sample_rows": sum(row["sample_rows"] for row in rows),
        "sum_projected_full_read_parse_seconds": sum(row["projected_full_read_parse_seconds"] for row in rows),
        "caution": "Short-prefix cached read only; full scan, timestamp joins, SHA256, directory checks and manifest writes may take much longer.",
    }
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({key: data[key] for key in (
        "total_full_bytes", "total_sample_bytes", "total_sample_rows",
        "sum_projected_full_read_parse_seconds")}, indent=2))


if __name__ == "__main__":
    main()
