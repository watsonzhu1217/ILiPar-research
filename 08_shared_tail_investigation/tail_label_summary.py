"""Check whether every row of the proven common suffix is normal-labelled."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "tail_label_results.json"


def scan(path: Path, start_physical: int, is_raw: bool) -> dict:
    counts = {}
    first_timestamp = None
    last_timestamp = None
    rows = 0
    first_fields = None
    last_fields = None
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for physical_line, text in enumerate(stream, 1):
            if physical_line < start_physical:
                continue
            fields = next(csv.reader((text,)))
            rows += 1
            if is_raw:
                if len(fields) not in (6, 12):
                    raise ValueError(f"Unexpected raw field count at {path}:{physical_line}: {len(fields)}")
            elif len(fields) != 10:
                raise ValueError(f"Unexpected processed field count at {path}:{physical_line}: {len(fields)}")
            label = fields[-1].strip()
            if label not in ("R", "T"):
                raise ValueError(f"Unexpected label at {path}:{physical_line}: {label!r}")
            counts[label] = counts.get(label, 0) + 1
            if first_fields is None:
                first_fields = len(fields)
                first_timestamp = fields[0] if is_raw else None
            last_fields = len(fields)
            if is_raw:
                last_timestamp = fields[0]
    return {"rows": rows, "label_counts": counts,
            "first_timestamp_if_raw": first_timestamp,
            "last_timestamp_if_raw": last_timestamp,
            "first_field_count": first_fields, "last_field_count": last_fields}


def main() -> None:
    identity = json.loads((HERE / "tail_identity_results.json").read_text(encoding="utf-8"))
    if any(row["different_csv_fields"] for phase in identity["phases"]
           for row in phase["comparisons_to_dos"].values()):
        raise RuntimeError("Common suffix identity not verified")
    start = identity["phases"][0]["sources"]["dos"]["start_physical_line_inclusive"]
    raw = scan(ROOT / "LiPar-main" / "OriginalDataset" / "DoS_Attack_dataset.csv", start, True)
    processed = scan(ROOT / "LiPar-main" / "DataProcessing" / "PreprocessedData" /
                     "DoS_dataset.csv", start + 1, False)
    if raw["rows"] != 891068 or processed["rows"] != 891068:
        raise RuntimeError("Unexpected suffix length")
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    report = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\08_shared_tail_investigation\tail_label_summary.py'",
        "scope": "DoS suffix only; four-source raw and processed byte identity proved by tail_identity_results.json",
        "raw_tail": raw, "processed_tail": processed,
        "all_processed_rows_R": processed["label_counts"] == {"R": 891068},
    }
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != report:
            raise RuntimeError(f"Existing result differs; refusing to overwrite {OUTPUT}")
        print("Verified existing result with explicit labels from every raw and processed row")
        return
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
