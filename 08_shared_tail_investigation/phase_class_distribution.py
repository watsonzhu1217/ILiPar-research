"""Summarize attack/normal windows around each descriptive >1 s gap."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "phase_class_results.json"
SOURCES = ("dos", "fuzzy", "gear", "rpm")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    identity = json.loads((HERE / "tail_identity_results.json").read_text(encoding="utf-8"))
    if any(row["different_raw_line_bytes"] for phase in identity["phases"]
           for row in phase["comparisons_to_dos"].values()):
        raise RuntimeError("Shared-tail identity did not pass")
    rows = []
    for source in SOURCES:
        baseline = json.loads((ROOT / "07_window_provenance_validation" /
                               f"{source}_provenance_summary.json").read_text(encoding="utf-8"))
        anomaly = json.loads((ROOT / "07_window_provenance_validation" /
                              f"{source}_anomalies.json").read_text(encoding="utf-8"))
        bucket = anomaly["anomalies"]["gap_gt_1s"]
        if bucket["count"] != 1:
            raise RuntimeError(f"Expected one descriptive gap: {source}")
        gap = bucket["first_examples"][0]
        gap_line = int(gap["raw_line"])
        manifest = ROOT / "07_window_provenance_validation" / "outputs" / f"{source}_windows.tsv"
        if sha256(manifest) != baseline["sha256"]["manifest"]:
            raise RuntimeError(f"Round-07 manifest changed: {source}")
        phases = {key: {"complete_windows": 0, "attack_T_windows": 0, "all_R_windows": 0}
                  for key in ("before_gap", "crosses_gap", "from_gap_to_EOF")}
        with manifest.open("r", encoding="utf-8", newline="") as stream:
            for window in csv.DictReader(stream, delimiter="\t"):
                first = int(window["raw_start_line"])
                last = int(window["raw_end_line"])
                if last < gap_line:
                    stage = "before_gap"
                elif first >= gap_line:
                    stage = "from_gap_to_EOF"
                else:
                    stage = "crosses_gap"
                row = phases[stage]
                row["complete_windows"] += 1
                row["attack_T_windows" if int(window["T_count"]) else "all_R_windows"] += 1
        if sum(row["complete_windows"] for row in phases.values()) != baseline["counts"]["complete_windows"]:
            raise RuntimeError(f"Window totals changed: {source}")
        raw_rows = baseline["counts"]["raw_rows"]
        tail_rows = raw_rows - gap_line + 1
        if tail_rows != identity["expected_tail_rows"]:
            raise RuntimeError(f"Tail length changed: {source}")
        remainder = baseline["counts"]["remainder_rows"]
        rows.append({
            "source": source, "gap_start_raw_physical_line_inclusive": gap_line,
            "gap_seconds": gap["delta_s"], "gap_first_message_offset_in_27_window": (gap_line - 1) % 27,
            "raw_rows_from_gap_to_EOF": tail_rows,
            "phase_boundary_is_descriptive_not_verified_session": True,
            "phases": phases,
            "trailing_incomplete_rows": remainder,
            "trailing_incomplete_rows_stage": "from_gap_to_EOF",
            "raw_rows_total": raw_rows,
            "raw_rows_before_gap": gap_line - 1,
        })
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    report = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\08_shared_tail_investigation\phase_class_distribution.py'",
        "source_manifests": "round-07 ignored outputs/{source}_windows.tsv; SHA-256 checked against tracked summaries",
        "shared_tail_sequence_copies": 4,
        "corresponding_raw_rows_per_copy": identity["expected_tail_rows"],
        "cross_source_redundant_row_observations": identity["expected_tail_rows"] * 3,
        "sources": rows,
    }
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
