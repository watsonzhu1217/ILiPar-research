"""Freeze 1,000 roughly equally spaced corresponding tail rows before PNG reads."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "tail_sample_plan.json"
IDENTITY = HERE / "tail_identity_results.json"
SOURCES = ("dos", "fuzzy", "gear", "rpm")
COUNT = 1000
LOW = 55  # exclude the gap-adjacent 54 raw records
END_MARGIN = 27


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    identity = json.loads(IDENTITY.read_text(encoding="utf-8"))
    for phase in identity["phases"]:
        if any(row["different_raw_line_bytes"] or row["different_csv_fields"]
               for row in phase["comparisons_to_dos"].values()):
            raise RuntimeError("Common tail not established; sampling prohibited")
    starts = {}
    complete_last = {}
    for source in SOURCES:
        summary = json.loads((ROOT / "07_window_provenance_validation" /
                              f"{source}_provenance_summary.json").read_text(encoding="utf-8"))
        anomaly = json.loads((ROOT / "07_window_provenance_validation" /
                              f"{source}_anomalies.json").read_text(encoding="utf-8"))
        starts[source] = int(anomaly["anomalies"]["gap_gt_1s"]["first_examples"][0]["raw_line"])
        complete_last[source] = int(summary["counts"]["complete_windows"]) * 27
    allowed_high = min(complete_last[source] - starts[source] + 1 for source in SOURCES) - END_MARGIN
    anchor_high = allowed_high - 27  # reserve room for boundary-skipping shift
    if anchor_high <= LOW:
        raise RuntimeError("No interior common-tail range")
    positions = []
    for i in range(COUNT):
        candidate = LOW + i * (anchor_high - LOW) // (COUNT - 1)
        # Avoid the first and final message in every source's local 27-row
        # window, in addition to excluding common-tail and file boundaries.
        while candidate <= allowed_high and any(
                (starts[source] + candidate - 2) % 27 in (0, 26)
                for source in SOURCES):
            candidate += 1
        if candidate > allowed_high or (positions and candidate <= positions[-1]):
            raise RuntimeError("Cannot choose 1,000 distinct interior positions")
        positions.append(candidate)
    for source in SOURCES:
        for relative in positions:
            physical = starts[source] + relative - 1
            if physical > complete_last[source] or (physical - 1) % 27 in (0, 26):
                raise AssertionError(f"Window boundary in {source}/{relative}")
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    report = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\08_shared_tail_investigation\build_tail_sample_plan.py'",
        "identity_result": str(IDENTITY.relative_to(ROOT)).replace("\\", "/"),
        "identity_verified_raw_and_processed": True,
        "count": COUNT, "relative_tail_index_base": 1,
        "selection_rule": "For i=0..999 take floor(55+i*(ANCHOR_HIGH-55)/999), then shift forward to first row whose offset is 1..25 in all four local 27-row windows; ANCHOR_HIGH is 54 rows before the earliest last complete-window row, allowing up to 27 rows of boundary skipping. No image/model results consulted.",
        "interior_low": LOW, "anchor_high": anchor_high, "allowed_high": allowed_high,
        "raw_tail_start_physical_line": starts,
        "last_complete_raw_physical_line": complete_last,
        "relative_tail_rows": positions,
    }
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"count": COUNT, "low": LOW, "anchor_high": anchor_high,
                      "allowed_high": allowed_high,
                      "first": positions[0], "middle": positions[COUNT // 2],
                      "last": positions[-1], "starts": starts}, indent=2))


if __name__ == "__main__":
    main()
