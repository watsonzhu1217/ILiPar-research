"""Relate the single >1 s timestamp gap to attack windows and frozen samples."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "source_phase_summary.json"
SOURCES = ("dos", "fuzzy", "gear", "rpm")


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    with (HERE / "outputs" / "sample_provenance_map.jsonl").open(encoding="utf-8") as stream:
        samples = [json.loads(line) for line in stream]
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    rows = []
    for source in SOURCES:
        anomaly = json.loads((HERE / f"{source}_anomalies.json").read_text(encoding="utf-8"))
        gap_bucket = anomaly["anomalies"].get("gap_gt_1s", {})
        if gap_bucket.get("count") != 1:
            raise RuntimeError(f"Expected one gap >1 second in {source}")
        gap = gap_bucket["first_examples"][0]
        gap_line = int(gap["raw_line"])
        gap_window = (gap_line - 1) // 27 + 1
        last_attack = None
        first_attack = None
        attacks_after_gap = 0
        attack_count = 0
        with (HERE / "outputs" / f"{source}_windows.tsv").open(
                "r", encoding="utf-8", newline="") as stream:
            for window in csv.DictReader(stream, delimiter="\t"):
                if int(window["T_count"]) > 0:
                    number = int(window["global_window"])
                    first_attack = number if first_attack is None else first_attack
                    last_attack = number
                    attack_count += 1
                    attacks_after_gap += int(number >= gap_window)
        selected = [int(row["candidate_window"]["global_window"])
                    for row in samples if row["candidate_window"]["source_id"] == source]
        rows.append({
            "source": source, "gap_raw_line": gap_line,
            "gap_global_window": gap_window, "gap_seconds": gap["delta_s"],
            "first_attack_window": first_attack, "last_attack_window": last_attack,
            "attack_window_count": attack_count, "attack_windows_at_or_after_gap": attacks_after_gap,
            "selected_min_global_window": min(selected),
            "selected_max_global_window": max(selected),
            "selected_all_after_last_T": all(window > last_attack for window in selected),
            "selected_all_after_gap": all(window > gap_window for window in selected),
        })
    report = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\07_window_provenance_validation\phase_boundary_probe.py'",
        "threshold_seconds": 1,
        "interpretation_limit": "A large gap and an all-R tail are temporal structure, not proof of independent acquisition session or cause of model errors.",
        "sources": rows,
    }
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
