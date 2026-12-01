"""Strict streaming identity check of four attack-source suffixes.

For each source read from byte 0 once, verify the full-file SHA-256 against
round 07, then hash and compare the suffix beginning at the recorded gap row.
Only small summaries are tracked; any mismatch details go to ignored outputs/.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "tail_identity_results.json"
DETAILS = HERE / "outputs" / "tail_first_differences.jsonl"
SOURCES = ("dos", "fuzzy", "gear", "rpm")
SAMPLE_POSITIONS = (1, 445_534, 891_068)  # first, central, final suffix records
EXPECTED_TAIL_ROWS = 891_068


class TailStream:
    def __init__(self, path: Path, start_line: int):
        self.path = path
        self.start_line = start_line
        self.stream = path.open("rb")
        self.full_hash = hashlib.sha256()
        self.tail_byte_hash = hashlib.sha256()
        self.tail_fields_hash = hashlib.sha256()
        self.full_line_count = 0
        self.tail_line_count = 0
        self.tail_byte_count = 0
        self.field_count_histogram = {}

    def __iter__(self):
        for raw_line in self.stream:
            self.full_line_count += 1
            self.full_hash.update(raw_line)
            if self.full_line_count < self.start_line:
                continue
            self.tail_line_count += 1
            self.tail_byte_count += len(raw_line)
            self.tail_byte_hash.update(raw_line)
            text = raw_line.decode("utf-8-sig").rstrip("\r\n")
            fields = next(csv.reader((text,)))
            self.field_count_histogram[str(len(fields))] = self.field_count_histogram.get(str(len(fields)), 0) + 1
            canonical = json.dumps(fields, ensure_ascii=False, separators=(",", ":")) + "\n"
            self.tail_fields_hash.update(canonical.encode("utf-8"))
            yield raw_line, fields

    def close(self):
        self.stream.close()

    def stats(self, expected_full_hash: str) -> dict:
        actual_full = self.full_hash.hexdigest()
        return {
            "path": str(self.path.relative_to(ROOT)).replace("\\", "/"),
            "start_physical_line_inclusive": self.start_line,
            "full_line_count": self.full_line_count,
            "full_sha256": actual_full,
            "full_sha_matches_round07": actual_full == expected_full_hash,
            "tail_line_count": self.tail_line_count,
            "tail_bytes": self.tail_byte_count,
            "tail_byte_sha256": self.tail_byte_hash.hexdigest(),
            "tail_csv_field_sequence_sha256": self.tail_fields_hash.hexdigest(),
            "csv_field_count_histogram": self.field_count_histogram,
        }


def component_equal(a: list[str], b: list[str], phase: str) -> dict:
    if phase == "raw":
        return {
            "timestamp": a[:1] == b[:1], "can_id": a[1:2] == b[1:2],
            "dlc": a[2:3] == b[2:3], "data_bytes": a[3:-1] == b[3:-1],
            "label": a[-1:] == b[-1:], "field_count": len(a) == len(b),
        }
    return {
        "can_id": a[:1] == b[:1], "data_bytes": a[1:9] == b[1:9],
        "label": a[9:10] == b[9:10], "field_count": len(a) == len(b),
    }


def compare_phase(phase: str, details_stream) -> dict:
    summaries = {source: json.loads((ROOT / "07_window_provenance_validation" /
                                     f"{source}_provenance_summary.json").read_text(encoding="utf-8"))
                 for source in SOURCES}
    streams = {}
    for source in SOURCES:
        summary = summaries[source]
        raw_gap_line = json.loads((ROOT / "07_window_provenance_validation" /
                                   f"{source}_anomalies.json").read_text(encoding="utf-8"))[
                                       "anomalies"]["gap_gt_1s"]["first_examples"][0]["raw_line"]
        if phase == "raw":
            path = ROOT / summary["raw_csv"]
            start = int(raw_gap_line)
        else:
            path = ROOT / summary["processed_csv"]
            start = int(raw_gap_line) + 1  # processed CSV physical line 1 is header
        streams[source] = TailStream(path, start)
    comparisons = {source: {
        "compared_rows": 0, "equal_raw_line_bytes": 0, "different_raw_line_bytes": 0,
        "equal_csv_fields": 0, "different_csv_fields": 0,
        "first_byte_difference_relative_line": None,
        "first_field_difference_relative_line": None,
        "component_difference_counts": {}, "checkpoints": {},
    } for source in SOURCES if source != "dos"}
    try:
        for relative_line, records in enumerate(itertools.zip_longest(
                *(iter(streams[source]) for source in SOURCES)), 1):
            reference = records[0]
            for index, source in enumerate(SOURCES[1:], 1):
                current = records[index]
                row = comparisons[source]
                row["compared_rows"] += 1
                byte_equal = reference is not None and current is not None and reference[0] == current[0]
                field_equal = reference is not None and current is not None and reference[1] == current[1]
                row["equal_raw_line_bytes" if byte_equal else "different_raw_line_bytes"] += 1
                row["equal_csv_fields" if field_equal else "different_csv_fields"] += 1
                if not byte_equal and row["first_byte_difference_relative_line"] is None:
                    row["first_byte_difference_relative_line"] = relative_line
                if not field_equal and row["first_field_difference_relative_line"] is None:
                    row["first_field_difference_relative_line"] = relative_line
                    details_stream.write(json.dumps({
                        "phase": phase, "source": source, "relative_line": relative_line,
                        "reference_present": reference is not None, "other_present": current is not None,
                        "reference_line_sha256": None if reference is None else hashlib.sha256(reference[0]).hexdigest(),
                        "other_line_sha256": None if current is None else hashlib.sha256(current[0]).hexdigest(),
                    }) + "\n")
                if reference is not None and current is not None:
                    parts = component_equal(reference[1], current[1], phase)
                    for key, same in parts.items():
                        if not same:
                            row["component_difference_counts"][key] = row["component_difference_counts"].get(key, 0) + 1
                else:
                    row["component_difference_counts"]["missing_record"] = row[
                        "component_difference_counts"].get("missing_record", 0) + 1
                if relative_line in SAMPLE_POSITIONS:
                    row["checkpoints"][str(relative_line)] = {
                        "bytes_equal": byte_equal, "csv_fields_equal": field_equal,
                        "components_equal": None if reference is None or current is None else
                        component_equal(reference[1], current[1], phase),
                    }
    finally:
        for stream in streams.values():
            stream.close()
    sources = {}
    for source, stream in streams.items():
        summary = summaries[source]
        expected_hash = summary["sha256"]["raw_csv" if phase == "raw" else "processed_csv"]
        sources[source] = stream.stats(expected_hash)
    return {"phase": phase, "sources": sources, "comparisons_to_dos": comparisons}


def main() -> None:
    if OUTPUT.exists() or DETAILS.exists():
        raise FileExistsError("Refusing to overwrite earlier identity check")
    DETAILS.parent.mkdir(exist_ok=True)
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    with DETAILS.open("w", encoding="utf-8", newline="\n") as detail_stream:
        phases = [compare_phase(phase, detail_stream) for phase in ("raw", "processed")]
    for phase in phases:
        for source, row in phase["sources"].items():
            if not row["full_sha_matches_round07"] or row["tail_line_count"] != EXPECTED_TAIL_ROWS:
                raise RuntimeError(f"Full hash or tail row count changed for {phase}/{source}")
        for source, row in phase["comparisons_to_dos"].items():
            if row["compared_rows"] != EXPECTED_TAIL_ROWS:
                raise RuntimeError(f"Comparison row count changed for {phase}/{source}")
    report = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\08_shared_tail_investigation\tail_identity_probe.py'",
        "expected_tail_rows": EXPECTED_TAIL_ROWS,
        "checkpoint_positions_1_based": list(SAMPLE_POSITIONS),
        "canonicalization": "CSV parse each physical line, serialize field string array as compact UTF-8 JSON plus LF; preserves field text, discards CSV quoting and line-ending differences",
        "details_path": str(DETAILS.relative_to(ROOT)).replace("\\", "/"),
        "details_sha256": hashlib.sha256(DETAILS.read_bytes()).hexdigest(),
        "phases": phases,
    }
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"git_head": commit, "phases": [{
        "phase": row["phase"],
        "tail_hashes": {source: item["tail_byte_sha256"] for source, item in row["sources"].items()},
        "mismatches_to_dos": {source: {"bytes": cmp["different_raw_line_bytes"],
                                       "fields": cmp["different_csv_fields"],
                                       "first_field": cmp["first_field_difference_relative_line"]}
                              for source, cmp in row["comparisons_to_dos"].items()},
    } for row in phases]}, indent=2))


if __name__ == "__main__":
    main()
