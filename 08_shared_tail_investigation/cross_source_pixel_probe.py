"""Compare historical PNG pixels for 1,000 corresponding common-tail messages.

All inputs are read-only. The plan is frozen by build_tail_sample_plan.py.
Per-sample details are written to ignored outputs/; summary stays small.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
PLAN = HERE / "tail_sample_plan.json"
IDENTITY = HERE / "tail_identity_results.json"
OUTPUT = HERE / "cross_source_pixel_results.json"
DETAILS = HERE / "outputs" / "cross_source_pixel_samples.jsonl"
SOURCES = ("dos", "fuzzy", "gear", "rpm")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def selected_csv_rows(path: Path, start_physical_line: int, positions: list[int]) -> dict[int, list[str]]:
    targets = {start_physical_line + relative - 1: relative for relative in positions}
    found = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for physical_line, raw_line in enumerate(stream, 1):
            relative = targets.get(physical_line)
            if relative is not None:
                found[relative] = next(csv.reader((raw_line,)))
                if len(found) == len(positions):
                    break
    if len(found) != len(positions):
        raise RuntimeError(f"Could not read all selected rows in {path}")
    return found


def selected_windows(source: str, starts: dict, positions: list[int]) -> dict[int, dict]:
    desired = {(starts[source] + relative - 2) // 27 + 1 for relative in positions}
    found = {}
    path = ROOT / "07_window_provenance_validation" / "outputs" / f"{source}_windows.tsv"
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            number = int(row["global_window"])
            if number in desired:
                found[number] = row
                if len(found) == len(desired):
                    break
    if len(found) != len(desired):
        raise RuntimeError(f"Missing selected windows in {source}")
    return found


def extract_nine_pixels(path: Path, offset: int) -> list[int]:
    with Image.open(path) as image:
        if image.size != (9, 9):
            raise ValueError(f"Unexpected PNG dimensions: {path}")
        encoded = image.convert("RGB").tobytes()
    if len(encoded) != 243:
        raise ValueError(f"Unexpected RGB byte count: {path}")
    return list(encoded[offset * 9:(offset + 1) * 9])


def main() -> None:
    if OUTPUT.exists() or DETAILS.exists():
        raise FileExistsError("Refusing to overwrite prior pixel comparison")
    plan_bytes = PLAN.read_bytes()
    plan = json.loads(plan_bytes)
    identity = json.loads(IDENTITY.read_text(encoding="utf-8"))
    if len(plan["relative_tail_rows"]) != 1000:
        raise ValueError("Expected 1,000 frozen positions")
    if any(row["different_csv_fields"] for phase in identity["phases"]
           for row in phase["comparisons_to_dos"].values()):
        raise RuntimeError("Tail field identity is not established")
    positions = plan["relative_tail_rows"]
    starts = plan["raw_tail_start_physical_line"]
    processed_rows = {}
    window_maps = {}
    summaries = {}
    for source in SOURCES:
        summary = json.loads((ROOT / "07_window_provenance_validation" /
                              f"{source}_provenance_summary.json").read_text(encoding="utf-8"))
        if summary["status"] != "passed":
            raise RuntimeError(f"Round-07 source failed: {source}")
        summaries[source] = summary
        processed_rows[source] = selected_csv_rows(ROOT / summary["processed_csv"],
                                                   starts[source] + 1, positions)
        window_maps[source] = selected_windows(source, starts, positions)
    raw_dos = selected_csv_rows(ROOT / summaries["dos"]["raw_csv"], starts["dos"], positions)
    metrics = [{"feature": j, "all_four_equal_count": 0, "sum_range": 0, "max_range": 0,
                "pairwise_vs_dos": {source: {"equal_count": 0, "sum_abs_difference": 0,
                                             "max_abs_difference": 0} for source in SOURCES[1:]}}
               for j in range(9)]
    sample_records = []
    processed_mismatch_samples = 0
    all_nine_pixel_equal = 0
    for relative in positions:
        reference_fields = processed_rows["dos"][relative]
        if len(reference_fields) != 10:
            raise RuntimeError(f"Wrong processed field count at {relative}")
        processed_equal = all(processed_rows[source][relative] == reference_fields
                              for source in SOURCES[1:])
        processed_mismatch_samples += int(not processed_equal)
        if not processed_equal:
            raise RuntimeError(f"Selected processed row differs at relative tail row {relative}")
        raw_fields = raw_dos[relative]
        if raw_fields[-1] != "R" or reference_fields[-1] != "R":
            raise RuntimeError(f"Expected an all-R common-tail message at {relative}")
        source_rows = {}
        for source in SOURCES:
            physical_line = starts[source] + relative - 1
            global_window = (physical_line - 1) // 27 + 1
            offset = (physical_line - 1) % 27
            if offset in (0, 26) or physical_line > plan["last_complete_raw_physical_line"][source]:
                raise RuntimeError(f"Plan selected a boundary/incomplete window: {source}/{relative}")
            window = window_maps[source][global_window]
            if not int(window["raw_start_line"]) <= physical_line <= int(window["raw_end_line"]):
                raise RuntimeError(f"Raw row/window mismatch: {source}/{relative}")
            if int(window["T_count"]) or int(window["R_count"]) != 27:
                raise RuntimeError(f"Tail row is not in an all-R window: {source}/{relative}")
            relative_png = window["candidate_png"]
            png = ROOT / relative_png
            if not png.is_file():
                raise FileNotFoundError(png)
            pixels = extract_nine_pixels(png, offset)
            source_rows[source] = {
                "raw_physical_line": physical_line,
                "processed_physical_line": physical_line + 1,
                "global_window": global_window,
                "offset_zero_based_in_window": offset,
                "candidate_png": relative_png,
                "png_sha256": sha256(png),
                "pixels_9_features": pixels,
            }
        differences = []
        for j, metric in enumerate(metrics):
            values = [source_rows[source]["pixels_9_features"][j] for source in SOURCES]
            span = max(values) - min(values)
            differences.append(span)
            metric["all_four_equal_count"] += int(span == 0)
            metric["sum_range"] += span
            metric["max_range"] = max(metric["max_range"], span)
            for source in SOURCES[1:]:
                delta = abs(source_rows[source]["pixels_9_features"][j] - values[0])
                pair = metric["pairwise_vs_dos"][source]
                pair["equal_count"] += int(delta == 0)
                pair["sum_abs_difference"] += delta
                pair["max_abs_difference"] = max(pair["max_abs_difference"], delta)
        all_nine_pixel_equal += int(all(value == 0 for value in differences))
        sample_records.append({
            "relative_tail_row": relative, "raw_timestamp": raw_fields[0],
            "raw_record_sha256": hashlib.sha256(",".join(raw_fields).encode("utf-8")).hexdigest(),
            "raw_label": raw_fields[-1],
            "processed_fields_9_features": reference_fields[:9],
            "processed_label": reference_fields[9],
            "processed_fields_identical_four_sources": processed_equal,
            "pixel_range_by_feature": differences,
            "all_nine_pixels_identical_four_sources": all(value == 0 for value in differences),
            "sources": source_rows,
        })
    if len(sample_records) != 1000 or processed_mismatch_samples:
        raise RuntimeError("Failed to validate all 1,000 corresponding messages")
    for metric in metrics:
        metric["all_four_equal_fraction"] = metric["all_four_equal_count"] / 1000
        metric["mean_range"] = metric.pop("sum_range") / 1000
        for pair in metric["pairwise_vs_dos"].values():
            pair["equal_fraction"] = pair["equal_count"] / 1000
            pair["mean_abs_difference"] = pair.pop("sum_abs_difference") / 1000
    DETAILS.parent.mkdir(exist_ok=True)
    with DETAILS.open("w", encoding="utf-8", newline="\n") as stream:
        for item in sample_records:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    report = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\08_shared_tail_investigation\cross_source_pixel_probe.py'",
        "sample_plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "identity_result_sha256": sha256(IDENTITY),
        "input_representation": "For each candidate 9x9x3 PNG, flatten RGB bytes and take offset_in_27_row_window*9 + feature_index; exact historical scaler unavailable",
        "sample_count": len(sample_records), "processed_mismatch_samples": processed_mismatch_samples,
        "all_nine_pixels_equal_four_sources_count": all_nine_pixel_equal,
        "all_nine_pixels_equal_four_sources_fraction": all_nine_pixel_equal / 1000,
        "per_feature": metrics,
        "details_path": str(DETAILS.relative_to(ROOT)).replace("\\", "/"),
        "details_bytes": DETAILS.stat().st_size, "details_sha256": sha256(DETAILS),
        "candidate_mapping_not_full_pixel_proof": True,
    }
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"samples": len(sample_records),
                      "processed_mismatch_samples": processed_mismatch_samples,
                      "all_nine_pixel_equal_count": all_nine_pixel_equal,
                      "per_feature": [{"feature": row["feature"],
                                       "all_four_equal_fraction": row["all_four_equal_fraction"],
                                       "max_range": row["max_range"]} for row in metrics]}, indent=2))


if __name__ == "__main__":
    main()
