"""Stream one historical CAN source into an ignored window manifest.

Run from workspace root, one source at a time:
  & '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\07_window_provenance_validation\provenance_stream.py' --source normal
No historical file is written. Large TSV and sampled numeric rows go to ignored outputs/.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "LiPar-main" / "DataProcessing" / "data_sequential_img"
OUTPUT = HERE / "outputs"  # Excluded by root .gitignore: **/outputs/
SAMPLE_MANIFEST = ROOT / "06_targeted_validation" / "sample_manifest.json"
MIN_FREE_BYTES = 500 * 1024 * 1024
MAX_RSS_BYTES = 512 * 1024 * 1024
MAX_SOURCE_SECONDS = 30 * 60
SOURCES = {
    "normal": ("normal.csv", "normal_dataset.csv", 0, 36624, 0, 0, "main_normal"),
    "dos": ("DoS_Attack_dataset.csv", "DoS_dataset.csv", 1, 135769, 40207, 95562, "dos_normal"),
    "fuzzy": ("Fuzzy_Attack_dataset.csv", "Fuzzy_dataset.csv", 2, 142180, 47769, 94411, "fuzzy_normal"),
    "gear": ("Spoofing_the_drive_gear_dataset.csv", "Gear_dataset.csv", 3, 164560, 70090, 94470, "gear_normal"),
    "rpm": ("Spoofing_the_RPM_gauge_dataset.csv", "RPM_dataset.csv", 4, 171174, 76637, 94537, "rpm_normal"),
}
HEADER = (
    "source_id", "global_window", "raw_start_line", "raw_end_line",
    "processed_start_line", "processed_end_line", "raw_first_timestamp",
    "raw_last_timestamp", "valid_first_timestamp", "valid_last_timestamp",
    "T_count", "R_count", "expected_class", "image_group", "within_group_index",
    "candidate_split", "candidate_png", "pseudoheader_count",
    "timestamp_invalid_count", "timestamp_backward_count", "timestamp_duplicate_count",
    "timestamp_gap_gt_1s_count", "raw_processed_label_mismatch_count",
    "raw_processed_feature_mismatch_count",
)


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
        (name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]


def process_memory() -> tuple[int, int]:
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    get_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    get_info.restype = ctypes.c_bool
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not get_info(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError("GetProcessMemoryInfo failed")
    return counters.WorkingSetSize, counters.PeakWorkingSetSize


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(piece)
    return digest.hexdigest()


def record_anomaly(ledger: dict, kind: str, detail: dict) -> None:
    bucket = ledger.setdefault(kind, {"count": 0, "first_examples": []})
    bucket["count"] += 1
    if len(bucket["first_examples"]) < 20:
        bucket["first_examples"].append(detail)


def directory_ranges(source: str, class_id: int) -> tuple[dict, dict]:
    groups = {"main_normal": [("train", "train/0"), ("val", "val/0"), ("test", "test/0")]}
    if source != "normal":
        groups = {
            "attack": [(split, f"{split}/{class_id}") for split in ("train", "val", "test")],
            "source_normal": [(split, f"0_{split}/0_{class_id}")
                              for split in ("train", "val", "test")],
        }
    result = {}
    issues = {}
    for group, directories in groups.items():
        result[group] = []
        for split, relative in directories:
            directory = DATA / relative
            count = 0
            minimum = None
            maximum = None
            nonnumeric = 0
            if not directory.is_dir():
                record_anomaly(issues, "missing_directory", {"path": str(directory)})
                continue
            with os.scandir(directory) as entries:
                for entry in entries:
                    if not entry.is_file():
                        continue
                    name = entry.name
                    if not name.lower().endswith(".png") or not name[:-4].isdigit():
                        nonnumeric += 1
                        continue
                    number = int(name[:-4])
                    count += 1
                    minimum = number if minimum is None else min(minimum, number)
                    maximum = number if maximum is None else max(maximum, number)
            contiguous = bool(count and maximum - minimum + 1 == count)
            row = {"split": split, "directory": str(directory.relative_to(ROOT)).replace("\\", "/"),
                   "count": count, "min_index": minimum, "max_index": maximum,
                   "contiguous": contiguous, "nonnumeric_files": nonnumeric}
            result[group].append(row)
            if not contiguous or nonnumeric:
                record_anomaly(issues, "directory_numbering", row)
    return result, issues


def candidate_path(group: str, index: int, ranges: dict) -> tuple[str, str]:
    matches = [row for row in ranges.get(group, ()) if row["min_index"] is not None
               and row["min_index"] <= index <= row["max_index"]]
    if len(matches) != 1:
        return "", ""
    row = matches[0]
    return row["split"], row["directory"] + "/" + str(index) + ".png"


def expected_feature(raw: list[str], index: int, is_normal: bool):
    raw_index = ([2, 4, 5, 6, 7, 8, 9, 10, 11] if is_normal
                 else [1, 3, 4, 5, 6, 7, 8, 9, 10])[index]
    value = raw[raw_index].strip()
    if value.lower() in ("", "nan", "na", "null"):
        value = "0"
    if is_normal:
        try:
            return float(value)
        except ValueError:
            return value
    if index >= 2 and value == "R":
        value = "00"
    return int(value, 16)


def feature_mismatches(raw: list[str], processed: list[str], is_normal: bool) -> list[int]:
    mismatches = []
    for index in range(9):
        try:
            expected = expected_feature(raw, index, is_normal)
            observed_text = processed[index].strip()
            if isinstance(expected, str):
                equal = expected == observed_text
            else:
                equal = math.isclose(float(expected), float(observed_text), rel_tol=0, abs_tol=1e-9)
            if not equal:
                mismatches.append(index)
        except (ValueError, IndexError, OverflowError):
            mismatches.append(index)
    return mismatches


def run_source(source: str) -> dict:
    raw_name, processed_name, class_id, expected_windows, expected_attack, expected_source_normal, sample_group = SOURCES[source]
    raw_path = ROOT / "LiPar-main" / "OriginalDataset" / raw_name
    processed_path = ROOT / "LiPar-main" / "DataProcessing" / "PreprocessedData" / processed_name
    if not raw_path.is_file() or not processed_path.is_file():
        raise FileNotFoundError((raw_path, processed_path))
    if shutil.disk_usage(HERE).free < MIN_FREE_BYTES:
        raise RuntimeError("Less than 500 MiB free before source scan")
    OUTPUT.mkdir(exist_ok=True)
    output_path = OUTPUT / f"{source}_windows.tsv"
    sample_path = OUTPUT / f"{source}_sample_numeric.jsonl"
    summary_path = HERE / f"{source}_provenance_summary.json"
    anomalies_path = HERE / f"{source}_anomalies.json"
    if any(path.exists() for path in (output_path, sample_path, summary_path, anomalies_path)):
        raise FileExistsError(f"Refusing to overwrite existing {source} results")
    sample_manifest = json.loads(SAMPLE_MANIFEST.read_text(encoding="utf-8"))
    frozen = next(group for group in sample_manifest["groups"] if group["group"] == sample_group)
    selected_paths = set(frozen["paths"])
    if len(selected_paths) != 100:
        raise ValueError("Expected exactly 100 frozen sample paths per source")
    started = time.perf_counter()
    ranges, anomalies = directory_ranges(source, class_id)
    source_counts = {"raw_rows": 0, "processed_rows": 0, "complete_windows": 0,
                     "attack_windows": 0, "normal_windows": 0, "remainder_rows": 0,
                     "selected_matched": 0, "missing_png": 0,
                     "label_mismatch_rows": 0, "feature_mismatch_rows": 0,
                     "timestamp_invalid": 0, "timestamp_backward": 0,
                     "timestamp_duplicate": 0, "timestamp_gap_gt_1s": 0,
                     "pseudoheader_rows": 0, "ragged_raw_rows_padded": 0}
    global_window = 0
    previous_timestamp = None
    timestamp_min = None
    timestamp_max = None
    max_positive_gap = 0.0
    window_features = []
    window_state = {}
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    schema = {"columns": list(HEADER), "raw_absolute_path": str(raw_path.resolve()),
              "processed_absolute_path": str(processed_path.resolve())}
    status = "completed"
    error = None
    try:
        with raw_path.open("r", encoding="utf-8-sig", newline="") as raw_stream, \
             processed_path.open("r", encoding="utf-8-sig", newline="") as processed_stream, \
             output_path.open("w", encoding="utf-8", newline="") as manifest_stream, \
             sample_path.open("w", encoding="utf-8", newline="\n") as sample_stream:
            raw_reader = csv.reader(raw_stream)
            processed_reader = csv.reader(processed_stream)
            processed_header = next(processed_reader)
            expected_header = ["CAN_ID"] + [f"Data[{i}]" for i in range(8)] + ["Label"]
            if processed_header != expected_header:
                raise ValueError(f"Unexpected processed CSV header: {processed_header}")
            writer = csv.writer(manifest_stream, delimiter="\t", lineterminator="\n")
            writer.writerow(HEADER)
            for raw_pair, processed_pair in itertools.zip_longest(
                enumerate(raw_reader, 1), enumerate(processed_reader, 2)):
                if raw_pair is None or processed_pair is None:
                    record_anomaly(anomalies, "row_count_mismatch", {
                        "raw_item": None if raw_pair is None else raw_pair[0],
                        "processed_item": None if processed_pair is None else processed_pair[0]})
                    break
                raw_line, raw = raw_pair
                processed_line, processed = processed_pair
                source_counts["raw_rows"] += 1
                source_counts["processed_rows"] += 1
                pseudo = source == "normal" and raw_line == 1 and raw[:3] == ["", "0", "1"]
                if pseudo:
                    source_counts["pseudoheader_rows"] += 1
                    record_anomaly(anomalies, "normal_pseudoheader", {"raw_line": raw_line, "raw_prefix": raw[:4]})
                elif source == "normal" and raw_line == 1:
                    record_anomaly(anomalies, "normal_first_line_not_expected_pseudoheader", {"raw_prefix": raw[:4]})
                if len(raw) < 3 or len(raw) > 12 or len(processed) != 10:
                    record_anomaly(anomalies, "short_row", {"raw_line": raw_line, "processed_line": processed_line,
                                                            "raw_fields": len(raw), "processed_fields": len(processed)})
                    raise ValueError("Unexpected row width prevents safe label/time mapping")
                # pandas.read_csv(header=None, usecols=...) leaves absent trailing
                # fields as NaN. The historical fillna rules then supply zero bytes
                # and an R label; raw CAN frames may have DLC < 8 (e.g. DoS row 37).
                if len(raw) < 12:
                    source_counts["ragged_raw_rows_padded"] += 1
                    record_anomaly(anomalies, "ragged_raw_row_padded", {
                        "raw_line": raw_line, "original_fields": len(raw), "raw_prefix": raw[:6]})
                raw_padded = raw + [""] * (12 - len(raw))
                raw_label = "R" if source == "normal" else (raw_padded[11].strip() or "R")
                processed_label = processed[9].strip()
                if raw_label not in ("R", "T") or processed_label not in ("R", "T"):
                    record_anomaly(anomalies, "invalid_label", {"raw_line": raw_line,
                                                                  "raw_label": raw_label,
                                                                  "processed_label": processed_label})
                label_mismatch = int(raw_label != processed_label)
                if label_mismatch:
                    source_counts["label_mismatch_rows"] += 1
                    record_anomaly(anomalies, "label_mismatch", {"raw_line": raw_line,
                                                                   "raw_label": raw_label,
                                                                   "processed_label": processed_label})
                mismatch_fields = feature_mismatches(raw_padded, processed, source == "normal")
                if mismatch_fields:
                    source_counts["feature_mismatch_rows"] += 1
                    record_anomaly(anomalies, "feature_mismatch", {"raw_line": raw_line,
                                                                     "feature_indices": mismatch_fields,
                                                                     "raw_prefix": raw[:5],
                                                                     "processed_prefix": processed[:4]})
                timestamp_text = raw[1].strip() if source == "normal" else raw[0].strip()
                timestamp = None
                try:
                    timestamp = float(timestamp_text)
                    if not math.isfinite(timestamp):
                        raise ValueError("Nonfinite timestamp")
                except ValueError:
                    source_counts["timestamp_invalid"] += 1
                    record_anomaly(anomalies, "invalid_timestamp", {"raw_line": raw_line,
                                                                       "value": timestamp_text})
                backward = duplicate = large_gap = 0
                if timestamp is not None and not pseudo:
                    timestamp_min = timestamp if timestamp_min is None else min(timestamp_min, timestamp)
                    timestamp_max = timestamp if timestamp_max is None else max(timestamp_max, timestamp)
                    if previous_timestamp is not None:
                        gap = timestamp - previous_timestamp
                        if gap < 0:
                            backward = 1
                            source_counts["timestamp_backward"] += 1
                            record_anomaly(anomalies, "backward_timestamp", {"raw_line": raw_line, "delta_s": gap})
                        elif gap == 0:
                            duplicate = 1
                            source_counts["timestamp_duplicate"] += 1
                        else:
                            max_positive_gap = max(max_positive_gap, gap)
                            if gap > 1:
                                large_gap = 1
                                source_counts["timestamp_gap_gt_1s"] += 1
                                record_anomaly(anomalies, "gap_gt_1s", {"raw_line": raw_line, "delta_s": gap})
                    previous_timestamp = timestamp
                if not window_features:
                    window_state = {"raw_start_line": raw_line, "processed_start_line": processed_line,
                                    "raw_first_timestamp": timestamp_text, "valid_first_timestamp": "",
                                    "valid_last_timestamp": "",
                                    "T_count": 0, "R_count": 0, "pseudoheader_count": 0,
                                    "timestamp_invalid_count": 0, "timestamp_backward_count": 0,
                                    "timestamp_duplicate_count": 0, "timestamp_gap_gt_1s_count": 0,
                                    "raw_processed_label_mismatch_count": 0,
                                    "raw_processed_feature_mismatch_count": 0}
                window_features.append(processed[:9])
                window_state[raw_label + "_count"] = window_state.get(raw_label + "_count", 0) + 1
                window_state["pseudoheader_count"] += int(pseudo)
                window_state["timestamp_invalid_count"] += int(timestamp is None)
                window_state["timestamp_backward_count"] += backward
                window_state["timestamp_duplicate_count"] += duplicate
                window_state["timestamp_gap_gt_1s_count"] += large_gap
                window_state["raw_processed_label_mismatch_count"] += label_mismatch
                window_state["raw_processed_feature_mismatch_count"] += int(bool(mismatch_fields))
                if timestamp is not None and not pseudo and not window_state["valid_first_timestamp"]:
                    window_state["valid_first_timestamp"] = timestamp_text
                if timestamp is not None and not pseudo:
                    window_state["valid_last_timestamp"] = timestamp_text
                if len(window_features) == 27:
                    global_window += 1
                    source_counts["complete_windows"] += 1
                    attack = window_state["T_count"] > 0
                    if attack:
                        source_counts["attack_windows"] += 1
                        image_group = "attack"
                        within_group = source_counts["attack_windows"]
                        expected_class = class_id
                    else:
                        source_counts["normal_windows"] += 1
                        image_group = "main_normal" if source == "normal" else "source_normal"
                        within_group = source_counts["normal_windows"]
                        expected_class = 0
                    split, candidate = candidate_path(image_group, within_group, ranges)
                    if not candidate or not (ROOT / candidate).is_file():
                        source_counts["missing_png"] += 1
                        record_anomaly(anomalies, "missing_png", {
                            "global_window": global_window, "group": image_group,
                            "within_group_index": within_group, "candidate": candidate})
                    state = {"source_id": source, "global_window": global_window,
                             "raw_end_line": raw_line, "processed_end_line": processed_line,
                             "raw_last_timestamp": timestamp_text,
                             "expected_class": expected_class, "image_group": image_group,
                             "within_group_index": within_group, "candidate_split": split,
                             "candidate_png": candidate, **window_state}
                    writer.writerow([state.get(column, "") for column in HEADER])
                    if candidate in selected_paths:
                        source_counts["selected_matched"] += 1
                        sample_stream.write(json.dumps({
                            "source_id": source, "global_window": global_window,
                            "candidate_png": candidate, "raw_start_line": window_state["raw_start_line"],
                            "raw_end_line": raw_line, "T_count": window_state["T_count"],
                            "R_count": window_state["R_count"],
                            "processed_numeric_rows": window_features,
                        }, ensure_ascii=False) + "\n")
                    window_features = []
                    if global_window % 10000 == 0:
                        elapsed = time.perf_counter() - started
                        rss, peak = process_memory()
                        if elapsed > MAX_SOURCE_SECONDS:
                            raise TimeoutError(f"Source exceeded {MAX_SOURCE_SECONDS}s")
                        if rss > MAX_RSS_BYTES:
                            raise MemoryError(f"RSS exceeded {MAX_RSS_BYTES} bytes: {rss}")
                        if shutil.disk_usage(HERE).free < MIN_FREE_BYTES:
                            raise OSError("Free output space fell below 500 MiB")
                        if global_window % 50000 == 0:
                            print(f"{source}: {global_window} windows, {elapsed:.1f}s, RSS {rss / 2**20:.1f} MiB", flush=True)
            source_counts["remainder_rows"] = len(window_features)
    except Exception as exc:
        status = "aborted"
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - started
    rss, peak = process_memory()
    critical = []
    if status != "completed":
        critical.append(error)
    if source_counts["complete_windows"] != expected_windows:
        critical.append("window_count_mismatch")
    if source_counts["attack_windows"] != expected_attack:
        critical.append("attack_window_count_mismatch")
    expected_normal = expected_windows if source == "normal" else expected_source_normal
    if source_counts["normal_windows"] != expected_normal:
        critical.append("normal_window_count_mismatch")
    for count_key in ("missing_png", "label_mismatch_rows", "feature_mismatch_rows"):
        if source_counts[count_key]:
            critical.append(count_key)
    if source_counts["selected_matched"] != 100:
        critical.append("frozen_sample_mapping_count_mismatch")
    for anomaly_key in ("row_count_mismatch", "invalid_label", "short_row",
                        "directory_numbering", "missing_directory",
                        "normal_first_line_not_expected_pseudoheader"):
        if anomalies.get(anomaly_key, {}).get("count", 0):
            critical.append(anomaly_key)
    summary = {
        "git_head": commit,
        "command": f"& '.\\.venv-ilipar-dw\\Scripts\\python.exe' -B '.\\07_window_provenance_validation\\provenance_stream.py' --source {source}",
        "source_id": source, "raw_csv": str(raw_path.relative_to(ROOT)).replace("\\", "/"),
        "raw_csv_absolute": schema["raw_absolute_path"],
        "processed_csv": str(processed_path.relative_to(ROOT)).replace("\\", "/"),
        "processed_csv_absolute": schema["processed_absolute_path"],
        "manifest": str(output_path.relative_to(ROOT)).replace("\\", "/"),
        "sample_numeric": str(sample_path.relative_to(ROOT)).replace("\\", "/"),
        "status": "passed" if not critical else "failed",
        "critical_findings": critical, "counts": source_counts,
        "directory_ranges": ranges,
        "timestamp_min_valid": timestamp_min, "timestamp_max_valid": timestamp_max,
        "max_positive_timestamp_gap_s": max_positive_gap,
        "elapsed_seconds": elapsed, "rss_end_bytes": rss, "peak_working_set_bytes": peak,
        "manifest_bytes": output_path.stat().st_size if output_path.exists() else 0,
        "sample_numeric_bytes": sample_path.stat().st_size if sample_path.exists() else 0,
        "free_bytes_after": shutil.disk_usage(HERE).free,
        "expected": {"complete_windows": expected_windows, "attack_windows": expected_attack,
                     "normal_windows": expected_normal},
        "anomaly_counts": {key: value["count"] for key, value in anomalies.items()},
    }
    if not critical:
        summary["sha256"] = {
            "raw_csv": file_sha256(raw_path),
            "processed_csv": file_sha256(processed_path),
            "manifest": file_sha256(output_path),
            "sample_numeric": file_sha256(sample_path),
        }
        summary["elapsed_including_hash_seconds"] = time.perf_counter() - started
        summary["peak_working_set_bytes"] = process_memory()[1]
    with anomalies_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump({"source_id": source, "status": summary["status"], "anomalies": anomalies},
                  stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    with summary_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({key: summary[key] for key in (
        "source_id", "status", "critical_findings", "counts", "elapsed_seconds",
        "peak_working_set_bytes", "manifest_bytes", "free_bytes_after")}, indent=2))
    if critical:
        raise SystemExit(2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=SOURCES.keys(), required=True)
    args = parser.parse_args()
    run_source(args.source)


if __name__ == "__main__":
    main()
