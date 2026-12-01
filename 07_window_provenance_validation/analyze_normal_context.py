"""Map frozen 500 PNG names to candidate windows and nearest T windows."""

from __future__ import annotations

import bisect
import csv
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "outputs" / "sample_provenance_map.jsonl"
SUMMARY = HERE / "normal_context_summary.json"
FROZEN = ROOT / "06_targeted_validation" / "sample_manifest.json"
SOURCES = ("normal", "dos", "fuzzy", "gear", "rpm")
GROUP_FOR_SOURCE = {"normal": "main_normal", "dos": "dos_normal", "fuzzy": "fuzzy_normal",
                    "gear": "gear_normal", "rpm": "rpm_normal"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def time_gap_seconds(normal: dict, attack: dict) -> float | None:
    try:
        n_start, n_end = float(normal["valid_first_timestamp"]), float(normal["valid_last_timestamp"])
        a_start, a_end = float(attack["valid_first_timestamp"]), float(attack["valid_last_timestamp"])
        if n_start > n_end or a_start > a_end:
            return None
        return max(0.0, a_start - n_end, n_start - a_end)
    except (ValueError, TypeError):
        return None


def distance_bin(distance: int | None) -> str:
    if distance is None:
        return "no_attack_in_source"
    if distance == 1:
        return "1"
    if distance <= 5:
        return "2-5"
    if distance <= 20:
        return "6-20"
    return ">20"


def compact_window(row: dict) -> dict:
    return {key: row[key] for key in (
        "source_id", "global_window", "raw_start_line", "raw_end_line",
        "processed_start_line", "processed_end_line", "raw_first_timestamp",
        "raw_last_timestamp", "valid_first_timestamp", "valid_last_timestamp",
        "T_count", "R_count", "expected_class", "image_group",
        "within_group_index", "candidate_split", "candidate_png",
        "pseudoheader_count", "timestamp_invalid_count",
        "timestamp_backward_count", "raw_processed_label_mismatch_count",
        "raw_processed_feature_mismatch_count")}


def main() -> None:
    if OUTPUT.exists() or SUMMARY.exists():
        raise FileExistsError("Refusing to overwrite earlier context analysis")
    frozen_bytes = FROZEN.read_bytes()
    frozen = json.loads(frozen_bytes)
    expected = {group["group"]: group["paths"] for group in frozen["groups"]}
    if len(expected) != 5 or any(len(paths) != 100 for paths in expected.values()):
        raise ValueError("Expected frozen five-by-100 manifest")
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    rows = []
    summary_groups = []
    manifest_hashes = {}
    for source in SOURCES:
        source_summary = json.loads((HERE / f"{source}_provenance_summary.json").read_text(encoding="utf-8"))
        if source_summary["status"] != "passed":
            raise RuntimeError(f"Source did not pass: {source}")
        manifest = HERE / "outputs" / f"{source}_windows.tsv"
        actual_hash = sha256(manifest)
        if actual_hash != source_summary["sha256"]["manifest"]:
            raise RuntimeError(f"Manifest hash changed: {source}")
        manifest_hashes[source] = actual_hash
        group = GROUP_FOR_SOURCE[source]
        selected_paths = set(expected[group])
        samples = {}
        attacks = []
        with manifest.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if int(row["T_count"]) > 0:
                    attacks.append(row)
                if row["candidate_png"] in selected_paths:
                    if row["candidate_png"] in samples:
                        raise RuntimeError(f"Duplicate candidate path: {row['candidate_png']}")
                    samples[row["candidate_png"]] = row
        if set(samples) != selected_paths:
            raise RuntimeError(f"Missing frozen candidates in {source}: {len(selected_paths-set(samples))}")
        attack_indices = [int(row["global_window"]) for row in attacks]
        bins = {key: 0 for key in ("1", "2-5", "6-20", ">20", "no_attack_in_source")}
        zero_t = 0
        valid_gap = 0
        for relative in expected[group]:
            window = samples[relative]
            if int(window["T_count"]) == 0 and int(window["R_count"]) == 27:
                zero_t += 1
            current_index = int(window["global_window"])
            if attacks:
                position = bisect.bisect_left(attack_indices, current_index)
                neighbours = [attacks[i] for i in (position - 1, position)
                              if 0 <= i < len(attacks)]
                nearest = min(neighbours, key=lambda item: (abs(int(item["global_window"]) - current_index),
                                                          int(item["global_window"])))
                window_distance = abs(int(nearest["global_window"]) - current_index)
                gap = time_gap_seconds(window, nearest)
            else:
                nearest = None
                window_distance = None
                gap = None
            bin_name = distance_bin(window_distance)
            bins[bin_name] += 1
            valid_gap += int(gap is not None)
            rows.append({
                "source_group": group, "candidate_window": compact_window(window),
                "nearest_attack_global_window": None if nearest is None else int(nearest["global_window"]),
                "nearest_attack_raw_lines": None if nearest is None else [
                    int(nearest["raw_start_line"]), int(nearest["raw_end_line"])],
                "nearest_attack_T_count": None if nearest is None else int(nearest["T_count"]),
                "window_distance": window_distance, "distance_bin": bin_name,
                "time_gap_seconds_to_nearest_index_attack": gap,
                "pixel_mapping_status": "candidate only; pixel check reported separately",
            })
        summary_groups.append({"group": group, "source": source, "samples": len(samples),
                               "all_R_27_no_T": zero_t, "attack_window_count": len(attacks),
                               "distance_bins": bins, "valid_time_gap_count": valid_gap})
    if len(rows) != 500 or any(row["candidate_window"]["T_count"] != "0" for row in rows):
        raise RuntimeError("Frozen sample labels did not validate as all normal")
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\07_window_provenance_validation\analyze_normal_context.py'",
        "sample_manifest": str(FROZEN.relative_to(ROOT)).replace("\\", "/"),
        "sample_manifest_sha256": hashlib.sha256(frozen_bytes).hexdigest(),
        "output": str(OUTPUT.relative_to(ROOT)).replace("\\", "/"),
        "output_bytes": OUTPUT.stat().st_size, "output_sha256": sha256(OUTPUT),
        "source_manifest_sha256": manifest_hashes, "total_samples": len(rows),
        "all_samples_no_T_and_27_R": True, "groups": summary_groups,
        "distance_rule": "nearest T window by absolute global-window index; ties choose earlier; bins 1, 2-5, 6-20, >20; independent normal source has no T window",
        "time_rule": "nonnegative interval gap between sampled window and the same nearest-by-index T window; not a search over every attack timestamp",
    }
    with SUMMARY.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"total_samples": len(rows), "groups": summary_groups,
                      "output_sha256": report["output_sha256"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
