"""Count shared-tail raw messages assigned to different historical image splits.

Uses only round-07 window TSVs; no CSV or PNG content is read.
"""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "cross_split_overlap_results.json"
SOURCES = ("dos", "fuzzy", "gear", "rpm")
TOTAL_TAIL_ROWS = 891068


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def source_intervals(source: str, gap_start: int) -> list[tuple[int, int, str, str]]:
    path = ROOT / "07_window_provenance_validation" / "outputs" / f"{source}_windows.tsv"
    summary = json.loads((ROOT / "07_window_provenance_validation" /
                          f"{source}_provenance_summary.json").read_text(encoding="utf-8"))
    if sha256(path) != summary["sha256"]["manifest"]:
        raise RuntimeError(f"Round-07 manifest changed: {source}")
    result = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            first = int(row["raw_start_line"])
            last = int(row["raw_end_line"])
            if last < gap_start:
                continue
            low = max(1, first - gap_start + 1)
            high = min(TOTAL_TAIL_ROWS, last - gap_start + 1)
            if low <= high:
                if row["candidate_split"] not in ("train", "val", "test"):
                    raise RuntimeError(f"Missing split for {source}, global window {row['global_window']}")
                result.append((low, high, row["candidate_split"], row["candidate_png"]))
    if not result or result[0][0] != 1:
        raise RuntimeError(f"Tail has no first window in {source}")
    for left, right in zip(result, result[1:]):
        if left[1] + 1 != right[0]:
            raise RuntimeError(f"Window interval gap/overlap in {source}: {left[1]}, {right[0]}")
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    identity = json.loads((HERE / "tail_identity_results.json").read_text(encoding="utf-8"))
    if any(row["different_raw_line_bytes"] for phase in identity["phases"]
           for row in phase["comparisons_to_dos"].values()):
        raise RuntimeError("Shared tail not byte-identical")
    phase = json.loads((HERE / "phase_class_results.json").read_text(encoding="utf-8"))
    starts = {row["source"]: row["gap_start_raw_physical_line_inclusive"]
              for row in phase["sources"]}
    intervals = {source: source_intervals(source, starts[source]) for source in SOURCES}
    boundaries = {1, TOTAL_TAIL_ROWS + 1}
    for source in SOURCES:
        for low, high, _split, _path in intervals[source]:
            boundaries.add(low)
            boundaries.add(high + 1)
    bounds = sorted(boundaries)
    pointers = {source: 0 for source in SOURCES}
    patterns = Counter()
    pairwise = {f"{left}_vs_{right}": Counter()
                for i, left in enumerate(SOURCES) for right in SOURCES[i + 1:]}
    total_by_source_split = {source: Counter() for source in SOURCES}
    overlap = Counter()
    for low, next_boundary in zip(bounds, bounds[1:]):
        length = next_boundary - low
        vector = []
        for source in SOURCES:
            entries = intervals[source]
            pointer = pointers[source]
            while pointer < len(entries) and entries[pointer][1] < low:
                pointer += 1
            pointers[source] = pointer
            split = entries[pointer][2] if pointer < len(entries) and entries[pointer][0] <= low else "no_complete_window"
            vector.append(split)
            total_by_source_split[source][split] += length
        patterns["|".join(vector)] += length
        unique = set(vector)
        if "no_complete_window" in unique:
            overlap["at_least_one_source_trailing_incomplete"] += length
        if "train" in unique and "val" in unique:
            overlap["same_raw_message_in_train_and_val"] += length
        if "train" in unique and "test" in unique:
            overlap["same_raw_message_in_train_and_test"] += length
        if "val" in unique and "test" in unique:
            overlap["same_raw_message_in_val_and_test"] += length
        if len(unique - {"no_complete_window"}) > 1:
            overlap["same_raw_message_in_multiple_splits"] += length
        if len(unique) == 1 and "no_complete_window" not in unique:
            overlap["same_split_all_four"] += length
        for i, left in enumerate(SOURCES):
            for j, right in enumerate(SOURCES[i + 1:], i + 1):
                pairwise[f"{left}_vs_{right}"][vector[i] + "|" + vector[j]] += length
    if sum(patterns.values()) != TOTAL_TAIL_ROWS:
        raise RuntimeError("Tail interval accounting incomplete")
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    report = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\08_shared_tail_investigation\cross_split_overlap_probe.py'",
        "scope": "raw message positions in proven four-copy common suffix, assigned to candidate historical PNG split via round-07 TSVs; does not require aligned 27-row windows",
        "source_order_in_patterns": list(SOURCES), "tail_rows": TOTAL_TAIL_ROWS,
        "source_window_intervals": {source: len(intervals[source]) for source in SOURCES},
        "source_split_message_counts": {source: dict(counter) for source, counter in total_by_source_split.items()},
        "overlap_counts": dict(overlap),
        "split_patterns": dict(sorted(patterns.items())),
        "pairwise_split_patterns": {key: dict(sorted(counter.items())) for key, counter in pairwise.items()},
        "candidate_image_mapping_not_full_pixel_proof": True,
    }
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"tail_rows": TOTAL_TAIL_ROWS,
                      "overlap_counts": report["overlap_counts"],
                      "source_split_message_counts": report["source_split_message_counts"],
                      "split_patterns": report["split_patterns"]}, indent=2))


if __name__ == "__main__":
    main()
