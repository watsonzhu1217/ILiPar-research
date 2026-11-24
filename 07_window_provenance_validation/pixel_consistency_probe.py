"""Bounded rank/tie pixel check for 10 preselected PNGs per source (50 total).

This does not recreate the unknown historical QuantileTransformer state.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "pixel_consistency_summary.json"
DETAILS = HERE / "outputs" / "pixel_consistency_details.jsonl"
FROZEN = ROOT / "06_targeted_validation" / "sample_manifest.json"
SOURCES = ("normal", "dos", "fuzzy", "gear", "rpm")
GROUPS = ("main_normal", "dos_normal", "fuzzy_normal", "gear_normal", "rpm_normal")
POSITIONS = (0, 11, 22, 33, 44, 55, 66, 77, 88, 99)  # fixed before pixel reads


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def pixels(path: Path) -> list[int]:
    with Image.open(path) as image:
        if image.size != (9, 9):
            raise ValueError(f"Expected 9x9 image: {path}")
        rgb = image.convert("RGB")
        return [value for pixel in rgb.getdata() for value in pixel]


def main() -> None:
    if OUTPUT.exists() or DETAILS.exists():
        raise FileExistsError("Refusing to overwrite pixel audit")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    groups = {group["group"]: group for group in frozen["groups"]}
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    rows = []
    details = []
    for source, group_name in zip(SOURCES, GROUPS):
        selected = [groups[group_name]["paths"][index] for index in POSITIONS]
        numeric_path = HERE / "outputs" / f"{source}_sample_numeric.jsonl"
        expected_hash = json.loads((HERE / f"{source}_provenance_summary.json").read_text(
            encoding="utf-8"))["sha256"]["sample_numeric"]
        if sha256(numeric_path) != expected_hash:
            raise RuntimeError(f"Numeric sample file changed for {source}")
        mapping = {}
        with numeric_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                mapping[row["candidate_png"]] = row
        if len(mapping) != 100 or not set(selected).issubset(mapping):
            raise RuntimeError(f"Missing selected windows for {source}")
        all_feature_pairs = [[] for _ in range(9)]
        images = []
        for relative in selected:
            path = ROOT / relative
            sample = mapping[relative]
            encoded = pixels(path)
            features = sample["processed_numeric_rows"]
            if len(features) != 27 or any(len(row) != 9 for row in features) or len(encoded) != 243:
                raise ValueError(f"Wrong 27x9 / 9x9x3 shape: {relative}")
            for row_index in range(27):
                for feature_index in range(9):
                    all_feature_pairs[feature_index].append((
                        float(features[row_index][feature_index]),
                        encoded[row_index * 9 + feature_index]))
            image_row = {"source": source, "candidate_png": relative,
                         "candidate_global_window": sample["global_window"],
                         "png_sha256": sha256(path), "T_count": sample["T_count"],
                         "R_count": sample["R_count"]}
            images.append(image_row)
            details.append(image_row)
        order_violations = 0
        tie_conflicts = 0
        numeric_pairs = 0
        per_feature = []
        for index, pairs in enumerate(all_feature_pairs):
            pairs.sort(key=lambda pair: pair[0])
            n_order = n_tie = 0
            for previous, current in zip(pairs, pairs[1:]):
                if previous[0] < current[0] and previous[1] > current[1]:
                    n_order += 1
                if previous[0] == current[0] and previous[1] != current[1]:
                    n_tie += 1
            order_violations += n_order
            tie_conflicts += n_tie
            numeric_pairs += len(pairs)
            per_feature.append({"feature_index": index, "rows": len(pairs),
                                "order_violations": n_order, "equal_value_pixel_conflicts": n_tie})
        rows.append({"source": source, "group": group_name, "images_checked": len(images),
                     "numeric_pixel_pairs": numeric_pairs, "order_violations": order_violations,
                     "equal_value_pixel_conflicts": tie_conflicts, "per_feature": per_feature,
                     "image_paths_and_hashes": images})
    DETAILS.parent.mkdir(exist_ok=True)
    with DETAILS.open("w", encoding="utf-8", newline="\n") as stream:
        for item in details:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\07_window_provenance_validation\pixel_consistency_probe.py'",
        "selection_positions_zero_based_within_each_frozen_group": list(POSITIONS),
        "sample_manifest_sha256": sha256(FROZEN),
        "method": "For each of nine input features, sort 270 processed numeric values from 10 fixed windows and check decoded PNG uint8 values are nondecreasing; equal numeric values must give equal pixels. This is necessary consistency for a per-feature monotone QuantileTransformer, not exact pixel regeneration or unique file-to-window proof.",
        "details_path": str(DETAILS.relative_to(ROOT)).replace("\\", "/"),
        "details_sha256": sha256(DETAILS),
        "groups": rows,
    }
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"images_checked": sum(row["images_checked"] for row in rows),
                      "groups": [{key: row[key] for key in (
                          "source", "numeric_pixel_pairs", "order_violations",
                          "equal_value_pixel_conflicts")} for row in rows]}, indent=2))


if __name__ == "__main__":
    main()
