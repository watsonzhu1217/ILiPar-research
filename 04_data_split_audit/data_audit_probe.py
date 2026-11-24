"""Bounded, read-only image audit. Only selected PNGs are opened."""

import hashlib
import json
import os
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "LiPar-main" / "DataProcessing" / "data_sequential_img"
SPLITS = ("train", "val", "test")
CLASSES = tuple(str(i) for i in range(5))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def selected_indices(numbers):
    # Fixed, bounded design: 32 evenly spaced + 16 at each end of every stratum.
    n = len(numbers)
    positions = {i * (n - 1) // 31 for i in range(32)}
    positions.update(range(min(16, n)))
    positions.update(range(max(0, n - 16), n))
    return [numbers[i] for i in sorted(positions)]


def main():
    inventory = []
    sampled = []
    for split in SPLITS:
        for cls in CLASSES:
            directory = DATA / split / cls
            numbers = sorted(
                int(entry.name[:-4])
                for entry in os.scandir(directory)
                if entry.is_file() and entry.name.lower().endswith(".png")
                and entry.name[:-4].isdigit()
            )
            row = {
                "split": split,
                "class": cls,
                "count": len(numbers),
                "min": numbers[0],
                "max": numbers[-1],
                "contiguous": len(numbers) == numbers[-1] - numbers[0] + 1,
            }
            inventory.append(row)
            for number in selected_indices(numbers):
                path = directory / f"{number}.png"
                file_hash = digest(path.read_bytes())
                with Image.open(path) as img:
                    mode = img.mode
                    rgb = img.convert("RGB")
                    pixel_hash = digest(rgb.tobytes())
                    dimensions = list(rgb.size)
                sampled.append(
                    {
                        "split": split,
                        "class": cls,
                        "name": path.name,
                        "file_sha256": file_hash,
                        "pixel_sha256": pixel_hash,
                        "dimensions": dimensions,
                        "mode": mode,
                    }
                )

    findings = {}
    for field in ("file_sha256", "pixel_sha256"):
        by_hash = {}
        for item in sampled:
            by_hash.setdefault(item[field], []).append(item)
        cross_split = [
            group for group in by_hash.values()
            if len({item["split"] for item in group}) > 1
        ]
        cross_class = [
            group for group in by_hash.values()
            if len({item["class"] for item in group}) > 1
        ]
        findings[field] = {
            "all_duplicate_groups": sum(len(group) > 1 for group in by_hash.values()),
            "cross_split_groups": len(cross_split),
            "cross_class_groups": len(cross_class),
            "cross_split_examples": [
                [f"{x['split']}/{x['class']}/{x['name']}" for x in g[:6]]
                for g in cross_split[:10]
            ],
            "cross_class_examples": [
                [f"{x['split']}/{x['class']}/{x['name']}" for x in g[:6]]
                for g in cross_class[:10]
            ],
        }
    print(json.dumps({
        "scope": "15 primary split/class folders; 32 evenly spaced plus 16 from each end per folder",
        "inventory": inventory,
        "sampled_files": len(sampled),
        "non_9x9_count": sum(x["dimensions"] != [9, 9] for x in sampled),
        "non_rgb_count": sum(x["mode"] != "RGB" for x in sampled),
        "findings": findings,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
