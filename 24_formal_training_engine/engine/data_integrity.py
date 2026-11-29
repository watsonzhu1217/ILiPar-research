"""Read-only Train/Val PNG integrity gate; Test records are split-only skipped."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from .common import ROOT, sha

_SPLIT = re.compile(rb'"split"\s*:\s*"([^"]+)"')


def verify_train_val(root=ROOT):
    from PIL import Image
    sys.path.insert(0, str(ROOT / "18_independent_training_pipeline"))
    from pipeline.constants import (CLASS_ORDER, DATASET_REL, EXPECTED_COUNTS,
                                    MANIFEST_BYTES, MANIFEST_SHA256, PROTOCOL_REL,
                                    PROTOCOL_SHA256)
    root = Path(root)
    dataset = root / DATASET_REL
    for split in ("train", "val"):
        split_dir = dataset / "images" / split
        if not split_dir.is_dir() or split_dir.is_symlink():
            raise ValueError(f"Missing or linked Train/Val split directory: {split}")
        entries = list(split_dir.iterdir())
        actual = {entry.name for entry in entries if entry.is_dir()}
        if (actual != set(CLASS_ORDER) or len(entries) != len(CLASS_ORDER)
                or any(entry.is_symlink() for entry in entries)):
            raise ValueError(f"Wrong Train/Val class directories: {split}: {sorted(entry.name for entry in entries)}")
    if sha(root / PROTOCOL_REL) != PROTOCOL_SHA256:
        raise ValueError("Frozen protocol SHA mismatch")
    manifest = dataset / "manifest.jsonl"
    if manifest.stat().st_size != MANIFEST_BYTES or sha(manifest) != MANIFEST_SHA256:
        raise ValueError("Manifest size/SHA mismatch")
    counts = Counter()
    expected_paths = set()
    seen_identities = set()
    test_lines_skipped = 0
    with manifest.open("rb") as stream:
        for line_no, line in enumerate(stream, 1):
            match = _SPLIT.search(line)
            if match is None:
                raise ValueError(f"Manifest split missing at line {line_no}")
            split = match.group(1)
            if split == b"test":
                test_lines_skipped += 1
                continue  # Never parse any other Test field.
            if split not in (b"train", b"val"):
                raise ValueError(f"Unexpected manifest split at line {line_no}")
            item = json.loads(line)
            name = item["class"]
            split_name = split.decode("ascii")
            if name not in CLASS_ORDER or item["split"] != split_name:
                raise ValueError(f"Class/split mismatch at line {line_no}")
            rel = item["png_rel"]
            path = dataset / rel
            if (path.parent != dataset / "images" / split_name / name or path.suffix.lower() != ".png"
                    or not path.is_file()):
                raise ValueError(f"Missing or misplaced Train/Val PNG: {rel}")
            if rel in expected_paths or item["identity"] in seen_identities:
                raise ValueError(f"Duplicate Train/Val PNG or window identity: {rel}")
            expected_paths.add(rel)
            seen_identities.add(item["identity"])
            if sha(path) != item["png_sha256"]:
                raise ValueError(f"Train/Val PNG SHA mismatch: {rel}")
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (9, 9):
                    raise ValueError(f"Wrong Train/Val PNG shape/mode: {rel}")
                if hashlib.sha256(image.tobytes()).hexdigest() != item["pixel_sha256"]:
                    raise ValueError(f"Train/Val pixel SHA mismatch: {rel}")
            counts[(split_name, name)] += 1
    for split in ("train", "val"):
        for name, expected in zip(CLASS_ORDER, EXPECTED_COUNTS[split]):
            if counts[(split, name)] != expected:
                raise ValueError(f"Train/Val class count mismatch: {split}/{name}")
            folder = dataset / "images" / split / name
            for candidate in folder.iterdir():
                if candidate.relative_to(dataset).as_posix() not in expected_paths:
                    raise ValueError(f"Extra Train/Val file: {candidate}")
    return {"protocol_sha256": PROTOCOL_SHA256, "manifest_sha256": MANIFEST_SHA256,
            "manifest_bytes": MANIFEST_BYTES, "train_val_png_verified": sum(counts.values()),
            "counts": {f"{split}/{name}": counts[(split, name)] for split in ("train", "val") for name in CLASS_ORDER},
            "test_lines_split_only_skipped": test_lines_skipped, "test_png_opened": False}
