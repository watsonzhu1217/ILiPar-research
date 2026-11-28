"""Read-only 15-cell filesystem enumeration and fixed train/val sample selection."""

import hashlib
import json
import os
import stat
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, SequentialSampler, RandomSampler, Subset

from pipeline.constants import CLASS_ORDER, CLASS_TO_INDEX, DATASET_REL, EXPECTED_COUNTS, ROOT
from pipeline.data_io import inspect_frozen_dataset, load_png, make_loader, sha256_stream

SEED = 20261128
REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def _cell_scan(folder):
    start = time.perf_counter()
    names = []
    unexpected = []
    zero = []
    with os.scandir(folder) as stream:
        for entry in stream:
            info = entry.stat(follow_symlinks=False)
            if getattr(info, "st_file_attributes", 0) & REPARSE or entry.is_symlink():
                unexpected.append({"name": entry.name, "reason": "reparse_or_symlink"})
            elif entry.is_dir(follow_symlinks=False):
                unexpected.append({"name": entry.name, "reason": "subdirectory"})
            elif not entry.is_file(follow_symlinks=False):
                unexpected.append({"name": entry.name, "reason": "nonregular"})
            elif not entry.name.endswith(".png"):
                unexpected.append({"name": entry.name, "reason": "non_png"})
            elif info.st_size == 0:
                zero.append(entry.name)
            else:
                names.append(entry.name)
    return {"png_count": len(names), "non_png_or_abnormal": unexpected, "zero_byte": zero,
            "enumeration_seconds": time.perf_counter() - start}, names


def inventory_all_cells():
    identity = inspect_frozen_dataset(hash_manifest=True)
    base = ROOT / DATASET_REL / "images"
    rows = {}
    samples = {"train": [], "val": []}
    total = 0
    for split in ("train", "val", "test"):
        rows[split] = {}
        split_dir = base / split
        if split_dir.is_symlink() or (getattr(split_dir.lstat(), "st_file_attributes", 0) & REPARSE):
            raise ValueError(f"Reparse split directory: {split_dir}")
        extra = {p.name for p in split_dir.iterdir()} - set(CLASS_ORDER)
        if extra:
            raise ValueError(f"Unexpected split subdirectories: {split} {sorted(extra)}")
        for index, name in enumerate(CLASS_ORDER):
            folder = split_dir / name
            if (not folder.is_dir() or folder.is_symlink()
                    or getattr(folder.lstat(), "st_file_attributes", 0) & REPARSE):
                raise ValueError(f"Missing/reparse cell: {folder}")
            row, filenames = _cell_scan(folder)
            rows[split][name] = row
            total += row["png_count"]
            if row["png_count"] != EXPECTED_COUNTS[split][index] or row["non_png_or_abnormal"] or row["zero_byte"]:
                raise ValueError(f"Filesystem cell mismatch: {split}/{name}: {row}")
            if split in samples:
                filenames.sort()
                token = f"{SEED}:{split}:{name}".encode("ascii")
                chosen = filenames[int.from_bytes(hashlib.sha256(token).digest(), "big") % len(filenames)]
                path = folder / chosen
                samples[split].append({"relative_path": path.relative_to(ROOT).as_posix(),
                                       "class_name": name, "label": CLASS_TO_INDEX[name],
                                       "file_sha256": sha256_stream(path), "bytes": path.stat().st_size})
    if total != 509835:
        raise ValueError(f"Total PNG mismatch: {total}")
    return {"identity": identity, "cells": rows, "total_png": total, "seed": SEED,
            "samples": samples, "test_pixels_read": False}


def verify_loaders_and_sample(inventory):
    loaders = {"train": make_loader("train", batch_size=5, shuffle=True, num_workers=0),
               "val": make_loader("val", batch_size=5, shuffle=False, num_workers=0)}
    expected_lengths = {"train": 308995, "val": 99466}
    batches = {}
    result = {}
    for split, loader in loaders.items():
        if len(loader.dataset) != expected_lengths[split] or loader.dataset.class_to_idx != CLASS_TO_INDEX:
            raise ValueError(f"Loader identity mismatch: {split}")
        if loader.dataset.loader is not load_png:
            raise ValueError("Production loader is not the strict Round18 PNG reader")
        if split == "train" and not isinstance(loader.sampler, RandomSampler):
            raise ValueError("Production train loader must shuffle")
        if split == "val" and not isinstance(loader.sampler, SequentialSampler):
            raise ValueError("Production val loader must be sequential")
        targets = {item["relative_path"] for item in inventory["samples"][split]}
        positions = {Path(path).relative_to(ROOT).as_posix(): i
                     for i, (path, _) in enumerate(loader.dataset.samples)
                     if Path(path).relative_to(ROOT).as_posix() in targets}
        if len(positions) != 5:
            raise ValueError(f"Fixed sample not found in ImageFolder: {split}")
        indices = [positions[item["relative_path"]] for item in inventory["samples"][split]]
        subset = DataLoader(Subset(loader.dataset, indices), batch_size=5, shuffle=False, num_workers=0)
        images, labels = next(iter(subset))
        if images.shape != (5, 3, 9, 9) or images.dtype != torch.float32:
            raise ValueError(f"Tensor shape/dtype mismatch: {split}")
        if labels.dtype != torch.long or labels.tolist() != list(range(5)):
            raise ValueError(f"Label mapping mismatch: {split}")
        if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
            raise ValueError(f"Pixel range mismatch: {split}")
        for i, item in enumerate(inventory["samples"][split]):
            item.update({"tensor_shape": list(images[i].shape), "tensor_dtype": str(images[i].dtype),
                         "pixel_min": float(images[i].min()), "pixel_max": float(images[i].max())})
        batches[split] = (images, labels)
        result[split] = {"dataset_samples": len(loader.dataset), "class_to_index": loader.dataset.class_to_idx,
                         "production_sampler": type(loader.sampler).__name__,
                         "fixed_batch_shape": list(images.shape), "fixed_batch_labels": labels.tolist(),
                         "loader_name": f"{loader.dataset.loader.__module__}.{loader.dataset.loader.__name__}"}
    inventory["loaders"] = result
    return batches


def write_inventory(inventory, path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
