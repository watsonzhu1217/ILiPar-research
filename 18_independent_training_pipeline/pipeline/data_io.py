"""Frozen data identity checks and explicit-label image loading."""

import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import datasets, transforms

from .constants import (CLASS_ORDER, CLASS_TO_INDEX, DATASET_REL, DATASET_RUN_ID,
                        EXPECTED_COUNTS, MANIFEST_BYTES, MANIFEST_SHA256, PROTOCOL_REL,
                        PROTOCOL_SHA256, PROTOCOL_VERSION, ROOT)


def sha256_stream(path: Path, chunk_size=8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_png(path: Path):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (9, 9):
            raise ValueError(f"Expected RGB 9x9: {path}")
        tensor = transforms.ToTensor()(image)
    if tensor.shape != (3, 9, 9) or tensor.dtype != torch.float32:
        raise ValueError(f"Wrong image tensor shape/dtype: {path}")
    if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 1:
        raise ValueError(f"Invalid pixel range: {path}")
    return tensor


class FixedClassImageFolder(datasets.ImageFolder):
    """ImageFolder enumeration with frozen semantic order, never alphabetical targets."""

    def find_classes(self, directory):
        directory = Path(directory)
        actual = {p.name for p in directory.iterdir() if p.is_dir()}
        if actual != set(CLASS_ORDER):
            raise ValueError(f"Expected exactly {CLASS_ORDER}; found {sorted(actual)}")
        return list(CLASS_ORDER), dict(CLASS_TO_INDEX)


def make_loader(split, *, batch_size, shuffle, num_workers=0, pin_memory=False,
                generator=None, worker_init_fn=None, root=ROOT):
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val or test")
    if split == "train" and not shuffle:
        raise ValueError("training loader requires shuffle=True")
    if split != "train" and shuffle:
        raise ValueError("validation/test loader requires shuffle=False")
    # ImageFolder's default PIL loader silently converts non-RGB images to RGB.
    # Keep the frozen pixel contract explicit for future full training.
    dataset = FixedClassImageFolder(root=Path(root) / DATASET_REL / "images" / split,
                                    loader=load_png)
    if dataset.class_to_idx != CLASS_TO_INDEX:
        raise RuntimeError("class mapping drift")
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                                        num_workers=num_workers, pin_memory=pin_memory,
                                        generator=generator, worker_init_fn=worker_init_fn)


def inspect_frozen_dataset(root=ROOT, *, hash_manifest=True):
    """Read only small evidence and directory metadata; no PNG enumeration."""
    root = Path(root)
    dataset = root / DATASET_REL
    protocol = root / PROTOCOL_REL
    if not dataset.is_dir() or not protocol.is_file():
        raise FileNotFoundError("Frozen dataset/protocol missing")
    if sha256_stream(protocol) != PROTOCOL_SHA256:
        raise ValueError("Frozen protocol SHA mismatch")
    config = json.loads(protocol.read_text(encoding="utf-8"))
    if config["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("Frozen protocol version mismatch")
    for split, expected in EXPECTED_COUNTS.items():
        actual = tuple(config["expected_total_counts"][split][name] for name in CLASS_ORDER)
        if actual != expected:
            raise ValueError(f"Frozen {split} counts mismatch")
        classes = {p.name for p in (dataset / "images" / split).iterdir() if p.is_dir()}
        if classes != set(CLASS_ORDER):
            raise ValueError(f"Wrong {split} class directories: {sorted(classes)}")
    complete = json.loads((dataset / "COMPLETE.json").read_text(encoding="utf-8"))
    if complete["mode"] != "full" or complete["images"] != 509835:
        raise ValueError("Dataset not marked full/complete")
    manifest = dataset / "manifest.jsonl"
    if manifest.stat().st_size != MANIFEST_BYTES:
        raise ValueError("Manifest size mismatch")
    manifest_hash = sha256_stream(manifest) if hash_manifest else None
    if hash_manifest and manifest_hash != MANIFEST_SHA256:
        raise ValueError("Manifest SHA mismatch")
    if complete["manifest_sha256"] != MANIFEST_SHA256:
        raise ValueError("COMPLETE manifest SHA mismatch")
    return {"dataset_run_id": DATASET_RUN_ID, "protocol_version": PROTOCOL_VERSION,
            "protocol_sha256": PROTOCOL_SHA256, "manifest_bytes": MANIFEST_BYTES,
            "manifest_sha256": manifest_hash, "complete_images": complete["images"],
            "expected_counts": {key: dict(zip(CLASS_ORDER, values)) for key, values in EXPECTED_COUNTS.items()},
            "test_pixels_read": False}


def bounded_real_samples(round17_evidence_path, root=ROOT):
    """Use the frozen Round17 ten-file list; never enumerate test images."""
    evidence = json.loads(Path(round17_evidence_path).read_text(encoding="utf-8"))
    result = {}
    for split in ("train", "val"):
        samples = []
        for item in evidence["splits"][split]["samples"]:
            rel = item["path"]
            path = Path(root) / rel
            if path.parent.name not in CLASS_TO_INDEX or path.parent.parent.name != split:
                raise ValueError("Frozen sample path/label mismatch")
            samples.append((rel, load_png(path), CLASS_TO_INDEX[path.parent.name]))
        if len(samples) != 5 or {x[2] for x in samples} != set(range(5)):
            raise ValueError("Expected one preselected sample per class")
        result[split] = samples
    return result
