"""Bounded Train/Val PNG loader timing on the frozen Round 19 ten-image list.

No Test image is opened; this is a tiny Windows worker compatibility check,
not an epoch throughput benchmark or a model evaluation.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "18_independent_training_pipeline"))

import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from pipeline.constants import CLASS_ORDER, CLASS_TO_INDEX  # noqa: E402
from pipeline.data_io import load_png, sha256_stream  # noqa: E402
from r20.experiment_config import git_guard  # noqa: E402
from r20.reproducibility import seed_worker  # noqa: E402

SAMPLE_MANIFEST = ROOT / "19_training_chain_validation/reports/fixed_sample_manifest.json"
SAMPLE_MANIFEST_SHA256 = "e15ac922a91f267b49c377e85fddbd5b40c22b6c7dd08767d7d5656c36b128cb"
SEED = 20261128


class FixedFiveSampleDataset(Dataset):
    def __init__(self, split: str, entries: list[dict]):
        if split not in ("train", "val") or len(entries) != 5:
            raise ValueError("Only five frozen Train or Val samples are permitted")
        self.entries = []
        for index, item in enumerate(entries):
            relative = Path(item["relative_path"])
            absolute = (ROOT / relative).resolve()
            if (not absolute.is_relative_to(ROOT.resolve())
                    or relative.parts[-3] != split
                    or relative.parts[-2] != CLASS_ORDER[index]
                    or item["class_name"] != CLASS_ORDER[index]
                    or item["label"] != CLASS_TO_INDEX[CLASS_ORDER[index]]
                    or relative.suffix.lower() != ".png"
                    or "test" in relative.parts):
                raise ValueError("Fixed sample path/class/split identity mismatch")
            if sha256_stream(absolute) != item["file_sha256"]:
                raise ValueError("Fixed PNG SHA changed")
            self.entries.append((absolute, int(item["label"])))

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path, label = self.entries[index]
        return load_png(path), label


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--max-workers", type=int, default=4, choices=(0, 2, 4))
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("Unsafe run ID")
    git = git_guard(args.source_sha)
    if sha256_stream(SAMPLE_MANIFEST) != SAMPLE_MANIFEST_SHA256:
        raise ValueError("Round 19 fixed sample manifest changed")
    fixed = json.loads(SAMPLE_MANIFEST.read_text(encoding="utf-8"))
    if fixed.get("seed") != SEED or fixed.get("test_pixels_read") is not False:
        raise ValueError("Fixed sample identity changed")
    if set(fixed.get("samples", {})) != {"train", "val"}:
        raise ValueError("Test samples must not enter loader probe")
    datasets = {split: FixedFiveSampleDataset(split, fixed["samples"][split])
                for split in ("train", "val")}
    run_dir = HERE / "outputs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    report = {"status": "INCOMPLETE", "git": git, "source_sha": args.source_sha,
              "fixed_sample_manifest_sha256": SAMPLE_MANIFEST_SHA256,
              "seed": SEED, "splits": ["train", "val"],
              "test_pixels_read": False, "model_forward_executed": False,
              "official_png_reads_per_split_and_worker_setting": 5,
              "worker_settings_attempted": [], "measurements": []}
    try:
        for workers in (0, 2, 4):
            if workers > args.max_workers:
                break
            report["worker_settings_attempted"].append(workers)
            for split in ("train", "val"):
                generator = torch.Generator().manual_seed(SEED)
                loader = DataLoader(datasets[split], batch_size=5, shuffle=False,
                                    num_workers=workers, pin_memory=False,
                                    worker_init_fn=seed_worker if workers else None,
                                    generator=generator, timeout=30 if workers else 0)
                start = time.perf_counter()
                images, labels = next(iter(loader))
                elapsed = time.perf_counter() - start
                if (tuple(images.shape) != (5, 3, 9, 9)
                        or images.dtype != torch.float32 or labels.dtype != torch.long
                        or labels.tolist() != list(range(5))
                        or not bool(torch.isfinite(images).all())
                        or float(images.min()) < 0 or float(images.max()) > 1):
                    raise ValueError("Bounded loader tensor/class/pixel contract mismatch")
                report["measurements"].append({"split": split, "num_workers": workers,
                                               "batch_size": 5, "images_decoded": 5,
                                               "elapsed_seconds": elapsed,
                                               "shape": list(images.shape),
                                               "labels": labels.tolist(),
                                               "reader": "pipeline.data_io.load_png"})
        report["status"] = "PASS"
    except Exception as error:
        report["status"] = "FAIL"
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
    output = run_dir / "loader_probe.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "run_dir": str(run_dir),
                      "workers": report["worker_settings_attempted"],
                      "measurements": len(report["measurements"]),
                      "test_pixels_read": False}, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
