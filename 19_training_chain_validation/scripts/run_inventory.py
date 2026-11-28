"""Enumerate the full filesystem without test-image decoding or model execution."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "18_independent_training_pipeline"))

from r19.inventory import inventory_all_cells, verify_loaders_and_sample, write_inventory  # noqa: E402


def main():
    output = HERE / "outputs/dataset_inventory.json"
    sample_path = HERE / "outputs/fixed_sample_manifest.json"
    if output.exists() or sample_path.exists():
        raise FileExistsError("Refusing to overwrite prior inventory")
    report = inventory_all_cells()
    verify_loaders_and_sample(report)
    report["generated_utc"] = datetime.now(timezone.utc).isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_inventory(report, output)
    sample_path.write_text(json.dumps({"seed": report["seed"], "samples": report["samples"],
                                       "test_pixels_read": False}, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"total_png": report["total_png"], "train": report["loaders"]["train"],
                      "val": report["loaders"]["val"], "sample_manifest": str(sample_path),
                      "test_pixels_read": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
