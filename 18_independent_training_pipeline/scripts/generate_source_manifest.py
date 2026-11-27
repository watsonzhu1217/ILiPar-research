"""Write a small SHA-256 inventory for reviewed historical model source files."""

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
REGISTRY = HERE / "configs/model_registry.json"
OUTPUT = HERE / "source_sha256_manifest.csv"


def main():
    specs = json.loads(REGISTRY.read_text(encoding="utf-8"))["models"]
    rows = []
    for source in sorted({spec["source"] for spec in specs.values()}):
        expected = {spec["source_sha256"] for spec in specs.values() if spec["source"] == source}
        actual = hashlib.sha256((ROOT / source).read_bytes()).hexdigest()
        if expected != {actual}:
            raise ValueError(f"Source hash drift: {source}")
        rows.append((source, (ROOT / source).stat().st_size, actual,
                     ";".join(name for name, spec in specs.items() if spec["source"] == source)))
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("source", "bytes", "sha256", "registered_models"))
        writer.writerows(rows)
    print(f"verified_source_files={len(rows)} output={OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
