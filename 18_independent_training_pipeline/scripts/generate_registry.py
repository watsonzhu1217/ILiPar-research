"""Deterministically derive the reviewed registry from Round 17 evidence."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUND17 = ROOT / "17_model_source_training_audit"
DEST = ROOT / "18_independent_training_pipeline/configs/model_registry.json"


def generate():
    with (ROUND17 / "model_registry.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with (ROUND17 / "source_sha256_manifest.csv").open(encoding="utf-8", newline="") as handle:
        hashes = {row["path"]: row["sha256"] for row in csv.DictReader(handle)}
    models = {}
    for row in rows:
        name = row["paper_name"]
        if name in ("STPar", "ISTPar_100", "ISTPar_075", "ISTPar_050"):
            args = [9, 32, 2, 5]
            adapter = "temporal"
        elif name == "CANet":
            args = [9, 32, 1, 5]
            adapter = "canet"
        else:
            args = [5]
            adapter = "spatial" if name.startswith(("DWPar", "IDWPar")) else "none"
        models[name] = {
            "source": row["source"], "source_sha256": hashes[row["source"]],
            "class_or_factory": row["python_class"], "category": row["type"],
            "constructor_positional_args": args, "adapter": adapter,
            "parameters": int(row["parameters"]), "trainable": int(row["trainable"]),
            "input_shape_chw": [3, 9, 9], "output_classes": 5,
            "temporal_modes": ["historical", "correct"] if adapter in ("temporal", "canet") else [],
        }
    assert len(models) == 11
    return {"schema_version": "round18-model-registry-v1", "round17_base":
            "69b203110c773b1e1163a6a7cfd790e48014c618", "models": models}


if __name__ == "__main__":
    DEST.write_text(json.dumps(generate(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"registered {len(generate()['models'])} models at {DEST}")
