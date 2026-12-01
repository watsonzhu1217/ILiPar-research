"""Static frozen-protocol and 11-model source SHA audit; no model construction."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from r20.experiment_config import validate_proposal  # noqa: E402


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if not output.is_relative_to((HERE / "outputs").resolve()) or output.exists():
        raise ValueError("Output must be a new ignored Round 20 file")
    proposal_path = HERE / "configs/training_protocol_proposal.json"
    config = json.loads(proposal_path.read_text(encoding="utf-8"))
    validate_proposal(config)
    registry_rel = Path(config["model_registry"])
    if registry_rel.is_absolute() or ".." in registry_rel.parts:
        raise ValueError("Unsafe model registry path")
    registry_path = ROOT / registry_rel
    if sha256(registry_path) != config["model_registry_sha256"]:
        raise ValueError("Model registry SHA mismatch")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))["models"]
    if list(registry) != config["model_names"] or len(registry) != 11:
        raise ValueError("Eleven-model registry/order mismatch")
    results = {}
    for name, spec in registry.items():
        source = ROOT / spec["source"]
        actual = sha256(source)
        if actual != spec["source_sha256"]:
            raise ValueError(f"Historical model source drift: {name}")
        if spec["input_shape_chw"] != [3, 9, 9] or spec["output_classes"] != 5:
            raise ValueError(f"Model input/output drift: {name}")
        results[name] = {"source": spec["source"], "source_sha256": actual,
                         "parameters": spec["parameters"],
                         "temporal_order_mode": "correct" if spec["temporal_modes"] else None,
                         "external_pretrained_weights_loaded": False}
    result = {"status": "PASS", "proposal_sha256": sha256(proposal_path),
              "model_registry_sha256": sha256(registry_path),
              "models": results, "model_count": len(results),
              "training_authorized": False, "formal_training_executed": False,
              "test_pixels_read": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "model_count": result["model_count"],
                      "training_authorized": False}))


if __name__ == "__main__":
    main()
