"""Read-only Round18 source SHA, constructor and state-layout precheck."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "18_independent_training_pipeline"))

from pipeline.model_factory import compare_structure, registry  # noqa: E402


def main():
    result = {}
    for name, spec in registry().items():
        source = ROOT / spec["source"]
        actual_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual_sha != spec["source_sha256"]:
            raise ValueError(f"Source SHA drift: {name}")
        mode = "correct" if spec["temporal_modes"] else None
        check = compare_structure(name, mode)
        if (not check["keys_equal"] or not check["shapes_equal"]
                or check["parameters_original"] != spec["parameters"]
                or check["parameters_adapted"] != spec["parameters"]):
            raise ValueError(f"Model structure drift: {name}")
        result[name] = {"source": spec["source"], "source_sha256": actual_sha,
                        "class_or_factory": spec["class_or_factory"],
                        "constructor_positional_args": spec["constructor_positional_args"],
                        "parameters": spec["parameters"], "state_keys_equal": True,
                        "state_shapes_equal": True, "temporal_mode": mode,
                        "external_pretrained_weights_loaded": False}
    output = HERE / "reports/model_registry_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"status": "PASS", "model_count": len(result),
                                  "models": result}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "models": len(result)}))


if __name__ == "__main__":
    main()
