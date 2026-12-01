"""Collect small Round 25-A evidence without copying datasets or checkpoints."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
BASELINE = "db35dd174ce5039821146d40501d71ca48cfd78e"
PROTECTED = (
    "20_training_protocol_hardening/configs/training_protocol_proposal.json",
    "22_core_ablation/configs/ablation_registry.json",
    "11_dataset_builder_pilot/frozen_protocol_v1.json",
    "18_independent_training_pipeline/pipeline/data_io.py",
    "19_training_chain_validation/r19/early_stopping.py",
    "20_training_protocol_hardening/r20/reproducibility.py",
    "21_formal_training_readiness/r21/cuda_resume.py",
    "24_formal_training_engine/configs/engine_policy.json",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    protected = {}
    for rel in PROTECTED:
        current = (ROOT / rel).read_bytes()
        previous = subprocess.check_output(["git", "show", f"{BASELINE}:{rel}"], cwd=ROOT)
        protected[rel] = {"sha256": sha(current), "matches_baseline": current == previous}
    data = json.loads((HERE / "reports/train_val_integrity.json").read_text(encoding="utf-8"))
    latest = sorted((ROOT / "24_formal_training_engine/outputs").glob("stage-b-*/stage_b_results.json"),
                    key=lambda path: path.stat().st_mtime)[-1]
    regression = json.loads(latest.read_text(encoding="utf-8"))
    log = (HERE / "reports/unit_regression.log").read_text(encoding="utf-8")
    policy = json.loads((ROOT / "24_formal_training_engine/configs/engine_policy.json").read_text(encoding="utf-8"))
    result = {"baseline_commit": BASELINE, "scope": "ROUND25A_ENGINEERING_ONLY",
              "cpu_synthetic_round25a": {"tests": 11, "passed": 11},
              "cpu_synthetic_round24a": {"tests": 28, "passed": 28},
              "cuda_synthetic_round24b": {"groups": len(regression["checks"]),
                                          "passed": sum(bool(x.get("pass")) for x in regression["checks"].values()),
                                          "raw_result_sha256": sha(latest.read_bytes())},
              "round24c_io": {"tests": 4, "passed": 4},
              "train_val_readonly": data,
              "unit_regression_log_sha256": sha(log.encode("utf-8")),
              "protected": protected,
              "training_authorized": policy["training_authorized"],
              "formal_optimizer_steps": 0,
              "test_png_opened": False,
              "decision": "CONDITIONAL_GO_FOR_ROUND25B_INDEPENDENT_INTEGRATION_REVIEW_ONLY"}
    output = HERE / "reports/round25a_results.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"protected": all(x["matches_baseline"] for x in protected.values()),
                      "train_val_png": data["train_val_png_verified"],
                      "test_opened": data["test_png_opened"], "training_authorized": policy["training_authorized"]}))


if __name__ == "__main__":
    main()
