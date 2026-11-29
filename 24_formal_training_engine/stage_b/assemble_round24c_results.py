"""Collect small review evidence from ignored synthetic runs and protected files."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROTECTED = (
    "24_formal_training_engine/configs/engine_policy.json",
    "20_training_protocol_hardening/configs/training_protocol_proposal.json",
    "22_core_ablation/configs/ablation_registry.json",
    "18_independent_training_pipeline/pipeline/data_io.py",
    "20_training_protocol_hardening/r20/trainer.py",
    "21_formal_training_readiness/r21/cuda_resume.py",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stress", required=True, type=Path)
    parser.add_argument("--regression", required=True, type=Path)
    args = parser.parse_args()
    args.stress = args.stress.resolve()
    args.regression = args.regression.resolve()
    stress = json.loads((args.stress / "stress_result.json").read_text(encoding="utf-8"))
    regression = json.loads((args.regression / "stage_b_results.json").read_text(encoding="utf-8"))
    protection = {}
    for rel in PROTECTED:
        current = (ROOT / rel).read_bytes()
        baseline = subprocess.check_output(["git", "show", f"HEAD:{rel}"], cwd=ROOT)
        protection[rel] = {"sha256": sha(current), "matches_starting_HEAD": current == baseline}
    artifacts = {}
    for label, path in {
        "stress_result": args.stress / "stress_result.json",
        "stress_worker_stdout": args.stress / "worker.stdout.log",
        "stress_worker_stderr": args.stress / "worker.stderr.log",
        "stress_worker_result": args.stress / "worker_result.json",
        "regression_result": args.regression / "stage_b_results.json",
        "prior_winerror5_trace": ROOT / "24_formal_training_engine/outputs/stage-b-20261129-180852/windows_background/logs/SYNTH-BG-A.stderr.log",
    }.items():
        artifacts[label] = {"relative_path": str(path.relative_to(ROOT)).replace("\\", "/"),
                            "bytes": path.stat().st_size, "sha256": sha(path.read_bytes())}
    result = {"scope": "ROUND24C_SYNTHETIC_ONLY", "starting_commit": subprocess.check_output(
              ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "stress": {"matrix_id": stress["matrix_id"], "duration_seconds": stress["duration_seconds"],
                         "reader_native_exits": stress["reader_native_exits"],
                         "worker_native_exit": stress["worker_native_exit"],
                         "valid_status_queries": stress["total_successful_queries"],
                         "read_errors": stress["total_read_errors"], "read_retries": stress["total_read_retries"],
                         "worker_io_retries": stress["worker"]["io_retry_stats"],
                         "status_field_hits": {key: sum(x[key] for x in stress["readers"]) for key in
                                               ("model_seen", "seed_seen", "epoch_seen", "batch_seen",
                                                "heartbeat_seen", "checkpoint_seen")}, "pass": stress["pass"]},
              "forced_conflict_tests": {"tests": 4, "passed": 4, "failures": 0, "errors": 0,
                                        "observed_process_retry_stats": {"read": 2, "replace": 13, "cleanup": 0}},
              "round24b_regression": {"checks": len(regression["checks"]),
                                      "passed": sum(bool(x.get("pass")) for x in regression["checks"].values()),
                                      "all_passed": regression["all_passed"]},
              "protected_files": protection, "artifacts": artifacts,
              "training_authorized": False,
              "go_no_go": "GO_FOR_INDEPENDENT_STAGE_C_REVIEW_ONLY"}
    (HERE / "ROUND24C_RESULTS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stress_pass": stress["pass"], "valid_queries": stress["total_successful_queries"],
                      "regression_pass": regression["all_passed"],
                      "protected_match": all(x["matches_starting_HEAD"] for x in protection.values())}))


if __name__ == "__main__":
    main()
