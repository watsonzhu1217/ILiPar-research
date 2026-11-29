"""CPU-only Stage A suite, 39 initialization identities and protected SHA audit."""
import argparse
import gc
import hashlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROUND = Path(__file__).resolve().parents[1]
ROOT = ROUND.parent
sys.path.insert(0, str(ROUND))
from engine.common import matrix, read_json, sha, write_new_json  # noqa: E402

HISTORICAL = (
    "18_independent_training_pipeline/pipeline/data_io.py",
    "18_independent_training_pipeline/pipeline/model_factory.py",
    "18_independent_training_pipeline/pipeline/constants.py",
    "18_independent_training_pipeline/models/forward_adapters.py",
    "20_training_protocol_hardening/r20/trainer.py",
    "20_training_protocol_hardening/r20/checkpoint.py",
    "20_training_protocol_hardening/r20/launcher.py",
    "20_training_protocol_hardening/r20/reproducibility.py",
    "20_training_protocol_hardening/r20/experiment_config.py",
    "20_training_protocol_hardening/configs/training_protocol_proposal.json",
    "21_formal_training_readiness/r21/cuda_resume.py",
    "21_formal_training_readiness/r21/guards.py",
    "22_core_ablation/configs/ablation_registry.json",
    "22_core_ablation/models/ablation_factory.py",
    "22_core_ablation/models/ablation_models.py",
    "11_dataset_builder_pilot/frozen_protocol_v1.json",
    "18_independent_training_pipeline/configs/model_registry.json",
)


def historical_hashes():
    values = {}
    for relative in HISTORICAL:
        current = sha(ROOT / relative)
        tracked = subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=ROOT)
        head = hashlib.sha256(tracked).hexdigest()
        values[relative] = {"current_sha256": current, "head_sha256": head, "matches_head": current == head}
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROUND / "reports/stage_a_results.json")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Refusing to overwrite {output}")
    before = historical_hashes()
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROUND / "tests"), pattern="test_*.py")
    outcome = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    rows = []
    if outcome.wasSuccessful():
        # This imports Torch only for CPU model construction. No loader or image is used.
        from engine.worker import _make_model
        for task in matrix():
            model, initial, pairing = _make_model(task)
            rows.append({**task, "initialization_state_sha256": initial, "pairing": pairing})
            del model
            gc.collect()
    after = historical_hashes()
    cfg = read_json(ROOT / "22_core_ablation/configs/ablation_registry.json")
    weights = (
        "LiPar-main/new/DW_new/weight_res_seq/ParDWnew_100_epoch15_NS.pth",
        "LiPar-main/new/DW_new/weight_res_seq/ParDWnew_075_epoch15_NS.pth",
        "LiPar-main/new/DW_new/weight_res_seq/ParDWnew_050_epoch15_NS.pth",
        "LiPar-main/new/ST_new/weight_res_seq/ParSTnew_100_epoch15.pth",
        "LiPar-main/new/ST_new/weight_res_seq/ParSTnew_075_epoch15.pth",
        "LiPar-main/new/ST_new/weight_res_seq/ParSTnew_050_epoch15.pth",
    )
    old = read_json(ROOT / "22_core_ablation/reports/ablation_model_preflight_rng_fix_20261129.json")
    expected_weights = old["protected_sha256_before"]
    weight_check = {relative: {"sha256": sha(ROOT / relative),
                               "expected_sha256": expected_weights[relative],
                               "matches": sha(ROOT / relative) == expected_weights[relative]}
                    for relative in weights}
    import torch
    result = {"scope": "Round24 Stage A CPU synthetic; no real data or official optimizer",
              "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
              "python": sys.version.split()[0], "torch": str(torch.__version__),
              "tests_run": outcome.testsRun, "tests_passed": outcome.testsRun - len(outcome.failures) - len(outcome.errors) - len(outcome.skipped),
              "failures": len(outcome.failures), "errors": len(outcome.errors), "skipped": len(outcome.skipped),
              "test_log": stream.getvalue(), "initialization_rows": rows,
              "initialization_count": len(rows), "historical_sha_before": before,
              "historical_sha_after": after, "historical_files_unchanged": before == after,
              "historical_files_match_head": all(item["matches_head"] for item in after.values()),
              "historical_weight_sha": weight_check,
              "historical_weights_match_reviewed_sha": all(item["matches"] for item in weight_check.values()),
              "ablation_registry_status": cfg["status"], "formal_optimizer_steps": 0,
              "real_png_read": 0, "real_train_val_dataloaders_created": 0, "test_access": False,
              "stage_b_cuda_executed": False, "formal_training_executed": False}
    write_new_json(output, result)
    print(json.dumps({"output": str(output), "tests": outcome.testsRun, "passed": result["tests_passed"],
                      "initialization_rows": len(rows), "historical_files_match_head": result["historical_files_match_head"],
                      "weight_sha_match": result["historical_weights_match_reviewed_sha"]}))
    return 0 if outcome.wasSuccessful() and len(rows) == 39 and result["historical_files_unchanged"] and result["historical_files_match_head"] and result["historical_weights_match_reviewed_sha"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
