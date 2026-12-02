"""B.1 evidence invariants; no PNG decoding or model execution."""
import hashlib
import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "26_formal_training_readiness"


class Round26B1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = json.loads((R / "reports/round26b1_results.json").read_text(encoding="utf-8"))
        cls.budget = json.loads((R / "reports/round26b1_budget.json").read_text(encoding="utf-8"))
        cls.original = json.loads((R / "reports/round26b_budget.json").read_text(encoding="utf-8"))

    def test_01_worker_coverage_table(self):
        report = (R / "ROUND26B1_WORKER_TIMING_PARITY.md").read_text(encoding="utf-8")
        for term in ("DataLoader", "CPU→GPU", "Forward", "Backward", "梯度有限性", "Adam",
                     "参数有限性", "Val 指标", "Loss 转", "心跳", "RNG", "Checkpoint"):
            self.assertIn(term, report)

    def test_02_strict_flags(self):
        flags = self.result["children"]["strict"]["flags"]
        self.assertEqual(flags["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
        self.assertEqual(flags["PYTHONHASHSEED"], "20261128")
        self.assertTrue(flags["deterministic_algorithms"])
        self.assertTrue(flags["cudnn_deterministic"])
        self.assertFalse(flags["cudnn_benchmark"])
        self.assertFalse(flags["matmul_allow_tf32"])
        self.assertFalse(flags["cudnn_allow_tf32"])
        self.assertEqual(flags["default_dtype"], "torch.float32")

    def test_03_two_independent_modes_and_models(self):
        self.assertEqual(set(self.result["children"]), {"default", "strict"})
        self.assertEqual(len(self.result["children"]["strict"]["models"]), 13)
        self.assertEqual(set(self.result["children"]["strict"]["models"]),
                         set(self.result["children"]["default"]["models"]))

    def test_04_no_formal_optimizer_step(self):
        for child in self.result["children"].values():
            self.assertEqual(child["formal_optimizer_steps"], 0)
            self.assertTrue(all(r["formal_optimizer_constructed"] is False and r["formal_optimizer_steps"] == 0
                                for r in child["models"].values()))

    def test_05_synthetic_parameter_storage(self):
        self.assertTrue(all(r["storage_independent"] for child in self.result["children"].values()
                            for r in child["models"].values()))

    def test_06_val_metric_increment(self):
        for name, row in self.budget["scenarios"]["baseline"]["per_model"].items():
            self.assertGreater(row["add_per_val_batch_seconds"]["metric_update"], 0, name)

    def test_07_no_adam_checkpoint_double_count(self):
        for scenario in self.budget["scenarios"].values():
            for row in scenario["per_model"].values():
                self.assertTrue(row["adam_already_in_previous_train_batch"])
                self.assertTrue(row["checkpoint_already_in_previous_epoch"])
                self.assertGreaterEqual(row["checkpoint_metadata_digest_measured_but_not_added_seconds"], 0)

    def test_08_39_tasks_and_epoch_sensitivity(self):
        for scenario in self.budget["scenarios"].values():
            self.assertEqual(len(scenario["tasks_39"]), 39)
            x = scenario["epoch_sensitivity"]
            self.assertLess(x["10"]["hours"], x["20"]["hours"])
            self.assertLess(x["20"]["hours"], x["30"]["hours"])

    def test_09_test_access_zero(self):
        self.assertTrue(all(child["actual_png_reads"]["test"] == 0
                            for child in self.result["children"].values()))
        self.assertTrue(all(child["actual_png_reads"]["train"] == 0 and child["actual_png_reads"]["val"] == 0
                            for child in self.result["children"].values()))

    def test_10_training_runs_unchanged(self):
        self.assertEqual(self.result["training_runs_before"], self.result["training_runs_after"])
        self.assertTrue(all(child["formal_run_created"] is False for child in self.result["children"].values()))

    def test_11_original_raw_data_preserved(self):
        path = R / "reports/round26b_model_timings.json"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         self.result["baseline_round26b_raw_sha256"])

    def test_12_model_states_restored(self):
        self.assertTrue(all(row["state_restored_exact"] for child in self.result["children"].values()
                            for row in child["models"].values()))

    def test_13_git_ignored_synthetic_location(self):
        path = ROOT / "24_formal_training_engine/outputs/round26b1-test-probe"
        self.assertEqual(subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=ROOT).returncode, 0)


if __name__ == "__main__":
    unittest.main()
