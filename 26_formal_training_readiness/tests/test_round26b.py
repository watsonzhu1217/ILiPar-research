"""CPU-only audit invariants; no real PNG or formal model optimizer."""
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "26_formal_training_readiness/scripts"))
import benchmark_round26b as bench
import summarize_round26b as summ


class Round26BTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads((ROOT / "26_formal_training_readiness/reports/round26b_model_timings.json").read_text(encoding="utf-8"))
        cls.valid = json.loads((ROOT / "26_formal_training_readiness/reports/round26b_checkpoint_valid.json").read_text(encoding="utf-8"))
        cls.summary, cls.budget = summ.calculate(cls.raw, cls.valid)

    def test_01_train_allowed(self):
        self.assertEqual(bench.safe_split("train"), "train")

    def test_02_val_allowed(self):
        self.assertEqual(bench.safe_split("val"), "val")

    def test_03_test_rejected(self):
        with self.assertRaises(PermissionError):
            bench.safe_split("test")

    def test_04_invalid_split_rejected(self):
        with self.assertRaises(PermissionError):
            bench.safe_split("other")

    def test_05_percentile(self):
        self.assertEqual(bench.percentile([1, 3, 5], 50), 3)

    def test_06_stats(self):
        self.assertEqual(bench.stats([1, 3, 5])["mean"], 3)

    def test_07_all_models(self):
        self.assertEqual(len(self.raw["models"]), 13)
        self.assertTrue(all(v["status"] == "PASS" for v in self.raw["models"].values()))

    def test_08_png_counts_and_test_zero(self):
        self.assertEqual(self.raw["actual_png_reads"], {"train": 21632, "val": 10816, "test": 0})

    def test_09_bounded_windows(self):
        for item in self.raw["models"].values():
            self.assertEqual(len(item["windows"]), 2)
            for window in item["windows"].values():
                self.assertEqual(window["train"]["measured_batches"], 48)
                self.assertEqual(window["val"]["measured_batches"], 24)

    def test_10_no_formal_optimizer(self):
        self.assertEqual(self.raw["formal_optimizer_steps"], 0)
        self.assertTrue(all(v["synthetic"]["formal_optimizer_constructed"] is False for v in self.raw["models"].values()))

    def test_11_model_state_restored(self):
        self.assertTrue(all(v["state_restored_exact"] for v in self.raw["models"].values()))

    def test_12_synthetic_checkpoint_coverage(self):
        self.assertEqual(set(self.valid["models"]), set(self.raw["models"]))
        self.assertTrue(all(row["last"]["bytes"] > row["best"]["bytes"] for row in self.valid["models"].values()))

    def test_13_synthetic_storage_independent(self):
        self.assertTrue(all(v["synthetic"]["formal_optimizer_steps"] == 0 for v in self.raw["models"].values()))

    def test_14_timing_components_nonnegative(self):
        for item in self.raw["models"].values():
            for window in item["windows"].values():
                for split in ("train", "val"):
                    for row in window[split]["rows"]:
                        self.assertGreaterEqual(row["read_seconds"], 0)
                        self.assertGreaterEqual(row["transfer_seconds"], 0)
                        self.assertGreaterEqual(row["forward_loss_seconds"], 0)
                        self.assertGreaterEqual(row["backward_seconds"], 0)

    def test_15_gpu_sync_in_code(self):
        source = (ROOT / "26_formal_training_readiness/scripts/benchmark_round26b.py").read_text(encoding="utf-8")
        self.assertIn("torch.cuda.synchronize()", source)

    def test_16_init_and_loader_separate(self):
        row = self.raw["models"]["DWPar"]
        self.assertIn("init_seconds", row)
        self.assertIn("loader_construct_seconds", row["windows"]["1"]["train"])
        self.assertIn("enumeration_seconds", self.raw["dataset_enumeration"]["train"])

    def test_17_matrix_39(self):
        self.assertEqual(len(self.budget["scenarios"]["baseline"]["tasks_39"]), 39)

    def test_18_epoch_workload(self):
        self.assertEqual(self.budget["basis"]["train_batches_per_epoch"], math.ceil(308995/16))
        self.assertEqual(self.budget["basis"]["val_batches_per_epoch"], math.ceil(99466/16))
        for scenario in self.budget["scenarios"].values():
            self.assertLess(scenario["epoch_sensitivity"]["10"]["hours"], scenario["epoch_sensitivity"]["20"]["hours"])
            self.assertLess(scenario["epoch_sensitivity"]["20"]["hours"], scenario["epoch_sensitivity"]["30"]["hours"])

    def test_19_deadline_before_read(self):
        with self.assertRaises(TimeoutError):
            bench.one_window(Mock(), [(0, 0)]*16, "train", seed=1, warmup=0, measured=1, deadline=0)

    def test_20_no_training_runs_output(self):
        # A user's future formal Runs may exist; this audit must never require
        # their deletion or assume that the formal output directory is empty.
        synthetic = ROOT / self.valid["temporary_path"]
        self.assertTrue(synthetic.is_relative_to(ROOT / "24_formal_training_engine/outputs"))
        self.assertEqual(subprocess.run(["git", "check-ignore", "-q", str(synthetic / "probe")],
                                        cwd=ROOT).returncode, 0)
        self.assertTrue(self.raw["formal_training_run"] is False)
        self.assertEqual(self.raw["formal_optimizer_steps"], 0)

    def test_21_initialization_pairing(self):
        for name in ("IDWPar_100_SB", "ISTPar_100_LSTM"):
            self.assertTrue(self.raw["models"][name]["pairing"])
            self.assertEqual(self.raw["models"][name]["pairing"]["direct_treatment_state_sha256"],
                             self.raw["models"][name]["pairing"]["paired_treatment_state_sha256"])

    def test_22_results_identity(self):
        self.assertEqual(self.raw["identity"]["commit"], "1a7d88c5bab3558b786b6fdc44aa925b221f9dbf")
        self.assertFalse(self.raw["identity"]["proposal"]["training_authorized"])


if __name__ == "__main__":
    unittest.main()
