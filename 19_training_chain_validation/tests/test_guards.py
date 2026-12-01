"""No gradient or optimizer step in these tests; synthetic temporary files only."""

import copy
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "18_independent_training_pipeline"))

import torch  # noqa: E402

from pipeline.constants import CLASS_ORDER, CLASS_TO_INDEX, DATASET_RUN_ID, MANIFEST_SHA256, PROTOCOL_SHA256, PROTOCOL_VERSION  # noqa: E402
from r19.checkpoint_guard import IDENTITY_KEYS, load_checked, save_checked  # noqa: E402
from r19.config_guard import git_guard, validate_config  # noqa: E402
from r19.early_stopping import EarlyStopping  # noqa: E402


class EarlyStoppingTests(unittest.TestCase):
    def test_continuous_improvement(self):
        gate = EarlyStopping(2)
        for epoch, score in enumerate((0.1, 0.2, 0.3), 1):
            state = gate.update(score, epoch)
            self.assertTrue(state["improved"])
            self.assertFalse(state["stop"])
        self.assertEqual((gate.best_epoch, gate.bad_epochs), (3, 0))

    def test_equal_scores_do_not_reset(self):
        gate = EarlyStopping(2)
        gate.update(0.5, 1)
        self.assertEqual(gate.update(0.5, 2)["bad_epochs"], 1)
        self.assertTrue(gate.update(0.5, 3)["stop"])
        self.assertEqual(gate.best_epoch, 1)

    def test_decline_counts_bad_epochs(self):
        gate = EarlyStopping(3)
        gate.update(0.7, 1)
        gate.update(0.6, 2)
        self.assertEqual(gate.update(0.4, 3)["bad_epochs"], 2)
        self.assertTrue(gate.update(0.2, 4)["stop"])

    def test_improvement_after_plateau_resets(self):
        gate = EarlyStopping(2)
        gate.update(0.4, 1)
        gate.update(0.4, 2)
        state = gate.update(0.5, 3)
        self.assertTrue(state["improved"])
        self.assertEqual((state["best_epoch"], state["bad_epochs"]), (3, 0))

    def test_exact_patience_boundary(self):
        gate = EarlyStopping(2)
        gate.update(0.8, 1)
        self.assertFalse(gate.update(0.7, 2)["stop"])
        self.assertTrue(gate.update(0.6, 3)["stop"])

    def test_min_delta_and_invalid_values(self):
        gate = EarlyStopping(2, min_delta=0.1)
        gate.update(0.2, 1)
        self.assertFalse(gate.update(0.3, 2)["improved"])
        self.assertTrue(gate.update(0.31, 3)["improved"])
        for value in (float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                gate.update(value, 4)


class ConfigAndCheckpointTests(unittest.TestCase):
    @staticmethod
    def config():
        return {"gradient_smoke_authorized": True, "training_authorized": False,
                "dataset_run_id": DATASET_RUN_ID, "protocol_version": PROTOCOL_VERSION,
                "protocol_sha256": PROTOCOL_SHA256, "manifest_sha256": MANIFEST_SHA256,
                "class_order": list(CLASS_ORDER), "class_to_index": dict(CLASS_TO_INDEX),
                "transform": "ToTensor", "image_shape_chw": [3, 9, 9], "model_name": "DWPar",
                "temporal_order_mode": None, "batch_size": 5, "max_epochs": 1,
                "num_workers": 0, "seed": 20261128, "learning_rate": 1e-4,
                "weight_decay": 0, "optimizer": "Adam", "pin_memory": False,
                "device": "cuda:0", "scheduler": None, "resume_checkpoint": None,
                "initialization_strategy": "pytorch_default", "experiment_id": "unit-test",
                "git_commit": "a" * 40,
                "checkpoint_dir": "19_training_chain_validation/outputs/unit-test/ckpt",
                "log_dir": "19_training_chain_validation/outputs/unit-test/log"}

    def test_valid_smoke_config_and_separate_authorization(self):
        cfg = self.config()
        self.assertEqual(validate_config(cfg, execute_gradient_smoke=True, check_paths=False)["model_name"], "DWPar")
        with self.assertRaises(PermissionError):
            validate_config(cfg, execute_gradient_smoke=False, check_paths=False)
        cfg["training_authorized"] = True
        with self.assertRaises(PermissionError):
            validate_config(cfg, execute_gradient_smoke=True, check_paths=False)

    def test_numeric_type_range_and_device_rejections(self):
        for key, bad in (("batch_size", True), ("max_epochs", 0), ("num_workers", -1),
                         ("seed", False), ("learning_rate", float("nan")),
                         ("learning_rate", 0.0), ("weight_decay", -0.1),
                         ("pin_memory", 1), ("device", "cpu")):
            with self.subTest(key=key, bad=bad):
                cfg = self.config()
                cfg[key] = bad
                with self.assertRaises(ValueError):
                    validate_config(cfg, execute_gradient_smoke=True, check_paths=False)

    def test_model_temporal_and_unsupported_options(self):
        for key, bad in (("model_name", "bad"), ("temporal_order_mode", "historical"),
                         ("scheduler", "cosine"), ("resume_checkpoint", "old.pth")):
            cfg = self.config()
            cfg[key] = bad
            with self.assertRaises(ValueError):
                validate_config(cfg, execute_gradient_smoke=True, check_paths=False)

    def test_path_overlap_escape_and_existing_rejected(self):
        cfg = self.config()
        cfg["log_dir"] = cfg["checkpoint_dir"] + "/nested"
        with self.assertRaises(ValueError):
            validate_config(cfg, execute_gradient_smoke=True, check_paths=False)
        cfg = self.config()
        cfg["log_dir"] = "18_independent_training_pipeline/outputs/escape"
        with self.assertRaises(ValueError):
            validate_config(cfg, execute_gradient_smoke=True, check_paths=False)
        cfg = self.config()
        cfg["checkpoint_dir"] = "19_training_chain_validation/outputs"
        with tempfile.TemporaryDirectory() as tmp:
            # Temporary path is safely outside the allowed output root.
            cfg["checkpoint_dir"] = tmp
            with self.assertRaises(ValueError):
                validate_config(cfg, execute_gradient_smoke=True, check_paths=True)

    def test_git_guard_rejects_dirty_branch_and_sha(self):
        good = "a" * 40
        with patch("r19.config_guard._git", side_effect=["audit/19-training-chain-validation", good, ""]), \
             patch("r19.config_guard.subprocess.run") as check:
            check.return_value.returncode = 0
            self.assertEqual(git_guard(good)["status"], "clean")
        for values in (("main", good, ""), ("audit/19-training-chain-validation", "b" * 40, ""),
                       ("audit/19-training-chain-validation", good, "?? stray.txt")):
            with patch("r19.config_guard._git", side_effect=values):
                with self.assertRaises(RuntimeError):
                    git_guard(good)

    def test_checkpoint_full_identity_and_all_negative_fields(self):
        model = torch.nn.Linear(2, 5)
        ident = {"model_name": "DWPar", "model_source_sha256": "b" * 64,
                 "experiment_id": "unit-test", "git_commit": "a" * 40,
                 "temporal_order_mode": None, "class_order": list(CLASS_ORDER),
                 "class_to_index": dict(CLASS_TO_INDEX), "dataset_run_id": DATASET_RUN_ID,
                 "protocol_version": PROTOCOL_VERSION, "protocol_sha256": PROTOCOL_SHA256,
                 "manifest_sha256": MANIFEST_SHA256, "transform_config": "ToTensor", "seed": 7}
        meta = {**ident, "best_epoch": 0, "best_val_macro_f1": None,
                "training_config": {"synthetic": True}, "environment": {"synthetic": True}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "safe.pth"
            save_checked(path, model, meta, ident)
            restored = torch.nn.Linear(2, 5)
            load_checked(path, restored, ident)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(model.state_dict().values(),
                                                                   restored.state_dict().values())))
            with self.assertRaises(FileExistsError):
                save_checked(path, model, meta, ident)
            for key in IDENTITY_KEYS:
                wrong = copy.deepcopy(ident)
                wrong[key] = "wrong" if not isinstance(wrong[key], (list, dict)) else []
                with self.subTest(key=key), self.assertRaises(ValueError):
                    load_checked(path, restored, wrong)
            with self.assertRaises(RuntimeError):
                load_checked(path, torch.nn.Linear(2, 4), ident)


if __name__ == "__main__":
    unittest.main()
