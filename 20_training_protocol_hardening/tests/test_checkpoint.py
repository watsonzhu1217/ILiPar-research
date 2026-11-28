"""Synthetic CPU checkpoint tests; no formal model or dataset is accessed."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from r20.checkpoint import (FORMAT_VERSION, IDENTITY_KEYS, config_digest,
                            load_checkpoint, save_checkpoint)  # noqa: E402
from r20.reproducibility import capture_rng, seed_strict  # noqa: E402


def synthetic_record():
    model = torch.nn.Linear(2, 5)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = model(torch.ones(3, 2)).square().sum()
    loss.backward()
    optimizer.step()
    generator = seed_strict(123)
    config = {"model_name": "SyntheticLinear", "learning_rate": 0.01,
              "training_authorized": False, "scheduler": {"name": "none"}}
    identity = {"model_name": "SyntheticLinear", "model_source_sha256": "a" * 64,
                "experiment_id": "round20-synthetic", "git_commit": "b" * 40,
                "temporal_order_mode": None,
                "class_order": ["normal", "dos", "fuzzy", "gear", "rpm"],
                "class_to_index": {"normal": 0, "dos": 1, "fuzzy": 2, "gear": 3, "rpm": 4},
                "dataset_run_id": "synthetic-only", "protocol_version": "synthetic-test",
                "protocol_sha256": "c" * 64, "manifest_sha256": "d" * 64,
                "transform_config": "ToTensor", "seed": 123,
                "training_config_sha256": config_digest(config)}
    payload = {"checkpoint_format_version": FORMAT_VERSION, "checkpoint_kind": "last",
               "identity": identity, "model_state_dict": model.state_dict(),
               "optimizer_state_dict": optimizer.state_dict(),
               "scheduler_state_dict": None, "epoch": 1, "best_metric": 0.4,
               "best_epoch": 1,
               "early_stopping": {"best_score": 0.4, "best_epoch": 1, "bad_epochs": 0},
               "rng_state": capture_rng(generator), "training_config": config}
    return model, optimizer, payload


class CheckpointTests(unittest.TestCase):
    def test_safe_roundtrip_strict_model_and_optimizer(self):
        model, optimizer, payload = synthetic_record()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "last-epoch-0001.pth"
            saved = save_checkpoint(path, payload)
            loaded = load_checkpoint(path, payload["identity"], saved["sha256"])
            restored = torch.nn.Linear(2, 5)
            restored.load_state_dict(loaded["model_state_dict"], strict=True)
            restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.01)
            restored_optimizer.load_state_dict(loaded["optimizer_state_dict"])
            for key in model.state_dict():
                self.assertTrue(torch.equal(model.state_dict()[key], restored.state_dict()[key]))
            self.assertEqual(optimizer.state_dict()["param_groups"],
                             restored_optimizer.state_dict()["param_groups"])
            self.assertEqual(loaded["epoch"], 1)
            self.assertEqual(loaded["checkpoint_format_version"], FORMAT_VERSION)

    def test_rejects_overwrite_and_preserves_original_sha(self):
        _, _, payload = synthetic_record()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "best-epoch-0001.pth"
            payload["checkpoint_kind"] = "best"
            saved = save_checkpoint(path, payload)
            with self.assertRaises(FileExistsError):
                save_checkpoint(path, payload)
            self.assertEqual(load_checkpoint(path, payload["identity"], saved["sha256"])["epoch"], 1)
            self.assertFalse(any(Path(temporary).glob(".pending-r20-*")))

    def test_rejects_all_identity_mismatches(self):
        _, _, payload = synthetic_record()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "last.pth"
            digest = save_checkpoint(path, payload)["sha256"]
            for key in IDENTITY_KEYS:
                expected = copy.deepcopy(payload["identity"])
                expected[key] = "wrong" if not isinstance(expected[key], (list, dict)) else []
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    load_checkpoint(path, expected, digest)

    def test_rejects_corrupted_file_before_deserialization(self):
        _, _, payload = synthetic_record()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "last.pth"
            digest = save_checkpoint(path, payload)["sha256"]
            with path.open("ab") as handle:
                handle.write(b"corruption")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_checkpoint(path, payload["identity"], digest)

    def test_rejects_incomplete_or_changed_config(self):
        _, _, payload = synthetic_record()
        incomplete = dict(payload)
        incomplete.pop("rng_state")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                save_checkpoint(Path(temporary) / "incomplete.pth", incomplete)
            changed = copy.deepcopy(payload)
            changed["training_config"]["learning_rate"] = 0.02
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                save_checkpoint(Path(temporary) / "changed.pth", changed)


if __name__ == "__main__":
    unittest.main()
