"""Proposal-only contract tests; no file data or model is read."""

import copy
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from r20.experiment_config import validate_proposal  # noqa: E402


class ProposalConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((HERE / "configs/training_protocol_proposal.json").read_text(encoding="utf-8"))

    def test_archived_proposal_is_unapproved_and_complete(self):
        validate_proposal(self.config)
        self.assertIs(self.config["training_authorized"], False)
        self.assertEqual(self.config["status"], "PROPOSAL_ONLY")

    def test_rejects_authorized_or_runnable_config(self):
        for key, value in (("training_authorized", True), ("model_name", "DWPar"),
                           ("git_commit", "a" * 40), ("experiment_id", "formal-1"),
                           ("test_pixel_access", True), ("dataset_images", 1)):
            with self.subTest(key=key), self.assertRaises((ValueError, PermissionError)):
                candidate = copy.deepcopy(self.config)
                candidate[key] = value
                validate_proposal(candidate)

    def test_rejects_unapproved_parameter_drifts(self):
        variants = (
            ("optimizer", {"name": "Adam", "learning_rate": float("nan"), "weight_decay": 0.0}),
            ("loss", {"name": "CrossEntropyLoss", "class_weights": [1] * 5}),
            ("scheduler", {"name": "CosineAnnealingLR"}),
            ("seed_set", [1, 1, 2]),
            ("class_order", ["dos", "normal", "fuzzy", "gear", "rpm"]),
        )
        for key, value in variants:
            with self.subTest(key=key), self.assertRaises(ValueError):
                candidate = copy.deepcopy(self.config)
                candidate[key] = value
                validate_proposal(candidate)


if __name__ == "__main__":
    unittest.main()
