"""Read-only checks of Round 17 audit evidence; no dataset or model training."""

import csv
import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "17_model_source_training_audit"


class AuditEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = json.loads((AUDIT / "model_parameter_inventory.json").read_text(encoding="utf-8"))
        cls.forward = json.loads((AUDIT / "outputs/forward_smoke_results.json").read_text(encoding="utf-8"))
        cls.weights = json.loads((AUDIT / "weight_compatibility_results.json").read_text(encoding="utf-8"))
        cls.mapping = json.loads((AUDIT / "outputs/dataset_loader_smoke_results.json").read_text(encoding="utf-8"))
        cls.order = json.loads((AUDIT / "outputs/temporal_order_test.json").read_text(encoding="utf-8"))

    def test_eight_core_models_have_finite_five_class_cuda_forward(self):
        for name in ("DWPar", "STPar", "IDWPar_100", "IDWPar_075", "IDWPar_050",
                     "ISTPar_100", "ISTPar_075", "ISTPar_050"):
            with self.subTest(name=name):
                result = self.forward["models"][name]["cuda"]
                self.assertEqual(result["status"], "PASS")
                self.assertEqual(result["logits_shape"], [2, 5])
                self.assertTrue(result["finite"])
                self.assertEqual(result["return_type"], "tuple")

    def test_parameter_registry_matches_measurement(self):
        with (AUDIT / "model_registry.csv").open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 11)
        for row in rows:
            with self.subTest(name=row["paper_name"]):
                measured = self.params["models"][row["paper_name"]]
                self.assertEqual(int(row["parameters"]), measured["total"])
                self.assertEqual(int(row["trainable"]), measured["trainable"])

    def test_weight_formats_are_strictly_distinct(self):
        for item in self.weights["weights"]:
            self.assertEqual(len(item["sha256"]), 64)
            self.assertTrue(item["exists"])
            if item["model"].startswith("IDWPar"):
                train = item["training_structure"]["strict_load"]
                deploy = item["deploy_structure"]["strict_load"]
                self.assertNotEqual(train, deploy)
                self.assertIn("PASS", (train, deploy))

    def test_new_folder_mapping_is_stable_but_differs_from_legacy(self):
        mappings = [self.mapping["splits"][name]["class_to_idx"] for name in ("train", "val", "test")]
        self.assertEqual(mappings[0], mappings[1])
        self.assertEqual(mappings[1], mappings[2])
        self.assertEqual(mappings[0], {"dos": 0, "fuzzy": 1, "gear": 2, "normal": 3, "rpm": 4})
        self.assertNotEqual(mappings[0]["normal"], 0)

    def test_temporal_reshape_changes_order(self):
        self.assertFalse(self.order["legacy_exact"])
        self.assertEqual(self.order["legacy_mismatched_elements"], 240)
        self.assertTrue(self.order["permuted_exact"])
        self.assertEqual(self.order["permuted_mismatched_elements"], 0)

    def test_source_hash_manifest_still_matches_workspace(self):
        with (AUDIT / "source_sha256_manifest.csv").open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 81)
        for row in rows:
            with self.subTest(path=row["path"]):
                path = ROOT / row["path"]
                self.assertEqual(path.stat().st_size, int(row["bytes"]))
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["sha256"])


if __name__ == "__main__":
    unittest.main()
