"""Known-answer five-class metrics; no official data or model is touched."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r20.metrics import CLASS_ORDER, FiveClassAccumulator, scores_from_confusion  # noqa: E402


class MetricsTests(unittest.TestCase):
    def test_known_answer_and_missing_classes(self):
        matrix = torch.tensor([[1, 1, 0, 0, 0],
                               [0, 2, 0, 0, 0],
                               [0, 0, 0, 0, 0],
                               [0, 0, 0, 0, 0],
                               [0, 0, 0, 0, 0]])
        result = scores_from_confusion(matrix)
        self.assertEqual(result["class_order"], list(CLASS_ORDER))
        self.assertEqual((result["confusion_rows"], result["confusion_columns"]),
                         ("true_class", "predicted_class"))
        self.assertEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["macro_precision"], 1 / 3)
        self.assertAlmostEqual(result["macro_recall"], 0.3)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0.8) / 5)
        for name in CLASS_ORDER[2:]:
            self.assertEqual(result["per_class"][name]["f1"], 0.0)
            self.assertEqual(result["per_class"][name]["support"], 0)

    def test_accumulator_uses_frozen_order(self):
        labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        pred = torch.tensor([0, 1, 1, 1])
        logits = torch.nn.functional.one_hot(pred, 5).float()
        a = FiveClassAccumulator()
        a.update(logits[:2], labels[:2])
        a.update(logits[2:], labels[2:])
        self.assertEqual(a.compute()["confusion_matrix"],
                         [[1, 1, 0, 0, 0], [0, 2, 0, 0, 0],
                          [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])

    def test_invalid_input_and_zero_denominators(self):
        a = FiveClassAccumulator()
        labels = torch.tensor([0], dtype=torch.long)
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(bad=bad), self.assertRaises(FloatingPointError):
                a.update(torch.tensor([[bad, 0, 0, 0, 0]]), labels)
        with self.assertRaises(ValueError):
            a.update(torch.zeros(1, 5), torch.tensor([5], dtype=torch.long))
        with self.assertRaises(ValueError):
            a.compute()
        with self.assertRaises(ValueError):
            scores_from_confusion(torch.zeros(5, 5, dtype=torch.int64))


if __name__ == "__main__":
    unittest.main()
