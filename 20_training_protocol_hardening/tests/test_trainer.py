"""CPU-only fail-fast tests using tiny synthetic tensors, never official models."""

import math
import sys
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r20.experiment_config import CLASS_TO_INDEX, validate_synthetic_config  # noqa: E402
from r20.synthetic_data import TaggedSyntheticDataset, SyntheticTinyNet  # noqa: E402
from r20.trainer import EarlyStopping, train_one_epoch  # noqa: E402


def synthetic_config():
    return {"status": "PROPOSAL_ONLY", "training_authorized": False,
            "synthetic_only": True, "model_name": "SyntheticTinyNet",
            "dataset_run_id": "SYNTHETIC", "class_order": list(CLASS_TO_INDEX),
            "class_to_index": CLASS_TO_INDEX, "selection_metric": "val_macro_f1",
            "device": "cpu", "precision": "fp32", "batch_size": 5,
            "max_epochs": 2, "seed": 20261128, "num_workers": 0,
            "pin_memory": False,
            "optimizer": {"name": "Adam", "learning_rate": 1e-3, "weight_decay": 0.0},
            "scheduler": {"name": "none"},
            "early_stopping": {"patience": 3, "min_delta": 0.0},
            "experiment_id": "synthetic-r20", "git_commit": "a" * 40}


def one_batch():
    images = torch.zeros(5, 3, 9, 9)
    labels = torch.arange(5, dtype=torch.long)
    dataset = TaggedSyntheticDataset(images, labels, torch.arange(5))
    return DataLoader(dataset, batch_size=5, shuffle=False)


class BadLogits(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.value = value

    def forward(self, images):
        return images.new_full((len(images), 5), self.value) + self.weight * 0


class InfGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor):
        return tensor.clone()

    @staticmethod
    def backward(ctx, gradient):
        return gradient * float("inf")


class InfGradNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(3 * 9 * 9, 5)

    def forward(self, images):
        return InfGradient.apply(self.layer(images.flatten(1)))


class CorruptAdam(torch.optim.Adam):
    def step(self, closure=None):
        result = super().step(closure)
        with torch.no_grad():
            self.param_groups[0]["params"][0].fill_(float("inf"))
        return result


class TrainerUnitTests(unittest.TestCase):
    def test_early_stopping_ties_and_patience_boundary(self):
        stopping = EarlyStopping(patience=2, min_delta=0.0)
        self.assertTrue(stopping.update(0.5, 1)["improved"])
        first_tie = stopping.update(0.5, 2)
        self.assertFalse(first_tie["improved"])
        self.assertFalse(first_tie["stop"])
        self.assertEqual(first_tie["best_epoch"], 1)
        second_tie = stopping.update(0.5, 3)
        self.assertTrue(second_tie["stop"])
        self.assertEqual(second_tie["bad_epochs"], 2)

    def test_early_stopping_min_delta(self):
        stopping = EarlyStopping(patience=3, min_delta=0.01)
        stopping.update(0.5, 1)
        self.assertFalse(stopping.update(0.505, 2)["improved"])
        self.assertTrue(stopping.update(0.511, 3)["improved"])
        self.assertEqual(stopping.best_epoch, 3)
        self.assertEqual(stopping.bad_epochs, 0)

    def test_nan_and_inf_logits_are_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=str(value)):
                model = BadLogits(value)
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
                with self.assertRaises(FloatingPointError):
                    train_one_epoch(model, one_batch(), torch.nn.CrossEntropyLoss(),
                                    optimizer, "cpu")
                self.assertEqual(len(optimizer.state), 0)

    def test_nan_loss_is_rejected_before_backward(self):
        class NaNLoss(torch.nn.Module):
            def forward(self, logits, labels):
                del labels
                return logits.sum() * 0 + float("nan")
        model = SyntheticTinyNet()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        with self.assertRaises(FloatingPointError):
            train_one_epoch(model, one_batch(), NaNLoss(), optimizer, "cpu")
        self.assertEqual(len(optimizer.state), 0)

    def test_inf_gradient_is_rejected_before_step(self):
        model = InfGradNet()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        with self.assertRaises(FloatingPointError):
            train_one_epoch(model, one_batch(), torch.nn.CrossEntropyLoss(), optimizer, "cpu")
        self.assertEqual(len(optimizer.state), 0)

    def test_nonfinite_parameter_is_rejected(self):
        model = SyntheticTinyNet()
        optimizer = CorruptAdam(model.parameters(), lr=1e-3)
        with self.assertRaises(FloatingPointError):
            train_one_epoch(model, one_batch(), torch.nn.CrossEntropyLoss(), optimizer, "cpu")
        self.assertTrue(math.isinf(float(next(model.parameters()).flatten()[0])))

    def test_configuration_rejects_formal_and_test_access(self):
        base = synthetic_config()
        validate_synthetic_config(base)
        for key, value in (("training_authorized", True), ("model_name", "DWPar"),
                           ("dataset_run_id", "ilipar-bc-v1-full-20261127-223453"),
                           ("test_loader", object())):
            with self.subTest(key=key), self.assertRaises((ValueError, PermissionError)):
                validate_synthetic_config({**base, key: value})
        for key, value in (("batch_size", True), ("max_epochs", 0),
                           ("num_workers", -1), ("seed", False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_synthetic_config({**base, key: value})
        with self.assertRaises(ValueError):
            validate_synthetic_config({**base, "optimizer": {"name": "Adam", "learning_rate": float("nan"), "weight_decay": 0}})


if __name__ == "__main__":
    unittest.main()
