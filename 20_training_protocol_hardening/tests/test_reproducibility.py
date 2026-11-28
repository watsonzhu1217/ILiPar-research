"""CPU RNG and strict-settings tests; no formal data or model."""

import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from r20.reproducibility import (capture_rng, record_environment, restore_rng,
                                 seed_strict)  # noqa: E402


class ReproducibilityTests(unittest.TestCase):
    def test_strict_seed_repeats_cpu_streams_and_flags(self):
        generator = seed_strict(20261128)
        first = (random.random(), float(np.random.random()),
                 torch.rand(3), torch.randperm(10, generator=generator))
        generator2 = seed_strict(20261128)
        second = (random.random(), float(np.random.random()),
                  torch.rand(3), torch.randperm(10, generator=generator2))
        self.assertEqual(first[:2], second[:2])
        self.assertTrue(torch.equal(first[2], second[2]))
        self.assertTrue(torch.equal(first[3], second[3]))
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
        self.assertFalse(torch.backends.cudnn.benchmark)
        self.assertTrue(torch.backends.cudnn.deterministic)

    def test_rng_and_dataloader_generator_restored_from_safe_checkpoint(self):
        generator = seed_strict(7)
        snapshot = capture_rng(generator)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rng.pth"
            torch.save(snapshot, path)
            safe_snapshot = torch.load(path, weights_only=True, map_location="cpu")
        draws = (random.random(), float(np.random.random()), torch.rand(4),
                 torch.randperm(15, generator=generator))
        restore_rng(safe_snapshot, generator)
        again = (random.random(), float(np.random.random()), torch.rand(4),
                 torch.randperm(15, generator=generator))
        self.assertEqual(draws[:2], again[:2])
        self.assertTrue(torch.equal(draws[2], again[2]))
        self.assertTrue(torch.equal(draws[3], again[3]))

    def test_invalid_seed_and_cuda_env_refused_before_cuda_use(self):
        for seed in (True, -1, 2**32, 1.5):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                seed_strict(seed)
        with patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": "", "PYTHONHASHSEED": "3"}):
            with self.assertRaisesRegex(RuntimeError, "CUBLAS_WORKSPACE_CONFIG"):
                seed_strict(3, device="cuda:0")
        with patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONHASHSEED": "2"}):
            with self.assertRaisesRegex(RuntimeError, "PYTHONHASHSEED"):
                seed_strict(3, device="cuda:0")

    def test_environment_record_after_seed_without_cuda_init(self):
        seed_strict(9)
        with patch("r20.reproducibility.torch.cuda.is_available", return_value=False), \
             patch("r20.reproducibility._driver_version", return_value=None):
            environment = record_environment(9, {"num_workers": 0}, "fp32")
        self.assertEqual(environment["seed"], 9)
        self.assertEqual(environment["dataloader_config"], {"num_workers": 0})
        self.assertFalse(environment["cuda_available"])
        self.assertTrue(environment["deterministic_algorithms"])
        self.assertFalse(environment["deterministic_warn_only"])
        self.assertFalse(environment["amp_enabled"])


if __name__ == "__main__":
    unittest.main()
