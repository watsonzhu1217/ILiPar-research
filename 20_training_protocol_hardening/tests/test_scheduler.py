"""CPU synthetic scheduler tests; no formal model or data is used."""

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from r20.scheduler import make_scheduler, scheduler_step  # noqa: E402


class SchedulerTests(unittest.TestCase):
    def test_none_is_explicit_noop(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        scheduler = make_scheduler(optimizer, {"name": "none"})
        self.assertIsNone(scheduler)
        scheduler_step(scheduler, 0.5)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.01)

    def test_plateau_reduces_after_no_improvement(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        scheduler = make_scheduler(optimizer, {"name": "ReduceLROnPlateau",
                                               "factor": 0.5, "patience": 0,
                                               "threshold": 0.0, "min_lr": 0.0001})
        scheduler_step(scheduler, 0.7)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.01)
        scheduler_step(scheduler, 0.7)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.005)

    def test_scheduler_state_roundtrip(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        config = {"name": "ReduceLROnPlateau", "factor": 0.5, "patience": 1}
        scheduler = make_scheduler(optimizer, config)
        for score in (0.5, 0.5):
            scheduler_step(scheduler, score)
        second = torch.nn.Linear(2, 2)
        optimizer2 = torch.optim.Adam(second.parameters(), lr=0.01)
        scheduler2 = make_scheduler(optimizer2, config)
        optimizer2.load_state_dict(optimizer.state_dict())
        scheduler2.load_state_dict(scheduler.state_dict())
        scheduler_step(scheduler, 0.5)
        scheduler_step(scheduler2, 0.5)
        self.assertEqual(optimizer.param_groups[0]["lr"], optimizer2.param_groups[0]["lr"])
        self.assertEqual(scheduler.state_dict(), scheduler2.state_dict())

    def test_rejects_unknown_or_invalid(self):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for config in ({"name": "CosineAnnealingLR"},
                       {"name": "none", "patience": 3},
                       {"name": "ReduceLROnPlateau", "factor": 1.0},
                       {"name": "ReduceLROnPlateau", "patience": True},
                       {"name": "ReduceLROnPlateau", "type": "none"},
                       {"name": "ReduceLROnPlateau", "mode": "min"}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                make_scheduler(optimizer, config)
        with self.assertRaises(ValueError):
            scheduler_step(None, float("nan"))


if __name__ == "__main__":
    unittest.main()
