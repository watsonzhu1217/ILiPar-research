"""Pilot gate tests: synthetic authorization only, no PNG or optimizer."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round26c as pilot


class PilotGateTests(unittest.TestCase):
    def test_model_allowlist(self):
        with self.assertRaises(PermissionError):
            pilot.check_identity("missing", "DWPar", pilot.SEED, 1, "round26c-test")

    def test_seed_allowlist(self):
        with self.assertRaises(PermissionError):
            pilot.check_identity("missing", pilot.MODELS[0], 1, 1, "round26c-test")

    def test_epoch_limit(self):
        with self.assertRaises(PermissionError):
            pilot.check_identity("missing", pilot.MODELS[0], pilot.SEED, 2, "round26c-test")

    def test_run_id_rejects_traversal(self):
        with self.assertRaises(ValueError):
            pilot.check_identity("missing", pilot.MODELS[0], pilot.SEED, 1, "round26c-../bad")

    def test_no_formal_matrix_launcher(self):
        source = Path(pilot.__file__).read_text(encoding="utf-8")
        self.assertNotIn("run_task(", source)
        self.assertNotIn("run_matrix(", source)
        self.assertIn("for name in MODELS:", source)
        self.assertEqual(len(pilot.MODELS), 2)

    def test_pilot_identity_and_output_isolation(self):
        self.assertEqual(pilot.SCOPE, "ROUND26C_PILOT_ONLY")
        self.assertNotEqual(pilot.PILOT_ROOT, ROOT / "training_runs")
        self.assertTrue(pilot.PILOT_ROOT.is_relative_to(ROOT))

    def test_missing_authorization_rejected_before_torch(self):
        with patch.object(pilot, "git", side_effect=lambda *a: {
            ("branch", "--show-current"): pilot.BRANCH,
            ("status", "--porcelain=v1", "--untracked-files=all"): "",
            ("rev-parse", "HEAD"): "a"*40}[a]):
            with self.assertRaises(FileNotFoundError):
                pilot.check_identity(pilot.PILOT_ROOT / "nonexistent-authorization.json",
                                     pilot.MODELS[0], pilot.SEED, 1, "round26c-test")

    def test_test_loader_denied(self):
        sys.path.insert(0, str(ROOT / "24_formal_training_engine"))
        from engine.worker import checked_loader
        with self.assertRaises(PermissionError):
            checked_loader("test", batch_size=16, shuffle=False)

    def test_ignored_output_and_auth(self):
        import subprocess
        for path in (pilot.PILOT_ROOT / "round26c-test", pilot.PILOT_ROOT / "authorization/test.json"):
            self.assertEqual(subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=ROOT).returncode, 0)

    def test_one_epoch_train_val_call_boundary(self):
        source = Path(pilot.__file__).read_text(encoding="utf-8")
        self.assertEqual(source.count("train = _run_epoch("), 1)
        self.assertEqual(source.count("val = _run_epoch("), 1)
        self.assertNotIn("for epoch in range(", source)
        self.assertIn("steps[0] != math.ceil(308995/16)", source)

    def test_pilot_checkpoint_transaction_on_synthetic_payload(self):
        import torch
        sys.path.insert(0, str(ROOT / "24_formal_training_engine"))
        from engine import checkpoints as tx
        from engine.common import digest
        identity={"pilot_scope":pilot.SCOPE,"synthetic_only":True}
        config={"synthetic_only":True,"pilot_max_epochs":1}
        environment={"synthetic_only":True}
        base={"format":tx.FORMAT,"identity":identity,"training_config":config,
              "training_config_sha256":digest(config),"environment":environment,
              "model_state_dict":{"weight":torch.zeros(1)},"completed_epoch":1,
              "best_epoch":1,"best_metric":0.5}
        last=base|{"kind":"last","optimizer_state_dict":{},"scheduler_state_dict":None,
                   "early_stopping":{"bad_epochs":0},"rng_state":{
                       "python":(),"numpy":{},"torch_cpu":torch.zeros(1),
                       "torch_cuda":[],"dataloader_generator":torch.zeros(1)}}
        best=base|{"kind":"best"}
        with tempfile.TemporaryDirectory() as folder:
            run=Path(folder)/"pilot-synthetic"
            state=tx.prepare_run(run,identity,config,environment)
            state=tx.commit_epoch(run,identity,config,state,last,{"epoch":1,"val_macro_f1":0.5},best_payload=best)
            verified,payload=tx.verify_committed_state(run,identity,config)
            self.assertEqual((verified["completed_epoch"],payload["completed_epoch"]),(1,1))
            tx.mark_complete(run,identity,config)
            self.assertTrue((run/"COMPLETE.json").is_file())
            self.assertFalse((run/"INCOMPLETE").exists())


if __name__ == "__main__":
    unittest.main()
