"""CPU-only synthetic tests; never import the historical dataset reader."""

import copy
import contextlib
import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[2]
MODELDIR = ROOT / "22_core_ablation/models"
ROUND18 = ROOT / "18_independent_training_pipeline"
for path in (str(MODELDIR), str(ROUND18)):
    if path not in sys.path:
        sys.path.insert(0, path)
from ablation_factory import CBR_PATHS, _get, build_pair, load_registry, sha256, shared_state, state_sha  # noqa: E402
from ablation_models import SingleBranchCBR  # noqa: E402
from models.forward_adapters import forward_logits, image_to_sequence  # noqa: E402
from pipeline.model_factory import build_model  # noqa: E402


class AblationCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c2 = build_pair("C2", 20261128)
        cls.c4 = build_pair("C4", 20261128)

    def test_registry_isolated_from_main(self):
        cfg = load_registry()
        main = json.loads((ROUND18 / "configs/model_registry.json").read_text(encoding="utf-8"))
        self.assertEqual(len(main["models"]), 11)
        self.assertNotIn("IDWPar_100_SB", main["models"])
        self.assertNotIn("ISTPar_100_LSTM", main["models"])
        self.assertFalse(cfg["training_authorized"])
        self.assertEqual(cfg["guarded_files"]["18_independent_training_pipeline/configs/model_registry.json"],
                         sha256(ROUND18 / "configs/model_registry.json"))

    def test_c2_parameter_counts(self):
        self.assertEqual(sum(p.numel() for p in self.c2["treatment"].parameters()), 2430117)
        self.assertEqual(sum(p.numel() for p in self.c2["control"].parameters()), 2427813)
        self.assertEqual(2430117 - 2427813, 2304)

    def test_c2_six_positions_and_geometry(self):
        expected = [(64, 8), (128, 4), (256, 2), (32, 2), (96, 2), (192, 2)]
        for path, (channels, stride) in zip(CBR_PATHS, expected):
            block = _get(self.c2["control"], path)
            self.assertIsInstance(block, SingleBranchCBR)
            conv = block.rbr_dense.conv
            self.assertEqual((conv.in_channels, conv.out_channels, conv.groups), (channels,) * 3)
            self.assertEqual(conv.stride, (stride, stride))
            self.assertEqual(conv.padding, (1, 1))
            self.assertEqual(conv.kernel_size, (3, 3))

    def test_c2_shared_parameters_and_bn_buffers_exact(self):
        result = shared_state(self.c2["treatment"], self.c2["control"], "C2")
        self.assertTrue(result["exact"])
        self.assertEqual(result["shared_state_sha256"], result["control_shared_state_sha256"])
        self.assertTrue(any("num_batches_tracked" in k for k in self.c2["control"].state_dict()))

    def test_c2_no_one_by_one_branch_or_unused_parameters(self):
        control = copy.deepcopy(self.c2["control"]).train()
        self.assertFalse(any("rbr_1x1" in k for k in control.state_dict()))
        self.assertFalse(any(hasattr(_get(control, path), "rbr_1x1") for path in CBR_PATHS))
        x = torch.rand((2, 3, 9, 9))
        forward_logits(control, x).sum().backward()
        self.assertTrue(all(p.grad is not None for p in control.parameters() if p.requires_grad))

    def test_c2_forward_shapes_and_finite(self):
        model = self.c2["control"].eval()
        for batch in (1, 2, 16):
            logits = forward_logits(model, torch.rand((batch, 3, 9, 9)))
            self.assertEqual(tuple(logits.shape), (batch, 5))
            self.assertTrue(torch.isfinite(logits).all())

    def test_c2_local_bn_folding(self):
        model = copy.deepcopy(self.c2["control"]).eval()
        generator = torch.Generator().manual_seed(1234)
        for path in CBR_PATHS:
            block = _get(model, path)
            channels = block.rbr_dense.conv.in_channels
            x = torch.randn((2, channels, 9, 9), generator=generator)
            before = block(x).detach().clone()
            block.switch_to_deploy()
            after = block(x).detach().clone()
            self.assertTrue(torch.allclose(before, after, rtol=1e-4, atol=1e-5), path)
            self.assertFalse(hasattr(block, "rbr_dense"))

    def test_c2_model_level_deploy(self):
        model = copy.deepcopy(self.c2["control"]).eval()
        x = torch.rand((2, 3, 9, 9), generator=torch.Generator().manual_seed(20261128))
        before = forward_logits(model, x).detach().clone()
        model.switch_to_deploy()
        after = forward_logits(model, x).detach().clone()
        self.assertTrue(torch.allclose(before, after, rtol=1e-4, atol=1e-5))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2427045)

    def test_c4_parameter_counts(self):
        self.assertEqual(sum(p.numel() for p in self.c4["treatment"].gru.parameters()), 10464)
        self.assertEqual(sum(p.numel() for p in self.c4["control"].lstm.parameters()), 13952)
        self.assertEqual(sum(p.numel() for p in self.c4["treatment"].parameters()), 373226)
        self.assertEqual(sum(p.numel() for p in self.c4["control"].parameters()), 376714)

    def test_c4_shared_parameters_and_bn_buffers_exact(self):
        result = shared_state(self.c4["treatment"], self.c4["control"], "C4")
        self.assertTrue(result["exact"])
        self.assertEqual(result["shared_state_sha256"], result["control_shared_state_sha256"])
        self.assertTrue(any("num_batches_tracked" in k for k in self.c4["control"].state_dict()))

    def test_c4_only_recurrent_cell_changes(self):
        model = self.c4["control"]
        self.assertFalse(hasattr(model, "gru"))
        self.assertIsInstance(model.lstm, nn.LSTM)
        self.assertEqual((model.lstm.input_size, model.lstm.hidden_size, model.lstm.num_layers,
                          model.lstm.batch_first), (9, 32, 2, True))

    def test_c4_correct_temporal_order(self):
        x = torch.arange(243, dtype=torch.float32).reshape(1, 3, 9, 9)
        sequence = image_to_sequence(x, "correct")
        self.assertEqual(tuple(sequence.shape), (1, 27, 9))
        self.assertTrue(torch.equal(sequence[0, 0], torch.tensor([0, 81, 162, 1, 82, 163, 2, 83, 164], dtype=torch.float32)))

    def test_c4_lstm_path_and_output(self):
        model = self.c4["control"].eval()
        called = []
        handle = model.lstm.register_forward_hook(lambda *_: called.append(True))
        try:
            for batch in (1, 2, 16):
                logits = forward_logits(model, torch.rand((batch, 3, 9, 9)))
                self.assertEqual(tuple(logits.shape), (batch, 5))
                self.assertTrue(torch.isfinite(logits).all())
        finally:
            handle.remove()
        self.assertEqual(len(called), 3)

    def test_c4_logit_fusion_is_exact_mean(self):
        model = self.c4["control"].eval()
        parts = {}
        hooks = [model.fc1.register_forward_hook(lambda _m, _i, out: parts.update(temporal=out.detach().clone())),
                 model.fc2.register_forward_hook(lambda _m, _i, out: parts.update(spatial=out.detach().clone()))]
        try:
            with torch.no_grad():
                logits = forward_logits(model, torch.rand((2, 3, 9, 9), generator=torch.Generator().manual_seed(74)))
        finally:
            for hook in hooks:
                hook.remove()
        self.assertTrue(torch.equal(logits, (parts["spatial"] + parts["temporal"]) * 0.5))

    def test_c4_backward_finite_nonzero_without_optimizer(self):
        model = copy.deepcopy(self.c4["control"]).train()
        logits = forward_logits(model, torch.rand((2, 3, 9, 9)))
        nn.CrossEntropyLoss()(logits, torch.tensor([0, 1])).backward()
        grads = [p.grad for p in model.lstm.parameters()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum().item() > 0 for g in grads))

    def test_same_seed_reproduces_both_pair_states(self):
        for kind in ("C2", "C4"):
            for seed in (20261128, 20261129, 20261130):
                first = build_pair(kind, seed)
                again = build_pair(kind, seed)
                self.assertEqual(first["treatment_state_sha256"], again["treatment_state_sha256"])
                self.assertEqual(first["control_state_sha256"], again["control_state_sha256"])
                self.assertEqual(first["shared"]["shared_state_sha256"], again["shared"]["shared_state_sha256"])

    def test_pair_construction_preserves_caller_rng(self):
        state = torch.get_rng_state().clone()
        loader_generator = torch.Generator().manual_seed(2718)
        loader_state = loader_generator.get_state().clone()
        build_pair("C4", 20261129)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(loader_state, loader_generator.get_state()))
        self.assertEqual(self.c4["data_order_seed"], 20261128)
        self.assertEqual(self.c4["training_config_status"], "PROPOSAL_ONLY")

    def test_treatment_matches_direct_round18_factory(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(20261128)
            direct = build_model("IDWPar_100")
        self.assertEqual(self.c2["treatment_state_sha256"], state_sha(direct.state_dict()))

    def test_throughput_default_refuses_real_io(self):
        spec = importlib.util.spec_from_file_location("round22_probe", ROOT / "22_core_ablation/scripts/full_pass_throughput_probe.py")
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                probe.main([])
        self.assertEqual(ctx.exception.code, 2)

    def test_throughput_engine_synthetic_no_update(self):
        spec = importlib.util.spec_from_file_location("round22_probe_synthetic", ROOT / "22_core_ablation/scripts/full_pass_throughput_probe.py")
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        model = nn.Sequential(nn.Conv2d(3, 3, 3, padding=1), nn.BatchNorm2d(3),
                              nn.ReLU(), nn.Flatten(), nn.Linear(243, 5))
        train = DataLoader(TensorDataset(torch.rand((4, 3, 9, 9)), torch.tensor([0, 1, 2, 3])), batch_size=2)
        val = DataLoader(TensorDataset(torch.rand((2, 3, 9, 9)), torch.tensor([3, 4])), batch_size=2)
        result = probe.measure_no_update_pass(model, train, val, "cpu")
        self.assertEqual((result["train"]["samples"], result["val"]["samples"]), (4, 2))
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertFalse(result["optimizer_created"])
        self.assertFalse(result["adam_state_present"])
        self.assertFalse(result["full_training_epoch_equivalent"])
        self.assertFalse(result["weights_updated"])
        self.assertTrue(result["bn_or_other_buffers_changed"])
        self.assertGreaterEqual(result["cpu_rss_sampled_peak_bytes"], result["cpu_rss_bytes_before"])
        self.assertGreater(result["train"]["wall_seconds"], 0)
        self.assertIn("git_commit_full", probe.environment_identity())

    def test_throughput_has_thirteen_configurations_and_pair_identity(self):
        spec = importlib.util.spec_from_file_location("round22_probe_identity", ROOT / "22_core_ablation/scripts/full_pass_throughput_probe.py")
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        self.assertEqual(len(probe.MAIN_IDS + probe.CONTROL_IDS), 13)
        self.assertEqual((probe.BATCH_SIZE, probe.NUM_WORKERS, probe.PIN_MEMORY), (16, 0, False))
        model, digest, pairing = probe.make_candidate_model("IDWPar_100_SB", 20261128)
        self.assertEqual(digest, state_sha(model.state_dict()))
        self.assertEqual(pairing["treatment_state_sha256"], self.c2["treatment_state_sha256"])
        self.assertEqual(pairing["data_order_seed"], 20261128)
        self.assertEqual(pairing["training_config_sha256"], self.c2["training_config_sha256"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_pair_construction_preserves_all_cuda_rng_states(self):
        for kind in ("C2", "C4"):
            before = [state.clone() for state in torch.cuda.get_rng_state_all()]
            build_pair(kind, 20261129)
            after = torch.cuda.get_rng_state_all()
            self.assertEqual(len(before), len(after))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, after)), kind)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_main_model_factory_preserves_all_cuda_rng_states(self):
        spec = importlib.util.spec_from_file_location("round22_probe_rng", ROOT / "22_core_ablation/scripts/full_pass_throughput_probe.py")
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        before = [state.clone() for state in torch.cuda.get_rng_state_all()]
        probe.make_candidate_model("DWPar", 20261128)
        after = torch.cuda.get_rng_state_all()
        self.assertEqual(len(before), len(after))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, after)))

    def test_probe_class_counts_and_memory_scope_synthetic_only(self):
        spec = importlib.util.spec_from_file_location("round22_probe_counts", ROOT / "22_core_ablation/scripts/full_pass_throughput_probe.py")
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        dataset = TensorDataset(torch.empty((3, 3, 9, 9)), torch.tensor([0, 1, 1]))
        dataset.targets = [0, 1, 1]
        loader = DataLoader(dataset, batch_size=2)
        self.assertEqual(probe.observed_class_counts(loader, [1, 2, 0, 0, 0]), [1, 2, 0, 0, 0])
        with self.assertRaises(AssertionError):
            probe.observed_class_counts(loader, [2, 1, 0, 0, 0])
        memory = probe.cpu_memory_bytes()
        self.assertGreater(memory["current_rss_bytes"], 0)
        self.assertGreaterEqual(memory["process_lifetime_peak_rss_bytes"], memory["current_rss_bytes"])


if __name__ == "__main__":
    unittest.main()
