"""Synthetic/unit checks only. No historical or formal dataset writes."""

import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from pipeline.constants import (CLASS_ORDER, CLASS_TO_INDEX, DATASET_REL, DATASET_RUN_ID,
                                MANIFEST_SHA256, PROTOCOL_SHA256, PROTOCOL_VERSION)  # noqa: E402
from pipeline.data_io import FixedClassImageFolder, load_png, make_loader  # noqa: E402
from pipeline.metrics import five_class_metrics  # noqa: E402
from pipeline.model_adapters import forward_logits, image_to_sequence  # noqa: E402
from pipeline.model_factory import build_model, compare_structure, registry  # noqa: E402
from pipeline.reproducibility import seed_all  # noqa: E402
from pipeline.trainer import validate_training_authorization  # noqa: E402


class Round18Tests(unittest.TestCase):
    def test_fixed_class_mapping_not_alphabetical(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in CLASS_ORDER:
                (Path(tmp) / name).mkdir()
            classes, mapping = FixedClassImageFolder.find_classes(None, tmp)
            self.assertEqual(classes, list(CLASS_ORDER))
            self.assertEqual(mapping, CLASS_TO_INDEX)
            self.assertNotEqual(mapping["normal"], 3)

    def test_synthetic_loader_all_splits_and_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for split in ("train", "val", "test"):
                for label, name in enumerate(CLASS_ORDER):
                    folder = Path(tmp) / DATASET_REL / "images" / split / name
                    folder.mkdir(parents=True)
                    Image.new("RGB", (9, 9), (label, 0, 255)).save(folder / "sample.png")
                loader = make_loader(split, root=tmp, batch_size=5, shuffle=split == "train",
                                     generator=torch.Generator().manual_seed(7))
                images, labels = next(iter(loader))
                self.assertEqual(set(labels.tolist()), set(range(5)))
                self.assertEqual(tuple(images.shape), (5, 3, 9, 9))
                self.assertEqual(images.dtype, torch.float32)
                self.assertEqual(loader.dataset.class_to_idx, CLASS_TO_INDEX)

    def test_loader_shuffle_contract(self):
        with self.assertRaises(ValueError):
            make_loader("train", batch_size=2, shuffle=False)
        with self.assertRaises(ValueError):
            make_loader("val", batch_size=2, shuffle=True)

    def test_strict_png_loader_rejects_non_rgb_and_wrong_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            grayscale = Path(tmp) / "grayscale.png"
            wrong_size = Path(tmp) / "wrong_size.png"
            Image.new("L", (9, 9), 1).save(grayscale)
            Image.new("RGB", (8, 9), (0, 0, 0)).save(wrong_size)
            with self.assertRaises(ValueError):
                load_png(grayscale)
            with self.assertRaises(ValueError):
                load_png(wrong_size)

    def test_sequence_png_roundtrip_and_historical_difference(self):
        raw = np.arange(243, dtype=np.uint8).reshape(27, 9)
        image = Image.fromarray(raw.reshape(9, 9, 3), mode="RGB")
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        stream.seek(0)
        tensor = transforms.ToTensor()(Image.open(stream)).unsqueeze(0)
        correct = image_to_sequence(tensor, "correct").mul(255).round().to(torch.uint8)
        historical = image_to_sequence(tensor, "historical").mul(255).round().to(torch.uint8)
        expected = torch.from_numpy(raw).unsqueeze(0)
        self.assertTrue(torch.equal(correct, expected))
        self.assertEqual(int((historical != expected).sum()), 240)

    def test_temporal_mode_and_shape_rejection(self):
        with self.assertRaises(ValueError):
            image_to_sequence(torch.zeros(2, 3, 9, 9), "unknown")
        with self.assertRaises(ValueError):
            image_to_sequence(torch.zeros(2, 3, 8, 9), "correct")

    def test_all_registered_model_parameter_and_state_keys(self):
        self.assertEqual(len(registry()), 11)
        for name, spec in registry().items():
            with self.subTest(name=name):
                mode = "correct" if spec["temporal_modes"] else None
                check = compare_structure(name, mode)
                self.assertTrue(check["keys_equal"])
                self.assertTrue(check["shapes_equal"])
                self.assertEqual(check["parameters_adapted"], spec["parameters"])

    def test_temporal_mode_explicit_and_adapter_cpu_forward(self):
        for name in ("STPar", "ISTPar_100", "ISTPar_075", "ISTPar_050", "CANet"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    build_model(name)
                model = build_model(name, temporal_order_mode="correct").eval()
                with torch.no_grad():
                    logits = forward_logits(model, torch.zeros(2, 3, 9, 9))
                self.assertEqual(tuple(logits.shape), (2, 5))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_temporal_adapter_cuda_forward(self):
        for name in ("STPar", "ISTPar_100", "ISTPar_075", "ISTPar_050", "CANet"):
            with self.subTest(name=name):
                model = build_model(name, temporal_order_mode="correct").to("cuda").eval()
                with torch.no_grad():
                    logits = forward_logits(model, torch.zeros(2, 3, 9, 9, device="cuda"))
                self.assertEqual(logits.device.type, "cuda")
                self.assertTrue(torch.isfinite(logits).all())
                del model

    def test_forward_logits_tuple_and_bad_output(self):
        class Pair(torch.nn.Module):
            def forward(self, x):
                return torch.zeros(x.shape[0], 5), 1.0

        class Bad(torch.nn.Module):
            def forward(self, x):
                return torch.zeros(x.shape[0], 4)

        images = torch.zeros(2, 3, 9, 9)
        self.assertEqual(tuple(forward_logits(Pair(), images).shape), (2, 5))
        with self.assertRaises(ValueError):
            forward_logits(Bad(), images)

    def test_loss_and_metric_semantics(self):
        labels = torch.arange(5, dtype=torch.long)
        logits = torch.eye(5) * 10
        with torch.no_grad():
            loss = torch.nn.CrossEntropyLoss()(logits, labels)
        self.assertTrue(math.isfinite(float(loss)))
        metrics = five_class_metrics(logits, labels)
        self.assertEqual(metrics["class_order"], list(CLASS_ORDER))
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_metric_rejects_invalid_labels(self):
        with self.assertRaises(ValueError):
            five_class_metrics(torch.zeros(1, 5), torch.tensor([5], dtype=torch.long))

    def test_checkpoint_atomic_strict_roundtrip_in_tempdir(self):
        model = build_model("DWPar")
        spec = registry()["DWPar"]
        meta = {"model_name": "DWPar", "class_to_index": dict(CLASS_TO_INDEX),
                "class_order": list(CLASS_ORDER), "dataset_run_id": DATASET_RUN_ID,
                "protocol_version": PROTOCOL_VERSION, "protocol_sha256": PROTOCOL_SHA256,
                "manifest_sha256": MANIFEST_SHA256, "transform_config": "ToTensor",
                "temporal_order_mode": None, "seed": 13, "best_epoch": 1,
                "best_val_macro_f1": 0.5, "training_config": {"synthetic": True},
                "environment": {"test": True}, "git_commit": "synthetic-only",
                "model_source_sha256": spec["source_sha256"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.pth"
            saved = save_checkpoint(path, model, meta)
            self.assertEqual(len(saved["sha256"]), 64)
            restored = build_model("DWPar")
            loaded = load_checkpoint(path, restored, expected_model_name="DWPar")
            self.assertEqual(loaded["class_to_index"], CLASS_TO_INDEX)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(model.state_dict().values(),
                                                                   restored.state_dict().values())))
            with self.assertRaises(FileExistsError):
                save_checkpoint(path, model, meta)
            with self.assertRaises(RuntimeError):
                load_checkpoint(path, build_model("IDWPar_050"), expected_model_name="DWPar")

    def test_training_authorization_gate(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "configs/training_config_template.json").read_text(encoding="utf-8"))
        with self.assertRaises(PermissionError):
            validate_training_authorization(config, execute_training=False)
        with self.assertRaises(PermissionError):
            validate_training_authorization(config, execute_training=True)
        config["training_authorized"] = True
        with self.assertRaises(ValueError):
            validate_training_authorization(config, execute_training=True)

    def test_seed_and_loader_generator_repeat(self):
        a = seed_all(123).initial_seed()
        first = torch.rand(3)
        b = seed_all(123).initial_seed()
        second = torch.rand(3)
        self.assertEqual(a, b)
        self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
