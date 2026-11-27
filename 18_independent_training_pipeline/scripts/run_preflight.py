"""Bounded Round18 validation: no training, no test image pixels, no checkpoints."""

import argparse
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

from pipeline.constants import (CLASS_TO_INDEX, DATASET_REL, DATASET_RUN_ID,
                                MANIFEST_SHA256, PROTOCOL_REL, PROTOCOL_SHA256,
                                PROTOCOL_VERSION, ROUND17_SAMPLE_SHA256)  # noqa: E402
from pipeline.data_io import bounded_real_samples, inspect_frozen_dataset, sha256_stream  # noqa: E402
from pipeline.model_adapters import forward_logits, image_to_sequence  # noqa: E402
from pipeline.model_factory import build_model, build_original, compare_structure, registry  # noqa: E402
from pipeline.reproducibility import environment_record  # noqa: E402


def checked_evidence():
    run = ROOT / DATASET_REL
    complete = json.loads((run / "COMPLETE.json").read_text(encoding="utf-8"))
    verification = json.loads((run / "verification.json").read_text(encoding="utf-8"))
    recheck = json.loads((run / "independent_recheck.json").read_text(encoding="utf-16"))
    meta = json.loads((run / "run_meta.json").read_text(encoding="utf-8"))
    if (complete["manifest_sha256"] != MANIFEST_SHA256
            or meta["config_sha256"] != PROTOCOL_SHA256
            or complete["verification_sha256"] != sha256_stream(run / "verification.json")):
        raise ValueError("Build evidence SHA mismatch")
    if meta["protocol_version"] != PROTOCOL_VERSION or meta["target_images"] != 509835:
        raise ValueError("Run metadata protocol/count mismatch")
    if recheck["verified_images"] != 509835 or not recheck["complete_target_met"]:
        raise ValueError("Independent recheck did not pass")
    if recheck["manifest_sha256"] != MANIFEST_SHA256:
        raise ValueError("Independent recheck manifest SHA mismatch")
    if (verification["verification"]["verified_images"] != recheck["verified_images"]
            or not verification["verification"]["all_pixels_labels_splits_exact"]
            or not recheck["all_pixels_labels_splits_exact"]):
        raise ValueError("Builder verification/recheck disagree")
    return {"complete": complete, "run_meta_mode": meta["mode"],
            "verification_images": verification["verification"]["verified_images"],
            "independent_recheck_images": recheck["verified_images"]}


def one_forward(model, device, images, labels):
    model = model.to(device).eval()
    images, labels = images.to(device), labels.to(device)
    if labels.dtype != torch.long or torch.any(labels < 0) or torch.any(labels > 4):
        raise ValueError("Preflight labels must be int64 in [0,4]")
    with torch.no_grad():
        logits = forward_logits(model, images)
        loss = torch.nn.CrossEntropyLoss()(logits, labels)
    if not torch.isfinite(loss) or loss.ndim != 0:
        raise FloatingPointError("Invalid finite scalar loss")
    devices = {"model": str(next(model.parameters()).device), "input": str(images.device),
               "labels": str(labels.device), "logits": str(logits.device), "loss": str(loss.device)}
    if len(set(devices.values())) != 1:
        raise RuntimeError(f"Device mismatch: {devices}")
    return {"logits_shape": list(logits.shape), "finite_loss": True,
            "loss_value": float(loss), "devices": devices}


def temporal_roundtrip():
    raw = np.arange(243, dtype=np.uint8).reshape(27, 9)
    stream = io.BytesIO()
    Image.fromarray(raw.reshape(9, 9, 3), mode="RGB").save(stream, format="PNG")
    stream.seek(0)
    with Image.open(stream) as image:
        tensor = transforms.ToTensor()(image).unsqueeze(0)
    expected = torch.from_numpy(raw).unsqueeze(0)
    correct = image_to_sequence(tensor, "correct").mul(255).round().to(torch.uint8)
    historical = image_to_sequence(tensor, "historical").mul(255).round().to(torch.uint8)
    result = {"raw_shape": list(raw.shape), "tensor_shape": list(tensor.shape),
              "correct_shape": list(correct.shape), "correct_matches": int((correct == expected).sum()),
              "historical_matches": int((historical == expected).sum()),
              "historical_mismatches": int((historical != expected).sum())}
    if result["correct_matches"] != 243 or result["historical_mismatches"] != 240:
        raise AssertionError("Temporal order regression")
    return result


def model_checks(samples):
    specs = registry()
    if len(specs) != 11:
        raise ValueError("Expected 11 registered models")
    result = {}
    sample_items = {split: samples[split] for split in ("train", "val")}
    devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
    for index, name in enumerate(specs):
        spec = specs[name]
        mode = "correct" if spec["temporal_modes"] else None
        structure = compare_structure(name, mode)
        if not structure["keys_equal"] or not structure["shapes_equal"]:
            raise RuntimeError(f"State_dict drift for {name}")
        item = {"structure": structure, "source_sha256": spec["source_sha256"],
                "temporal_order_mode": mode, "devices": {}}
        for device in devices:
            model = build_model(name, temporal_order_mode=mode)
            per_device = {}
            dummy = torch.zeros(2, 3, 9, 9)
            per_device["dummy"] = one_forward(model, device, dummy, torch.tensor([0, 4], dtype=torch.long))
            for split in ("train", "val"):
                selected = [sample_items[split][index % 5], sample_items[split][(index + 1) % 5]]
                images = torch.stack([x[1] for x in selected])
                labels = torch.tensor([x[2] for x in selected], dtype=torch.long)
                per_device[split] = one_forward(model, device, images, labels)
                per_device[split]["sample_paths"] = [x[0] for x in selected]
            item["devices"][device] = per_device
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        result[name] = item
    return result


def historical_equivalence():
    """Same random weights and input. Temporal legacy needs CUDA on this host."""
    names = ("DWPar", "STPar", "IDWPar_100", "IDWPar_075", "IDWPar_050",
             "ISTPar_100", "ISTPar_075", "ISTPar_050", "CANet")
    output = {}
    for name in names:
        spec = registry()[name]
        mode = "historical" if spec["temporal_modes"] else None
        device = "cpu" if name == "CANet" else ("cuda:0" if torch.cuda.is_available() else None)
        if device is None:
            output[name] = {"status": "NOT_RUN", "reason": "historical forward requires CUDA"}
            continue
        torch.manual_seed(9000)
        legacy = build_original(name).to(device).eval()
        adapted = build_model(name, temporal_order_mode=mode).to(device).eval()
        adapted.load_state_dict(legacy.state_dict(), strict=True)
        x = torch.randn(2, 3, 9, 9, device=device)
        with torch.no_grad():
            old = forward_logits(legacy, x)
            new = forward_logits(adapted, x)
        delta = (old - new).abs()
        output[name] = {"status": "PASS" if torch.allclose(old, new, rtol=1e-5, atol=1e-6) else "FAIL",
                        "device": device, "max_abs": float(delta.max()),
                        "rtol": 1e-5, "atol": 1e-6, "state_keys_equal": True}
        del legacy, adapted
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return output


def run(*, output_path=None):
    config = json.loads((HERE / "configs/preflight_config.json").read_text(encoding="utf-8"))
    if config["training_authorized"] is not False or config["class_order"] != list(CLASS_TO_INDEX):
        raise ValueError("Preflight config must keep training disabled and class order fixed")
    if (config["protocol_sha256"] != PROTOCOL_SHA256 or config["manifest_sha256"] != MANIFEST_SHA256
            or config["dataset_root"] != DATASET_REL or config["dataset_run_id"] != DATASET_RUN_ID
            or config["protocol_path"] != PROTOCOL_REL or config["protocol_version"] != PROTOCOL_VERSION
            or config["image_shape_chw"] != [3, 9, 9] or config["transform"] != "ToTensor"):
        raise ValueError("Preflight input identity drift")
    data = inspect_frozen_dataset(hash_manifest=True)
    evidence = checked_evidence()
    sample_evidence = ROOT / "17_model_source_training_audit/outputs/dataset_loader_smoke_results.json"
    if sha256_stream(sample_evidence) != ROUND17_SAMPLE_SHA256:
        raise ValueError("Round17 frozen sample evidence SHA mismatch")
    samples = bounded_real_samples(sample_evidence)
    sample_summary = {split: [{"path": p, "label": y, "shape": list(x.shape),
                               "dtype": str(x.dtype), "min": float(x.min()), "max": float(x.max())}
                              for p, x, y in samples[split]] for split in ("train", "val")}
    models = model_checks(samples)
    equivalence = historical_equivalence()
    temporal = temporal_roundtrip()
    result = {"status": "PASS" if all(x["status"] == "PASS" for x in equivalence.values()) else "FAIL",
              "generated_utc": datetime.now(timezone.utc).isoformat(),
              "git_base": "69b203110c773b1e1163a6a7cfd790e48014c618",
              "environment": environment_record(), "dataset": data, "build_evidence": evidence,
              "sample_summary": sample_summary, "models": models,
              "temporal_matrix": temporal,
              "historical_order_equivalence": equivalence,
              "test_pixels_read": False, "backward_calls": 0, "optimizer_steps": 0,
              "formal_checkpoints_written": 0}
    if output_path is not None:
        Path(output_path).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(HERE / "reports/preflight_results.json"))
    args = parser.parse_args()
    report = run(output_path=args.output)
    print(json.dumps({"status": report["status"], "models": len(report["models"]),
                      "devices": report["environment"]["cuda_available"],
                      "historical_equivalence": report["historical_order_equivalence"]}, ensure_ascii=False))
