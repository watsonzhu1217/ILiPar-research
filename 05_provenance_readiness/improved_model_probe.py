"""Bounded, read-only six-model smoke and deploy-equivalence probe.

Run from the workspace root with:
  .\.venv-ilipar-dw\Scripts\python.exe -B .\05_provenance_readiness\improved_model_probe.py

Reads exactly six checkpoints and five existing PNGs. Never trains or writes
to historical source, weights, images, or dataset directories.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
import traceback

from PIL import Image
import torch
import torchvision
from torchvision import transforms


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).with_name("smoke_results.json")
DATA = ROOT / "LiPar-main" / "DataProcessing" / "data_sequential_img" / "test"
DEVICE = torch.device("cuda:0")
RTOL = 1e-4
ATOL = 1e-5
SEED = 20261125
SPECS = (
    ("DW", "ParDW_100", "ParDWnew_100_epoch15_NS.pth"),
    ("DW", "ParDW_075", "ParDWnew_075_epoch15_NS.pth"),
    ("DW", "ParDW_050", "ParDWnew_050_epoch15_NS.pth"),
    ("ST", "ParST_100", "ParSTnew_100_epoch15.pth"),
    ("ST", "ParST_075", "ParSTnew_075_epoch15.pth"),
    ("ST", "ParST_050", "ParSTnew_050_epoch15.pth"),
)
IMAGES = (
    "0/32963.png",
    "1/36188.png",
    "2/42994.png",
    "3/63082.png",
    "4/68975.png",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def module_from_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def unpack(result):
    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError(f"Expected (logits, timetime), got {type(result).__name__}")
    logits, internal_time = result
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"First return item is {type(logits).__name__}, not Tensor")
    return logits, internal_time


def comparison(before: torch.Tensor, after: torch.Tensor) -> dict:
    absolute = (before - after).abs()
    relative = absolute / before.abs().clamp_min(1e-8)
    normalized = absolute / (ATOL + RTOL * before.abs())
    return {
        "max_abs": float(absolute.max().item()),
        "max_rel_floor_1e-8": float(relative.max().item()),
        "max_error_over_tolerance": float(normalized.max().item()),
        "allclose_rtol_1e-4_atol_1e-5": bool(torch.allclose(before, after, rtol=RTOL, atol=ATOL)),
    }


def model_path(family: str) -> Path:
    stem = "DW_new/DWpar_new.py" if family == "DW" else "ST_new/STpar_new.py"
    return ROOT / "LiPar-main" / "new" / stem


def weight_path(family: str, name: str) -> Path:
    subdir = "DW_new" if family == "DW" else "ST_new"
    return ROOT / "LiPar-main" / "new" / subdir / "weight_res_seq" / name


def build_model(module, family: str, class_name: str):
    cls = getattr(module, class_name)
    if family == "DW":
        return cls(num_classes=5, init_weights=False)
    return cls(input_size=9, hidden_size=32, num_layers=2,
               num_classes=5, init_weights=False)


def load_real_batch() -> torch.Tensor:
    transform = transforms.Compose((
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ))
    tensors = []
    for relative in IMAGES:
        with Image.open(DATA / relative) as image:
            tensors.append(transform(image.convert("RGB")))
    return torch.stack(tensors).to(DEVICE)


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite prior audit result: {OUTPUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; original forward methods require CUDA events")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random_batch = torch.randn(2, 3, 9, 9, device=DEVICE)
    real_batch = load_real_batch()
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT,
                                     text=True).strip()
    results = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\05_provenance_readiness\improved_model_probe.py'",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "device": str(DEVICE),
        "seed": SEED,
        "tolerance": {"rtol": RTOL, "atol": ATOL},
        "random_shape": list(random_batch.shape),
        "real_shape": list(real_batch.shape),
        "real_image_paths": [str((DATA / x).relative_to(ROOT)).replace("\\", "/") for x in IMAGES],
        "models": [],
    }
    modules = {
        family: module_from_file(f"legacy_{family}", model_path(family))
        for family in ("DW", "ST")
    }
    with torch.no_grad():
        for family, class_name, checkpoint in SPECS:
            path = weight_path(family, checkpoint)
            row = {
                "class": class_name,
                "source": str(model_path(family).relative_to(ROOT)).replace("\\", "/"),
                "weight": str(path.relative_to(ROOT)).replace("\\", "/"),
                "weight_exists": path.is_file(),
                "weight_bytes": path.stat().st_size if path.is_file() else None,
                "weight_sha256": digest(path) if path.is_file() else None,
            }
            results["models"].append(row)
            if not path.is_file():
                row["status"] = "missing_weight"
                continue
            try:
                module = modules[family]
                model = build_model(module, family, class_name)
                state = torch.load(path, map_location="cpu", weights_only=True)
                row["checkpoint_type"] = type(state).__name__
                row["state_keys"] = len(state) if isinstance(state, dict) else None
                if not isinstance(state, dict):
                    raise TypeError("Checkpoint is not a state_dict mapping")
                incompat = model.load_state_dict(state, strict=True)
                row["strict_load"] = {
                    "missing_keys": list(incompat.missing_keys),
                    "unexpected_keys": list(incompat.unexpected_keys),
                }
                row["params_before"] = count_params(model)
                row["cbr_before"] = sum(isinstance(m, module.CBRblock)
                                        for m in model.modules())
                model = model.to(DEVICE).eval()
                random_before, _ = unpack(model(random_batch))
                real_before, _ = unpack(model(real_batch))
                row["random_output_shape"] = list(random_before.shape)
                row["real_output_shape"] = list(real_before.shape)
                row["random_finite"] = bool(torch.isfinite(random_before).all().item())
                row["real_finite"] = bool(torch.isfinite(real_before).all().item())
                row["logit_device"] = str(real_before.device)
                model.switch_to_deploy()
                row["params_after"] = count_params(model)
                row["cbr_deploy_after"] = sum(
                    isinstance(m, module.CBRblock) and m.deploy
                    for m in model.modules()
                )
                random_after, _ = unpack(model(random_batch))
                real_after, _ = unpack(model(real_batch))
                row["random_comparison"] = comparison(random_before, random_after)
                row["real_comparison"] = comparison(real_before, real_after)
                row["status"] = "passed" if all((
                    row["random_finite"], row["real_finite"],
                    row["random_comparison"]["allclose_rtol_1e-4_atol_1e-5"],
                    row["real_comparison"]["allclose_rtol_1e-4_atol_1e-5"],
                )) else "equivalence_failed"
            except Exception as exc:
                row["status"] = "failed"
                row["error_type"] = type(exc).__name__
                row["error"] = str(exc)
                row["traceback"] = traceback.format_exc()
                if "state" in locals() and isinstance(state, dict):
                    row["state_preview"] = [
                        [key, list(value.shape) if hasattr(value, "shape") else type(value).__name__]
                        for key, value in list(state.items())[:8]
                    ]
            finally:
                if "model" in locals():
                    del model
                if "state" in locals():
                    del state
                torch.cuda.empty_cache()
    OUTPUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT.relative_to(ROOT)).replace("\\", "/"),
        "git_head": commit,
        "device": str(DEVICE),
        "models": [{k: row.get(k) for k in ("class", "status", "params_before", "params_after")}
                   for row in results["models"]],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
