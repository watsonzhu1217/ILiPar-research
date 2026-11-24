"""Read only the frozen 500-image manifest and two historical checkpoints."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import subprocess

from PIL import Image
import torch
import torchvision
from torchvision import transforms


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("sample_manifest.json")
OUTPUT = Path(__file__).with_name("source_normal_results.json")
DEVICE = torch.device("cuda:0")
EXPECTED_WEIGHTS = (
    ("ParDW_100", "LiPar-main/new/DW_new/DWpar_new.py",
     "LiPar-main/new/DW_new/weight_res_seq/ParDWnew_100_epoch15_NS.pth",
     "8895eafa7cb916bf4ab59bcf6764892cba5a76cd8a12882483618ef520861b16"),
    ("ParST_100", "LiPar-main/new/ST_new/STpar_new.py",
     "LiPar-main/new/ST_new/weight_res_seq/ParSTnew_100_epoch15.pth",
     "d5be4d1f3802156dfee7de051b0363974230ff977d09f46d9f44c59475acd970"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson_95(success: int, total: int) -> list[float]:
    z = 1.959963984540054
    p = success / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [center - radius, center + radius]


def load_model(name: str, source: Path, weight: Path):
    spec = importlib.util.spec_from_file_location("audit06_" + name, source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, name)
    if name.startswith("ParDW"):
        model = cls(num_classes=5, init_weights=False)
    else:
        model = cls(input_size=9, hidden_size=32, num_layers=2,
                    num_classes=5, init_weights=False)
    state = torch.load(weight, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise AssertionError(incompatible)
    return model.to(DEVICE).eval()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("Original model forwards require CUDA events")
    manifest_bytes = MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    groups = manifest["groups"]
    if len(groups) != 5 or any(len(group["paths"]) != 100 for group in groups):
        raise ValueError("Manifest must contain exactly five groups of 100")
    paths = [path for group in groups for path in group["paths"]]
    if len(set(paths)) != 500:
        raise ValueError("Manifest contains duplicate paths")
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    if commit != manifest["git_head"]:
        raise RuntimeError("Commit changed after manifest was frozen")
    transform = transforms.Compose((transforms.ToTensor(),
                                    transforms.Normalize((0.5, 0.5, 0.5),
                                                         (0.5, 0.5, 0.5))))
    images = []
    for relative in paths:
        with Image.open(ROOT / relative) as image:
            if image.size != (9, 9):
                raise ValueError(f"Unexpected image size in {relative}: {image.size}")
            images.append(transform(image.convert("RGB")))
    batch = torch.stack(images)
    report = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\06_targeted_validation\source_normal_probe.py'",
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "gpu": torch.cuda.get_device_name(0),
        "device": str(DEVICE), "model_mode": "eval, unfused", "weights_only": True,
        "strict": True, "transform": "ToTensor; Normalize RGB (0.5,0.5,0.5)/(0.5,0.5,0.5)",
        "manifest": str(MANIFEST.relative_to(ROOT)).replace("\\", "/"),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "total_unique_images": len(paths), "confidence_interval": "Wilson score, 95%, binomial per source",
        "models": [],
    }
    with torch.no_grad():
        for name, source_relative, weight_relative, expected_hash in EXPECTED_WEIGHTS:
            weight = ROOT / weight_relative
            actual_hash = sha256(weight)
            if actual_hash != expected_hash:
                raise RuntimeError(f"Historical checkpoint hash changed: {weight}")
            model = load_model(name, ROOT / source_relative, weight)
            predictions = []
            for start in range(0, len(batch), 25):
                logits, _ = model(batch[start:start + 25].to(DEVICE))
                if logits.shape[1] != 5 or not torch.isfinite(logits).all():
                    raise ValueError(f"Invalid logits from {name}")
                predictions.extend(logits.argmax(1).cpu().tolist())
            rows = []
            for index, group in enumerate(groups):
                selected = predictions[index * 100:(index + 1) * 100]
                counts = [selected.count(label) for label in range(5)]
                rows.append({
                    "group": group["group"], "n": 100,
                    "true_class": 0, "predicted_class_counts_0_to_4": counts,
                    "normal_prediction_fraction": counts[0] / 100,
                    "normal_prediction_wilson_95": wilson_95(counts[0], 100),
                    "attack_false_positive_fraction": (100 - counts[0]) / 100,
                    "attack_false_positive_wilson_95": wilson_95(100 - counts[0], 100),
                    "attack_class_counts_1_to_4": counts[1:],
                })
            report["models"].append({
                "class": name, "source": source_relative, "weight": weight_relative,
                "weight_sha256": actual_hash, "strict_load": "passed",
                "groups": rows,
            })
            del model
            torch.cuda.empty_cache()
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"output": str(OUTPUT.relative_to(ROOT)),
                      "manifest_sha256": report["manifest_sha256"],
                      "models": [{"class": row["class"],
                                  "normal_counts_by_source": [g["predicted_class_counts_0_to_4"][0]
                                                              for g in row["groups"]]}
                                 for row in report["models"]]}, indent=2))


if __name__ == "__main__":
    main()
