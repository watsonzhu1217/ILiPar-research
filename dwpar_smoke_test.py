"""One batch of legacy ParDW inference. Run with Python -B; writes no files."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "LiPar-main" / "DWParNet"
MODEL_FILE = MODEL_DIR / "par_DWconv2.py"
WEIGHT_FILE = MODEL_DIR / "weight_res_seq" / "ParDWconv2.pth"
TEST_DIR = ROOT / "LiPar-main" / "DataProcessing" / "data_sequential_img" / "test"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("ParDW.forward unconditionally uses CUDA events; GPU is required")

    sys.path.insert(0, str(MODEL_DIR))
    from par_DWconv2 import ParDW

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
    )
    dataset = datasets.ImageFolder(root=str(TEST_DIR), transform=transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    model = ParDW(num_classes=5)
    state = torch.load(str(WEIGHT_FILE), map_location="cpu", weights_only=True)
    load_result = model.load_state_dict(state, strict=True)
    model = model.to("cuda:0").eval()
    inputs, targets = next(iter(loader))
    inputs = inputs.to("cuda:0")
    with torch.no_grad():
        logits, internal_time_ms = model(inputs)
    torch.cuda.synchronize()

    result = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "model_source": str(MODEL_FILE),
        "model_source_sha256": sha256(MODEL_FILE),
        "weight": str(WEIGHT_FILE),
        "weight_sha256": sha256(WEIGHT_FILE),
        "weight_load_missing_keys": list(load_result.missing_keys),
        "weight_load_unexpected_keys": list(load_result.unexpected_keys),
        "class_to_idx": dataset.class_to_idx,
        "selected_files": [path for path, _ in dataset.samples[: len(targets)]],
        "input_shape": list(inputs.shape),
        "input_device": str(inputs.device),
        "output_shape": list(logits.shape),
        "output_device": str(logits.device),
        "logits_all_finite": bool(torch.isfinite(logits).all().item()),
        "target_labels": targets.tolist(),
        "predicted_labels": logits.argmax(dim=1).cpu().tolist(),
        "internal_time_ms": internal_time_ms,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["output_shape"] != [len(targets), 5] or not result["logits_all_finite"]:
        raise RuntimeError("Invalid logits shape or non-finite values")


if __name__ == "__main__":
    main()
