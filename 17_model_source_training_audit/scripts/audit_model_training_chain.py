"""Read-only source inventory and bounded dataset loader audit for Round 17.

No historical file is written. Output is limited to the Round 17 directory.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUND = ROOT / "17_model_source_training_audit"
OUT = ROUND / "outputs"
CURRENT = ROOT / "LiPar-main"
SNAPSHOT = ROOT / "LiPar-main_new" / "LiPar-main"
SOURCE_AREAS = (
    "DWParNet", "STParNet", "new", "new/DW_new", "new/ST_new",
    "BaselineModels/CANet", "BaselineModels/EfficientNet",
    "BaselineModels/MobileNetV3", "DataProcessing", "MemoryTest",
    "ResouceAdaptationModel",
)
SNAPSHOT_AREAS = (
    "DWParNet", "STParNet", "BaselineModels/CANet",
    "BaselineModels/EfficientNet", "BaselineModels/MobileNetV3",
    "DataProcessing", "MemoryTest", "ResouceAdaptationModel",
)
PATTERNS = {
    "data_path": r"image_path\s*=|data_root\s*=|os\.getcwd\(",
    "dataset": r"ImageFolder|DataLoader|shuffle\s*=",
    "model": r"^\s*net\s*=|^\s*model\s*=|^from .* import ",
    "loss_optimizer": r"CrossEntropyLoss|optim\.|optimizer\.|lr\s*=|weight_decay",
    "training": r"epochs\s*=|batch_size\s*=|best_acc|val_accurate|scheduler|manual_seed",
    "checkpoint": r"torch\.save|torch\.load|save_path|model_weight_path",
    "device": r"\.to\(device\)|cuda\.Event|cuda\.synchronize|map_location",
    "tensor_order": r"\.reshape\(|\.permute\(",
    "metrics": r"torchmetrics\.|MulticlassConfusionMatrix|f1_score|precision_score|recall_score",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_files(base: Path, areas: tuple[str, ...]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for area in areas:
        folder = base / area
        # Only code directories are traversed. DataProcessing is deliberately shallow.
        files = folder.glob("*.py") if area in ("DataProcessing", "new") else folder.rglob("*.py")
        for path in files:
            found[path.relative_to(base).as_posix()] = path
    for path in base.glob("*.py"):
        found[path.relative_to(base).as_posix()] = path
    return found


def ast_facts(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(text, filename=str(path))
    classes = []
    functions = []
    returns = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            classes.append({"name": node.name, "line": node.lineno})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append({"name": node.name, "line": node.lineno})
            if node.name == "forward":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Return):
                        returns.append({"line": sub.lineno, "expression": ast.unparse(sub.value) if sub.value else None})
    matches = {}
    for label, pattern in PATTERNS.items():
        matches[label] = [{"line": number, "text": line.strip()[:240]}
                          for number, line in enumerate(text.splitlines(), 1)
                          if re.search(pattern, line) and not line.lstrip().startswith("#")]
    return {"classes": classes, "functions": functions, "forward_returns": returns,
            "patterns": matches}


def dataset_check() -> dict:
    # find_classes enumerates only the five class directories; ImageFolder(...)
    # would enumerate every PNG and is intentionally not constructed here.
    import torch
    from PIL import Image
    from torchvision import transforms
    from torchvision.datasets.folder import find_classes

    base = ROOT / "data/15_full_build_integrity_gate/outputs/ilipar-bc-v1-full-20261127-223453/images"
    transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize([0.5] * 3, [0.5] * 3)])
    result = {"method": "torchvision.datasets.folder.find_classes (same function used by ImageFolder); one PNG per class from train and val; test directories only",
              "splits": {}}
    for split in ("train", "val", "test"):
        folder = base / split
        classes, mapping = find_classes(folder)
        item = {"classes": classes, "class_to_idx": mapping, "samples": []}
        if split != "test":
            for label in classes:
                with os.scandir(folder / label) as entries:
                    sample = next((Path(entry.path) for entry in entries if entry.is_file() and entry.name.endswith(".png")), None)
                if sample is None:
                    raise RuntimeError(f"sample missing: {split}/{label}")
                with Image.open(sample) as im:
                    im.load()
                    rgb = im.convert("RGB")
                    tensor = transform(rgb)
                    item["samples"].append({"path": sample.relative_to(ROOT).as_posix(),
                                            "original_mode": im.mode, "size": list(im.size),
                                            "tensor_shape": list(tensor.shape),
                                            "dtype": str(tensor.dtype),
                                            "range": [float(tensor.min()), float(tensor.max())],
                                            "finite": bool(torch.isfinite(tensor).all())})
        result["splits"][split] = item
    result["mappings_identical"] = len({tuple(sorted(v["class_to_idx"].items()))
                                         for v in result["splits"].values()}) == 1
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    current = source_files(CURRENT, SOURCE_AREAS)
    old = source_files(SNAPSHOT, SNAPSHOT_AREAS)
    all_paths = {**{f"LiPar-main/{k}": v for k, v in current.items()},
                 **{f"LiPar-main_new/LiPar-main/{k}": v for k, v in old.items()}}
    audit = {"git_base": "be53856863ae0f0cdb66219dd069bcce8b0551dd",
             "files": {}, "snapshot_diff": {}}
    with (ROUND / "source_sha256_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "bytes", "sha256"])
        for rel, path in sorted(all_paths.items()):
            writer.writerow([rel, path.stat().st_size, digest(path)])
            audit["files"][rel] = ast_facts(path)
    same = []
    changed = []
    for rel in sorted(current.keys() & old.keys()):
        (same if digest(current[rel]) == digest(old[rel]) else changed).append(rel)
    audit["snapshot_diff"] = {"shared_identical": same, "shared_changed": changed,
                              "current_only": sorted(current.keys() - old.keys()),
                              "snapshot_only": sorted(old.keys() - current.keys())}
    training = []
    for rel, facts in audit["files"].items():
        if (not rel.startswith("LiPar-main/") or "/DataProcessing/" in rel
                or "train" not in Path(rel).stem.lower()):
            continue
        events = facts["patterns"]
        training.append({"path": rel, **{key: "; ".join(f"{x['line']}:{x['text']}" for x in values)
                                          for key, values in events.items()}})
    columns = ["path", *PATTERNS.keys()]
    with (ROUND / "training_pipeline_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(training)
    (OUT / "static_audit_results.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "dataset_loader_smoke_results.json").write_text(json.dumps(dataset_check(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"source_files": len(all_paths), "training_scripts": len(training),
                      "snapshot_counts": {k: len(v) for k, v in audit["snapshot_diff"].items()},
                      "dataset_mapping": json.loads((OUT / "dataset_loader_smoke_results.json").read_text(encoding="utf-8"))["splits"]["train"]["class_to_idx"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
