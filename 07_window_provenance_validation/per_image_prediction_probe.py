"""Repeat round-06 unfused eval inference on the exact frozen 500 PNGs.

Save logits/probabilities per image under ignored outputs/, and compare all
five-by-two class counts with round-06 before writing any result.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import subprocess

from PIL import Image
import torch
import torchvision
from torchvision import transforms


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
FROZEN = ROOT / "06_targeted_validation" / "sample_manifest.json"
ROUND06 = ROOT / "06_targeted_validation" / "source_normal_results.json"
CONTEXT = HERE / "outputs" / "sample_provenance_map.jsonl"
OUTPUT = HERE / "outputs" / "per_image_predictions.jsonl"
SUMMARY = HERE / "per_image_prediction_summary.json"
DEVICE = torch.device("cuda:0")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def load_round06_module():
    path = ROOT / "06_targeted_validation" / "source_normal_probe.py"
    spec = importlib.util.spec_from_file_location("audit06_source_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stats(values: list[float | int]) -> dict | None:
    if not values:
        return None
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def main() -> None:
    if OUTPUT.exists() or SUMMARY.exists():
        raise FileExistsError("Refusing to overwrite earlier per-image predictions")
    if not torch.cuda.is_available():
        raise RuntimeError("Original models require CUDA events")
    manifest_bytes = FROZEN.read_bytes()
    frozen = json.loads(manifest_bytes)
    round06 = json.loads(ROUND06.read_text(encoding="utf-8"))
    if hashlib.sha256(manifest_bytes).hexdigest() != round06["manifest_sha256"]:
        raise RuntimeError("Frozen manifest changed since round 06")
    groups = frozen["groups"]
    paths = [path for group in groups for path in group["paths"]]
    if len(paths) != 500 or len(set(paths)) != 500:
        raise ValueError("Expected 500 distinct frozen image paths")
    context_by_path = {}
    with CONTEXT.open("r", encoding="utf-8") as stream:
        for line in stream:
            context = json.loads(line)
            path = context["candidate_window"]["candidate_png"]
            if path in context_by_path:
                raise RuntimeError(f"Duplicate context path: {path}")
            context_by_path[path] = context
    if set(context_by_path) != set(paths):
        raise RuntimeError("Context map and frozen images differ")
    if any(int(context_by_path[p]["candidate_window"]["T_count"]) != 0 or
           int(context_by_path[p]["candidate_window"]["R_count"]) != 27 for p in paths):
        raise RuntimeError("Frozen image candidate is not all R")
    transform = transforms.Compose((transforms.ToTensor(),
                                    transforms.Normalize((0.5, 0.5, 0.5),
                                                         (0.5, 0.5, 0.5))))
    images = []
    for relative in paths:
        with Image.open(ROOT / relative) as image:
            if image.size != (9, 9):
                raise ValueError(f"Unexpected image size: {relative}")
            images.append(transform(image.convert("RGB")))
    batch = torch.stack(images)
    legacy = load_round06_module()
    observations = []
    summaries = []
    with torch.no_grad():
        for name, source_relative, weight_relative, expected_hash in legacy.EXPECTED_WEIGHTS:
            weight = ROOT / weight_relative
            actual_hash = sha256(weight)
            if actual_hash != expected_hash:
                raise RuntimeError(f"Historical checkpoint changed: {weight_relative}")
            model = legacy.load_model(name, ROOT / source_relative, weight)
            logits_rows = []
            probability_rows = []
            predictions = []
            for start in range(0, 500, 25):
                logits, _ = model(batch[start:start + 25].to(DEVICE))
                if logits.shape[1] != 5 or not torch.isfinite(logits).all():
                    raise RuntimeError(f"Invalid logits from {name}")
                probabilities = torch.softmax(logits, dim=1)
                logits_rows.extend(logits.cpu().tolist())
                probability_rows.extend(probabilities.cpu().tolist())
                predictions.extend(logits.argmax(1).cpu().tolist())
            old = next(row for row in round06["models"] if row["class"] == name)
            group_summaries = []
            for group_index, group in enumerate(groups):
                chosen = predictions[group_index * 100:(group_index + 1) * 100]
                counts = [chosen.count(label) for label in range(5)]
                old_group = next(row for row in old["groups"] if row["group"] == group["group"])
                if counts != old_group["predicted_class_counts_0_to_4"]:
                    raise RuntimeError(f"Round-06 classification counts mismatch: {name}, {group['group']}, {counts}")
                by_distance = {key: {"n": 0, "predicted_0_to_4": [0] * 5} for key in
                               ("1", "2-5", "6-20", ">20", "no_attack_in_source")}
                gaps = []
                window_distances = []
                for local_index, relative in enumerate(group["paths"]):
                    absolute_index = group_index * 100 + local_index
                    context = context_by_path[relative]
                    predicted = predictions[absolute_index]
                    bucket = by_distance[context["distance_bin"]]
                    bucket["n"] += 1
                    bucket["predicted_0_to_4"][predicted] += 1
                    if context["window_distance"] is not None:
                        window_distances.append(context["window_distance"])
                    if context["time_gap_seconds_to_nearest_index_attack"] is not None:
                        gaps.append(context["time_gap_seconds_to_nearest_index_attack"])
                    observations.append({
                        "model": name, "relative_png": relative,
                        "source_group": group["group"], "true_window_label": 0,
                        "candidate_source": context["candidate_window"]["source_id"],
                        "candidate_global_window": int(context["candidate_window"]["global_window"]),
                        "candidate_raw_start_line": int(context["candidate_window"]["raw_start_line"]),
                        "candidate_raw_end_line": int(context["candidate_window"]["raw_end_line"]),
                        "candidate_processed_start_line": int(context["candidate_window"]["processed_start_line"]),
                        "candidate_processed_end_line": int(context["candidate_window"]["processed_end_line"]),
                        "candidate_valid_first_timestamp": context["candidate_window"]["valid_first_timestamp"],
                        "candidate_valid_last_timestamp": context["candidate_window"]["valid_last_timestamp"],
                        "nearest_attack_global_window": context["nearest_attack_global_window"],
                        "window_distance_to_T": context["window_distance"],
                        "distance_bin": context["distance_bin"],
                        "time_gap_s_to_nearest_index_T": context["time_gap_seconds_to_nearest_index_attack"],
                        "predicted_class": predicted,
                        "logits_0_to_4": logits_rows[absolute_index],
                        "probabilities_0_to_4": probability_rows[absolute_index],
                    })
                group_summaries.append({
                    "group": group["group"], "predicted_class_counts_0_to_4": counts,
                    "false_positive_count": 100 - counts[0],
                    "by_distance_bin": by_distance,
                    "distance_in_windows": stats(window_distances),
                    "time_gap_seconds_to_nearest_index_attack": stats(gaps),
                    "matches_round06_counts": True,
                })
            summaries.append({"model": name, "weight": weight_relative,
                              "weight_sha256": actual_hash, "groups": group_summaries})
            del model
            torch.cuda.empty_cache()
    if len(observations) != 1000:
        raise RuntimeError("Expected one prediction per model and frozen image")
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        for item in observations:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    git = r"C:\Program Files\Git\cmd\git.exe"
    commit = subprocess.check_output((git, "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    summary = {
        "git_head": commit,
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\07_window_provenance_validation\per_image_prediction_probe.py'",
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "gpu": torch.cuda.get_device_name(0),
        "device": str(DEVICE), "model_mode": "eval, unfused", "strict": True,
        "weights_only": True, "transform": "ToTensor; Normalize RGB (0.5,0.5,0.5)/(0.5,0.5,0.5)",
        "sample_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "context_map_sha256": sha256(CONTEXT),
        "per_image_output": str(OUTPUT.relative_to(ROOT)).replace("\\", "/"),
        "per_image_output_bytes": OUTPUT.stat().st_size,
        "per_image_output_sha256": sha256(OUTPUT),
        "predictions": len(observations), "all_group_counts_match_round06": True,
        "models": summaries,
    }
    with SUMMARY.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"predictions": len(observations),
                      "all_group_counts_match_round06": True,
                      "per_image_output_sha256": summary["per_image_output_sha256"],
                      "models": [{"model": item["model"],
                                  "normal_counts": [group["predicted_class_counts_0_to_4"][0]
                                                    for group in item["groups"]]}
                                 for item in summaries]}, indent=2))


if __name__ == "__main__":
    main()
