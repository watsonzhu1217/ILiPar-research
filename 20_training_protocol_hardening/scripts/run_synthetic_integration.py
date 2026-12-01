"""Post-source-commit synthetic-only epoch/resume/failure integration evidence."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from r20.checkpoint import load_checkpoint  # noqa: E402
from r20.experiment_config import CLASS_TO_INDEX, git_guard  # noqa: E402
from r20.trainer import run_synthetic_training  # noqa: E402


def _equal(left, right):
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and left.dtype == right.dtype and left.shape == right.shape
                and bool(torch.equal(left, right)))
    if isinstance(left, dict) or isinstance(right, dict):
        return (isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys()
                and all(_equal(left[key], right[key]) for key in left))
    if isinstance(left, (tuple, list)) or isinstance(right, (tuple, list)):
        return (type(left) is type(right) and len(left) == len(right)
                and all(_equal(a, b) for a, b in zip(left, right)))
    return left == right


def synthetic_config(source_sha):
    return {"status": "PROPOSAL_ONLY", "training_authorized": False,
            "synthetic_only": True, "model_name": "SyntheticTinyNet",
            "dataset_run_id": "SYNTHETIC", "class_order": list(CLASS_TO_INDEX),
            "class_to_index": CLASS_TO_INDEX, "selection_metric": "val_macro_f1",
            "device": "cpu", "precision": "fp32", "batch_size": 5, "max_epochs": 2,
            "seed": 20261128, "num_workers": 0, "pin_memory": False,
            "optimizer": {"name": "Adam", "learning_rate": 1e-3, "weight_decay": 0.0},
            "scheduler": {"name": "ReduceLROnPlateau", "mode": "max", "factor": 0.5,
                          "patience": 0, "threshold": 0.0, "min_lr": 1e-6},
            "early_stopping": {"patience": 3, "min_delta": 0.0},
            "experiment_id": "r20-synthetic-resume", "git_commit": source_sha,
            "test_loader": None, "gradient_clip_norm": None}


def _load_last(result):
    record = result["records"][-1]
    checkpoint = record["last_checkpoint"]
    path = Path(result["output_dir"]) / checkpoint["relative_path"]
    return load_checkpoint(path, result["identity"], checkpoint["sha256"])


def run_equivalence(source_sha):
    config = synthetic_config(source_sha)
    with tempfile.TemporaryDirectory(prefix="r20-synthetic-integration-") as directory:
        parent = Path(directory)
        continuous = run_synthetic_training(config, parent / "continuous")
        interrupted = run_synthetic_training(config, parent / "interrupted",
                                             stop_after_epoch=1)
        interrupted_dir = Path(interrupted["output_dir"])
        assert interrupted["status"] == "CONTROLLED_INTERRUPTION"
        assert (interrupted_dir / "INCOMPLETE").is_file()
        assert not (interrupted_dir / "COMPLETE.json").exists()
        first_last = interrupted["records"][-1]["last_checkpoint"]
        resumed = run_synthetic_training(
            config, interrupted_dir,
            resume_checkpoint=interrupted_dir / first_last["relative_path"],
            resume_sha256=first_last["sha256"])
        a, c = _load_last(continuous), _load_last(resumed)
        compared = {
            "model_state_exact": _equal(a["model_state_dict"], c["model_state_dict"]),
            "optimizer_state_exact": _equal(a["optimizer_state_dict"], c["optimizer_state_dict"]),
            "scheduler_state_exact": _equal(a["scheduler_state_dict"], c["scheduler_state_dict"]),
            "rng_state_exact": _equal(a["rng_state"], c["rng_state"]),
            "second_epoch_order_exact": (continuous["records"][1]["synthetic_order_trace"] ==
                                         resumed["records"][1]["synthetic_order_trace"]),
            "second_epoch_loss_exact": (continuous["records"][1]["train_loss"] ==
                                        resumed["records"][1]["train_loss"] and
                                        continuous["records"][1]["val_loss"] ==
                                        resumed["records"][1]["val_loss"]),
            "second_epoch_lr_exact": (continuous["records"][1]["learning_rate"] ==
                                      resumed["records"][1]["learning_rate"] and
                                      continuous["records"][1]["next_learning_rate"] ==
                                      resumed["records"][1]["next_learning_rate"]),
            "continuous_complete": (continuous["status"] == "COMPLETE" and
                                    (parent / "continuous/COMPLETE.json").is_file() and
                                    not (parent / "continuous/INCOMPLETE").exists()),
            "resumed_complete": (resumed["status"] == "COMPLETE" and
                                 (interrupted_dir / "COMPLETE.json").is_file() and
                                 not (interrupted_dir / "INCOMPLETE").exists()),
        }
        failure_dir = parent / "failure"
        failure_seen = False
        try:
            run_synthetic_training(config, failure_dir, inject_failure_after_epoch=1)
        except RuntimeError as exc:
            failure_seen = "Controlled synthetic failure" in str(exc)
        compared["failure_marker_correct"] = (
            failure_seen and (failure_dir / "INCOMPLETE").is_file()
            and (failure_dir / "failure.json").is_file()
            and not (failure_dir / "COMPLETE.json").exists())
        compared["best_and_last_separate"] = (
            any((parent / "continuous/checkpoints").glob("best-*.pth"))
            and len(list((parent / "continuous/checkpoints").glob("last-*.pth"))) == 2)
        result = {"status": "PASS" if all(compared.values()) else "FAIL",
                  "source_commit": source_sha, "scope": "in-memory synthetic tiny model only",
                  "config": config, "checks": compared,
                  "continuous_epochs": len(continuous["records"]),
                  "resumed_epochs": len(resumed["records"]),
                  "continuous_second_epoch": continuous["records"][1],
                  "resumed_second_epoch": resumed["records"][1],
                  "test_pixels_read": False, "official_model_optimizer_steps": 0}
    result["temporary_directory_cleaned_after_context"] = not Path(directory).exists()
    if not result["temporary_directory_cleaned_after_context"]:
        result["status"] = "FAIL"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-sha", required=True)
    args = parser.parse_args()
    git_guard(args.source_sha)
    result = run_equivalence(args.source_sha)
    output = HERE / "outputs/synthetic_resume_equivalence.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                 allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "checks": result["checks"]}))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
