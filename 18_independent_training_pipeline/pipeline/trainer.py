"""Guarded future training entry. Do not call run_training in Round18."""

import json
import re
import subprocess
from pathlib import Path

import torch

from .checkpoint import save_checkpoint
from .constants import CLASS_ORDER, DATASET_RUN_ID, MANIFEST_SHA256, PROTOCOL_SHA256, ROOT, ROUND
from .data_io import inspect_frozen_dataset, make_loader
from .evaluator import evaluate_batches
from .model_adapters import forward_logits
from .model_factory import build_model, registry
from .reproducibility import environment_record, seed_all, seed_worker


RESEARCH_FIELDS = ("model_name", "batch_size", "max_epochs", "optimizer",
                   "learning_rate", "weight_decay", "initialization_strategy", "seed",
                   "experiment_id", "git_commit", "checkpoint_dir", "log_dir")


def validate_training_authorization(config, *, execute_training=False):
    if not execute_training or config.get("training_authorized") is not True:
        raise PermissionError("Training requires CLI --execute-training and approved config flag")
    missing = [key for key in RESEARCH_FIELDS if config.get(key) is None]
    if missing:
        raise ValueError(f"Research parameters pending approval: {missing}")
    if config.get("dataset_run_id") != DATASET_RUN_ID or config.get("protocol_sha256") != PROTOCOL_SHA256:
        raise ValueError("Frozen dataset/protocol identity mismatch")
    if config.get("manifest_sha256") != MANIFEST_SHA256 or config.get("class_order") != list(CLASS_ORDER):
        raise ValueError("Manifest or class order mismatch")
    if config.get("selection_metric") != "val_macro_f1" or config.get("transform") != "ToTensor":
        raise ValueError("Selection/transform contract mismatch")
    if config.get("protocol_version") != "ILiPar-B-C-v1.0":
        raise ValueError("Protocol version mismatch")
    if config["model_name"] not in registry():
        raise KeyError("Unregistered model")
    if registry()[config["model_name"]]["temporal_modes"]:
        if config.get("temporal_order_mode") not in ("historical", "correct"):
            raise ValueError("Temporal mode must be explicit")
    if config["optimizer"] != "Adam" or config["batch_size"] <= 0 or config["max_epochs"] <= 0:
        raise ValueError("Unsupported or invalid research configuration")
    if config["initialization_strategy"] != "pytorch_default":
        raise ValueError("Unsupported initialization strategy")
    if config.get("scheduler") is not None:
        raise ValueError("Scheduler configuration is not implemented in this candidate")
    if config.get("resume_checkpoint") is not None:
        raise ValueError("Resume configuration is not implemented in this candidate")
    if len(config["git_commit"]) != 40 or any(c not in "0123456789abcdef" for c in config["git_commit"].lower()):
        raise ValueError("Full Git commit SHA required")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", config["experiment_id"]):
        raise ValueError("Unsafe experiment_id")
    if config["checkpoint_dir"] == config["log_dir"]:
        raise ValueError("Checkpoint and log directories must differ")
    resolved_paths = {}
    for field in ("checkpoint_dir", "log_dir"):
        path = (ROOT / config[field]).resolve()
        resolved_paths[field] = path
        if not path.is_relative_to((ROUND / "outputs").resolve()):
            raise ValueError(f"{field} must be inside Round18 ignored outputs")
        if path.exists():
            raise FileExistsError(f"Refusing to reuse existing {field}: {path}")
    if (resolved_paths["checkpoint_dir"] in resolved_paths["log_dir"].parents
            or resolved_paths["log_dir"] in resolved_paths["checkpoint_dir"].parents):
        raise ValueError("Checkpoint and log paths must not be nested")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                   text=True).strip()
    if config["git_commit"].lower() != head.lower():
        raise ValueError("Training config Git SHA differs from current HEAD")
    return True


def _train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total, samples = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = forward_logits(model, images)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * len(labels)
        samples += len(labels)
    return total / samples


def run_training(config_path, *, execute_training=False):
    """Future entry only. Guard is the first action; Round18 never invokes it."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate_training_authorization(config, execute_training=execute_training)
    inspect_frozen_dataset(hash_manifest=True)
    checkpoint_dir = (ROOT / config["checkpoint_dir"]).resolve()
    log_dir = (ROOT / config["log_dir"]).resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    log_dir.mkdir(parents=True, exist_ok=False)
    log_path = log_dir / "epochs.jsonl"
    generator = seed_all(config["seed"])
    device = torch.device("cuda" if config["device"] == "auto" and torch.cuda.is_available()
                          else ("cpu" if config["device"] == "auto" else config["device"]))
    model = build_model(config["model_name"], temporal_order_mode=config.get("temporal_order_mode")).to(device)
    train_loader = make_loader("train", batch_size=config["batch_size"], shuffle=True,
                               num_workers=config["num_workers"], pin_memory=config["pin_memory"],
                               generator=generator, worker_init_fn=seed_worker)
    val_loader = make_loader("val", batch_size=config["batch_size"], shuffle=False,
                             num_workers=config["num_workers"], pin_memory=config["pin_memory"])
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    best = -1.0
    records = []
    for epoch in range(config["max_epochs"]):
        train_loss = _train_one_epoch(model, train_loader, criterion, optimizer, device)
        metrics = evaluate_batches(model, val_loader, criterion, device)
        records.append({"epoch": epoch + 1, "train_loss": train_loss, "validation": metrics})
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(records[-1], ensure_ascii=False) + "\n")
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            name = config["model_name"]
            metadata = {"model_name": name, "class_to_index": dict(zip(CLASS_ORDER, range(5))),
                        "class_order": list(CLASS_ORDER), "dataset_run_id": DATASET_RUN_ID,
                        "protocol_version": config["protocol_version"],
                        "protocol_sha256": PROTOCOL_SHA256, "manifest_sha256": MANIFEST_SHA256,
                        "transform_config": "ToTensor", "temporal_order_mode": config.get("temporal_order_mode"),
                        "seed": config["seed"], "best_epoch": epoch + 1,
                        "best_val_macro_f1": best, "training_config": config,
                        "environment": environment_record(), "git_commit": config["git_commit"],
                        "model_source_sha256": registry()[name]["source_sha256"]}
            path = checkpoint_dir / f"{config['experiment_id']}-epoch-{epoch + 1}.pth"
            save_checkpoint(path, model, metadata)
        patience = config.get("early_stopping_patience")
        if patience is not None and len(records) - max(i + 1 for i, r in enumerate(records)
                                                      if r["validation"]["macro_f1"] == best) >= patience:
            break
    return records
