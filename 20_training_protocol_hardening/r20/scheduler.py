"""Explicit epoch-level learning-rate scheduler contract for Round 20."""

from __future__ import annotations

import math
from typing import Any

import torch


def _number(value: Any, *, lower: float, upper: float | None = None,
            strict_lower: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Scheduler parameter must be finite numeric")
    if (value <= lower if strict_lower else value < lower) or (upper is not None and value >= upper):
        raise ValueError("Scheduler parameter out of range")
    return float(value)


def make_scheduler(optimizer: torch.optim.Optimizer,
                   config: dict[str, Any] | None):
    """Build only a declared scheduler; plateau always maximizes val macro-F1."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("PyTorch optimizer required")
    if config is None:
        return None
    if not isinstance(config, dict):
        raise ValueError("Scheduler config must be a dictionary")
    if "name" in config and "type" in config and config["name"] != config["type"]:
        raise ValueError("Conflicting scheduler names")
    name = config.get("name", config.get("type"))
    if name == "none":
        if set(config) - {"name", "type"}:
            raise ValueError("none scheduler cannot carry ignored options")
        return None
    if name != "ReduceLROnPlateau":
        raise ValueError(f"Unsupported scheduler: {name}")
    allowed = {"name", "type", "mode", "factor", "patience", "threshold", "min_lr", "eps"}
    if set(config) - allowed:
        raise ValueError("Unknown scheduler options")
    if config.get("mode", "max") != "max":
        raise ValueError("Validation macro-F1 scheduler must use mode=max")
    patience = config.get("patience", 2)
    if type(patience) is not int or patience < 0:
        raise ValueError("Scheduler patience must be a nonnegative integer")
    factor = _number(config.get("factor", 0.5), lower=0, upper=1, strict_lower=True)
    threshold = _number(config.get("threshold", 0.0), lower=0)
    min_lr = _number(config.get("min_lr", 0.0), lower=0)
    eps = _number(config.get("eps", 1e-8), lower=0)
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=factor, patience=patience,
        threshold=threshold, threshold_mode="abs", min_lr=min_lr, eps=eps)


def scheduler_step(scheduler, val_macro_f1: float) -> None:
    """Step once after validation; no scheduler is an explicit no-op."""
    score = _number(val_macro_f1, lower=0)
    if score > 1:
        raise ValueError("Validation macro-F1 must be at most one")
    if scheduler is None:
        return
    if not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        raise TypeError("Unrecognized scheduler instance")
    scheduler.step(score)
