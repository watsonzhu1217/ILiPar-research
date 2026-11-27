"""Allow-listed, SHA-guarded construction of all 11 reviewed models."""

import hashlib
import importlib.util
import json
from pathlib import Path

from .constants import ROOT, ROUND
from .model_adapters import adapt_class

_MODULES = {}


def registry():
    return json.loads((ROUND / "configs/model_registry.json").read_text(encoding="utf-8"))["models"]


def _source_class(spec):
    source = ROOT / spec["source"]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != spec["source_sha256"]:
        raise ValueError(f"Historical source SHA mismatch: {spec['source']}")
    key = (str(source), digest)
    if key not in _MODULES:
        module_spec = importlib.util.spec_from_file_location(f"round18_source_{digest[:16]}", source)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        _MODULES[key] = module
    return getattr(_MODULES[key], spec["class_or_factory"])


def build_original(name):
    specs = registry()
    if name not in specs:
        raise KeyError(f"Unregistered model: {name}")
    spec = specs[name]
    return _source_class(spec)(*spec["constructor_positional_args"])


def build_model(name, *, temporal_order_mode=None):
    specs = registry()
    if name not in specs:
        raise KeyError(f"Unregistered model: {name}")
    spec = specs[name]
    if spec["temporal_modes"] and temporal_order_mode is None:
        raise ValueError("Temporal order must be explicitly selected")
    if temporal_order_mode is not None and temporal_order_mode not in spec["temporal_modes"]:
        raise ValueError("Unsupported temporal mode for model")
    base = _source_class(spec)
    if spec["adapter"] == "none":
        # EfficientNetB0 and MobileNetV3Small are reviewed factory functions,
        # not classes. Their forward already returns a five-class Tensor.
        model = base(*spec["constructor_positional_args"])
    else:
        cls = adapt_class(base, spec["adapter"], temporal_order_mode)
        model = cls(*spec["constructor_positional_args"])
    count = sum(p.numel() for p in model.parameters())
    if count != spec["parameters"] or (spec["adapter"] != "none" and model.__class__.__mro__[1] is not base):
        raise ValueError("Model parameter identity mismatch")
    return model


def compare_structure(name, mode=None):
    original = build_original(name)
    adapted = build_model(name, temporal_order_mode=mode)
    before, after = original.state_dict(), adapted.state_dict()
    return {"model": name, "mode": mode,
            "parameters_original": sum(p.numel() for p in original.parameters()),
            "parameters_adapted": sum(p.numel() for p in adapted.parameters()),
            "keys_equal": list(before) == list(after),
            "shapes_equal": all(before[k].shape == after[k].shape for k in before) if list(before) == list(after) else False}
