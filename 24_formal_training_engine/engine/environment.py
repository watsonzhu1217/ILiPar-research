"""Strict resume and matrix environment identity, excluding legitimate seed differences."""
from __future__ import annotations

from pathlib import Path

from .common import digest, read_json, write_new_json

REQUIRED = ("python", "torch", "torchvision", "numpy", "cuda_runtime", "cudnn_version",
            "gpu", "driver_version", "os", "CUBLAS_WORKSPACE_CONFIG",
            "cudnn_benchmark", "cudnn_deterministic", "deterministic_algorithms",
            "deterministic_warn_only", "matmul_allow_tf32", "cudnn_allow_tf32",
            "precision", "dataloader_config", "cuda_available", "cuda_initialized",
            "gpu_total_bytes", "amp_enabled")


class EnvironmentDriftError(ValueError):
    """Refuse resume without changing the historical run state or checkpoint."""


def compare(saved, current):
    if not isinstance(saved, dict) or not isinstance(current, dict):
        raise ValueError("Environment metadata missing")
    missing = [name for name in REQUIRED if name not in saved or name not in current]
    unknown = [name for name in ("driver_version", "gpu", "cuda_runtime", "cudnn_version")
               if saved.get(name) in (None, "") or current.get(name) in (None, "")]
    changed = [name for name in REQUIRED if name in saved and name in current and saved[name] != current[name]]
    if missing or unknown or changed or saved.get("seed") != current.get("seed") or saved.get("PYTHONHASHSEED") != current.get("PYTHONHASHSEED"):
        raise EnvironmentDriftError(f"Resume environment mismatch: missing={missing}; unknown={unknown}; changed={changed}; seed/hashseed mismatch")


def matrix_fingerprint(environment):
    if any(name not in environment for name in REQUIRED):
        raise ValueError("Incomplete matrix environment")
    if any(environment.get(name) in (None, "") for name in ("driver_version", "gpu", "cuda_runtime", "cudnn_version")):
        raise EnvironmentDriftError("Matrix environment has unknown GPU/driver/runtime identity")
    return digest({name: environment[name] for name in REQUIRED})


def check_matrix(directory, environment):
    path = Path(directory) / "matrix_environment.json"
    expected = matrix_fingerprint(environment)
    if path.exists():
        saved = read_json(path)
        if saved.get("fingerprint") != expected:
            raise EnvironmentDriftError("Matrix software/hardware environment drift")
    else:
        write_new_json(path, {"fingerprint": expected, "seed_specific_fields_excluded": ["seed", "PYTHONHASHSEED"]})
    return expected
