"""Strict local determinism and weights-only-safe epoch RNG snapshots.

The parent launcher must set CUDA workspace and PYTHONHASHSEED in the child
environment before importing this module or initializing CUDA. Cross-platform
or cross-hardware bitwise equivalence is not promised.
"""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from typing import Any

import numpy as np
import torch
import torchvision


VALID_CUBLAS_WORKSPACES = (":4096:8", ":16:8")


def _seed_value(seed: int) -> int:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32)")
    return seed


def seed_strict(seed: int, generator: torch.Generator | None = None,
                *, device: str = "cpu") -> torch.Generator:
    """Seed one process; CUDA callers must arrive with the launcher env set."""
    seed = _seed_value(seed)
    device = str(device)
    if device != "cpu" and not device.startswith("cuda"):
        raise ValueError("Device must be cpu or cuda")
    if device.startswith("cuda"):
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in VALID_CUBLAS_WORKSPACES:
            raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG before the CUDA child starts")
        if os.environ.get("PYTHONHASHSEED") != str(seed):
            raise RuntimeError("Set PYTHONHASHSEED before the CUDA child starts")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; strict CUDA run cannot fall back to CPU")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    if generator is None:
        generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """Tie NumPy/Python worker streams to PyTorch DataLoader worker seed."""
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def capture_rng(generator: torch.Generator) -> dict[str, Any]:
    """Capture all process RNGs at a completed epoch boundary."""
    if not isinstance(generator, torch.Generator):
        raise TypeError("DataLoader generator is required")
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {"algorithm": numpy_state[0],
                  "keys": numpy_state[1].astype(np.uint32).tolist(),
                  "position": int(numpy_state[2]),
                  "has_gauss": int(numpy_state[3]),
                  "cached_gaussian": float(numpy_state[4])},
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [state.cpu().clone() for state in torch.cuda.get_rng_state_all()]
                      if torch.cuda.is_initialized() else [],
        "dataloader_generator": generator.get_state().clone(),
    }


def _tuples(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_tuples(child) for child in value)
    return value


def restore_rng(state: dict[str, Any], generator: torch.Generator) -> None:
    """Restore precisely the next random draws and DataLoader epoch order."""
    required = ("python", "numpy", "torch_cpu", "torch_cuda", "dataloader_generator")
    if not isinstance(state, dict) or any(key not in state for key in required):
        raise ValueError("Incomplete RNG state")
    if not isinstance(generator, torch.Generator):
        raise TypeError("DataLoader generator is required")
    np_state = state["numpy"]
    if not isinstance(np_state, dict) or any(key not in np_state for key in
                                             ("algorithm", "keys", "position", "has_gauss", "cached_gaussian")):
        raise ValueError("Incomplete NumPy RNG state")
    random.setstate(_tuples(state["python"]))
    np.random.set_state((np_state["algorithm"],
                         np.asarray(np_state["keys"], dtype=np.uint32),
                         int(np_state["position"]), int(np_state["has_gauss"]),
                         float(np_state["cached_gaussian"])))
    torch.set_rng_state(state["torch_cpu"])
    cuda_states = state["torch_cuda"]
    if not isinstance(cuda_states, list):
        raise ValueError("CUDA RNG states must be a list")
    if cuda_states:
        if not torch.cuda.is_available() or len(cuda_states) != torch.cuda.device_count():
            raise ValueError("CUDA RNG device count mismatch")
        torch.cuda.set_rng_state_all(cuda_states)
    generator.set_state(state["dataloader_generator"])


def _driver_version() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=3, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return result.stdout.splitlines()[0].strip() if result.returncode == 0 and result.stdout else None


def record_environment(seed: int, dataloader_config: dict[str, Any],
                       precision: str) -> dict[str, Any]:
    """Call only after seed_strict and any intended CUDA initialization."""
    _seed_value(seed)
    if not isinstance(dataloader_config, dict) or not isinstance(precision, str):
        raise ValueError("DataLoader config and precision are required")
    cuda_available = torch.cuda.is_available()
    properties = torch.cuda.get_device_properties(0) if cuda_available else None
    return {
        "python": sys.version.split()[0], "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "numpy": str(np.__version__),
        "cuda_runtime": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": cuda_available, "cuda_initialized": torch.cuda.is_initialized(),
        "gpu": properties.name if properties else None,
        "gpu_total_bytes": properties.total_memory if properties else None,
        "driver_version": _driver_version(), "os": platform.platform(),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "amp_enabled": precision.lower() not in ("fp32", "float32"),
        "precision": precision, "seed": seed,
        "dataloader_config": dict(dataloader_config),
    }
