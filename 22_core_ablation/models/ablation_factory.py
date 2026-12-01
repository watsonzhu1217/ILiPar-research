"""SHA-guarded paired C2/C4 constructors; no data or optimizer access."""

import copy
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn

from ablation_models import SingleBranchCBR


ROOT = Path(__file__).resolve().parents[2]
ROUND18 = ROOT / "18_independent_training_pipeline"
if str(ROUND18) not in sys.path:
    sys.path.insert(0, str(ROUND18))
from pipeline.model_factory import build_model  # noqa: E402


REGISTRY = Path(__file__).resolve().parents[1] / "configs/ablation_registry.json"
CBR_PATHS = ("branch1.conv2", "branch2.conv2", "branch2.conv4",
             "branch3.conv2", "branch3.conv4", "branch3.conv6")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_registry():
    cfg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for rel, expected in cfg["guarded_files"].items():
        actual = sha256(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Guarded file SHA drift: {rel}: {actual}")
    if cfg["status"] != "SYNTHETIC_PREFLIGHT_ONLY" or cfg["training_authorized"]:
        raise ValueError("Ablation registry must remain preflight-only")
    return cfg


def state_sha(state):
    """Deterministic SHA of names, dtype, shape and exact CPU tensor bytes."""
    h = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        metadata = json.dumps([key, str(tensor.dtype), list(tensor.shape)], separators=(",", ":"))
        h.update(metadata.encode("utf-8") + b"\0")
        h.update(tensor.numpy().tobytes() + b"\0")
    return h.hexdigest()


def shared_state(treatment, control, kind):
    a = treatment.state_dict()
    b = control.state_dict()
    if kind == "C2":
        keys_a = {k for k in a if ".rbr_1x1." not in k and ".rbr_identity." not in k}
        keys_b = set(b)
    elif kind == "C4":
        keys_a = {k for k in a if not k.startswith("gru.")}
        keys_b = {k for k in b if not k.startswith("lstm.")}
    else:
        raise ValueError(kind)
    if keys_a != keys_b:
        raise AssertionError(f"Shared key mismatch: treatment-only={sorted(keys_a-keys_b)}, control-only={sorted(keys_b-keys_a)}")
    unequal = [k for k in sorted(keys_a) if not torch.equal(a[k], b[k])]
    return {"exact": not unequal, "shared_tensor_count": len(keys_a),
            "unequal_keys": unequal, "shared_state_sha256": state_sha({k: a[k] for k in keys_a}),
            "control_shared_state_sha256": state_sha({k: b[k] for k in keys_b})}


def _get(model, path):
    module = model
    for part in path.split("."):
        module = getattr(module, part)
    return module


def _replace(model, path, module):
    parent, name = path.rsplit(".", 1)
    setattr(_get(model, parent), name, module)


def build_pair(kind, seed):
    """Build both arms from one treatment initialization under isolated RNG."""
    cfg = load_registry()
    if kind not in ("C2", "C4") or seed not in cfg["candidate_seed_set"]:
        raise ValueError("Unsupported ablation or seed")
    treatment_id = cfg["ablations"][kind]["treatment_model_id"]
    control_id = cfg["ablations"][kind]["control_model_id"]
    with torch.random.fork_rng(devices=[]):
        # Models are constructed on CPU. torch.manual_seed also seeds CUDA,
        # whereas fork_rng(devices=[]) restores only the CPU generator.
        torch.default_generator.manual_seed(seed)
        treatment = build_model(treatment_id, temporal_order_mode="correct" if kind == "C4" else None)
        control = copy.deepcopy(treatment)
        if kind == "C2":
            for path in CBR_PATHS:
                _replace(control, path, SingleBranchCBR(_get(control, path)))
        else:
            del control.gru
            # Nested RNG fork fixes LSTM default initialization to this seed
            # and restores the caller/DataLoader RNG after construction.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(seed)
                control.lstm = nn.LSTM(input_size=9, hidden_size=32,
                                       num_layers=2, batch_first=True)
    shared = shared_state(treatment, control, kind)
    if not shared["exact"] or shared["shared_state_sha256"] != shared["control_shared_state_sha256"]:
        raise AssertionError("Paired shared initialization is not exact")
    return {
        "kind": kind, "seed": seed, "data_order_seed": seed,
        "treatment_model_id": treatment_id, "control_model_id": control_id,
        "training_config_status": "PROPOSAL_ONLY",
        "training_config_sha256": cfg["guarded_files"]["20_training_protocol_hardening/configs/training_protocol_proposal.json"],
        "treatment": treatment, "control": control,
        "treatment_state_sha256": state_sha(treatment.state_dict()),
        "control_state_sha256": state_sha(control.state_dict()),
        "shared": shared,
    }
