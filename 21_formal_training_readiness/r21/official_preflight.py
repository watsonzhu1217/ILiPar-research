"""One bounded real Train backward and Val forward per official model; no optimizer."""
from __future__ import annotations
import sys
import time
from pathlib import Path
import torch
from .guards import ROOT

sys.path.insert(0, str(ROOT / "18_independent_training_pipeline"))
from pipeline.data_io import load_png  # noqa: E402
from pipeline.model_factory import build_model, registry  # noqa: E402
from pipeline.model_adapters import forward_logits  # noqa: E402

def fixed_batches(manifest):
    from .guards import sha
    import json
    if sha(manifest) != "e15ac922a91f267b49c377e85fddbd5b40c22b6c7dd08767d7d5656c36b128cb":
        raise ValueError("Fixed Round 19 sample manifest changed")
    record = json.loads(Path(manifest).read_text(encoding="utf-8"))
    result = {}
    for split in ("train", "val"):
        items = record["samples"][split]
        if len(items) != 5:
            raise ValueError("Expected fixed five samples")
        tensors = []
        for i, item in enumerate(items):
            path = ROOT / item["relative_path"]
            if (path.parent.parent.name != split or item["label"] != i
                    or sha(path) != item["file_sha256"]):
                raise ValueError("Fixed sample identity/SHA mismatch")
            tensors.append(load_png(path))
        result[split] = (torch.stack(tensors), torch.arange(5, dtype=torch.long))
    return result

def exact_state_equal(a, b):
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)

def probe_model(name, train_batch, val_batch, device="cuda:0"):
    spec = registry()[name]
    mode = "correct" if spec["temporal_modes"] else None
    model = build_model(name, temporal_order_mode=mode).to(device)
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    params = sum(p.numel() for p in model.parameters())
    if params != spec["parameters"]:
        raise ValueError("Parameter count mismatch")
    criterion = torch.nn.CrossEntropyLoss()
    train_x, train_y = (x.to(device) for x in train_batch)
    val_x, val_y = (x.to(device) for x in val_batch)
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        model.train()
        logits = forward_logits(model, train_x)
        if tuple(logits.shape) != (len(train_y), 5) or not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Nonfinite/wrong-shape Train logits")
        train_loss = criterion(logits, train_y)
        if not bool(torch.isfinite(train_loss)):
            raise FloatingPointError("Nonfinite Train loss")
        train_loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or any(not bool(torch.isfinite(g).all()) for g in gradients):
            raise FloatingPointError("Missing/nonfinite gradients")
        nonzero = sum(bool(torch.any(g != 0)) for g in gradients)
        if not nonzero:
            raise FloatingPointError("All gradients zero")
        model.eval()
        with torch.no_grad():
            val_logits = forward_logits(model, val_x)
            val_loss = criterion(val_logits, val_y)
        if tuple(val_logits.shape) != (len(val_y), 5) or not bool(torch.isfinite(val_logits).all()) or not bool(torch.isfinite(val_loss)):
            raise FloatingPointError("Invalid Val logits/loss")
        torch.cuda.synchronize()
        result = {"model": name, "source": spec["source"], "source_sha256": spec["source_sha256"],
                  "parameters": params, "temporal_order_mode": mode,
                  "train_input_shape": list(train_x.shape), "train_logits_shape": list(logits.shape),
                  "val_logits_shape": list(val_logits.shape), "train_loss": float(train_loss.detach()),
                  "val_loss": float(val_loss.detach()), "loss_role": "ENGINEERING_DIAGNOSTIC_ONLY",
                  "logits_finite": True, "gradient_finite": True,
                  "nonzero_gradient_tensors": nonzero, "elapsed_seconds": time.perf_counter() - start,
                  "official_optimizer_constructed": False, "official_optimizer_step_calls": 0,
                  "official_checkpoint_created": False, "test_pixels_read": False}
    finally:
        model.load_state_dict(before, strict=True)
    after = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    result["state_restored_exact"] = exact_state_equal(before, after)
    if not result["state_restored_exact"]:
        raise RuntimeError("Model parameter or buffer restoration failed")
    del model, train_x, train_y, val_x, val_y
    torch.cuda.empty_cache()
    return result
