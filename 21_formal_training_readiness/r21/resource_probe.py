"""Bounded real-batch forward/backward resource measurements, no optimizer."""
from __future__ import annotations
import time
import torch
from .official_preflight import build_model, forward_logits, registry, exact_state_equal

def measure_one(name, batch, size, device="cuda:0"):
    spec = registry()[name]
    mode = "correct" if spec["temporal_modes"] else None
    model = build_model(name, temporal_order_mode=mode).to(device)
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    images, labels = (x[:size].to(device) for x in batch)
    if len(labels) != size:
        raise ValueError("Insufficient bounded Train batch")
    loss_fn = torch.nn.CrossEntropyLoss()
    timings = []
    free_before, total = torch.cuda.mem_get_info(0)
    torch.cuda.reset_peak_memory_stats(0)
    try:
        for repeat in range(3):  # one warm-up, two timed passes
            model.load_state_dict(before, strict=True)
            model.zero_grad(set_to_none=True)
            model.train()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = forward_logits(model, images)
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("Nonfinite resource logits")
            loss = loss_fn(logits, labels)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite resource loss")
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if not grads or any(not bool(torch.isfinite(g).all()) for g in grads) or not any(bool(torch.any(g != 0)) for g in grads):
                raise FloatingPointError("Invalid resource gradients")
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            if repeat:
                timings.append({"forward_seconds": t1-t0, "backward_seconds": t2-t1, "total_seconds": t2-t0})
    finally:
        model.load_state_dict(before, strict=True)
    restored = exact_state_equal(before, {k:v.detach().cpu() for k,v in model.state_dict().items()})
    free_after, _ = torch.cuda.mem_get_info(0)
    result = {"model":name,"batch_size":size,"status":"PASS" if restored else "FAIL",
              "warmup_passes":1,"timed_passes":2,"timings":timings,
              "gpu_total_bytes":total,"gpu_free_before_bytes":free_before,"gpu_free_after_bytes":free_after,
              "peak_allocated_bytes":torch.cuda.max_memory_allocated(0),
              "peak_reserved_bytes":torch.cuda.max_memory_reserved(0),
              "state_restored_exact":restored,"optimizer_steps":0}
    del model, images, labels
    torch.cuda.empty_cache()
    return result
