"""Schema-valid synthetic Last/Best checkpoint cost; never use formal run storage."""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("24_formal_training_engine", "18_independent_training_pipeline", "22_core_ablation/models", "20_training_protocol_hardening")]

import torch
from engine import checkpoints as tx
from engine.common import MODELS, digest, matrix, sha
from engine.worker import _make_model
from r20.reproducibility import capture_rng


def main():
    result_path = ROOT / "26_formal_training_readiness/reports/round26b_checkpoint_valid.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    temp = ROOT / "24_formal_training_engine/outputs" / f"round26b-valid-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    if temp.exists():
        raise FileExistsError(temp)
    temp.mkdir(parents=True)
    tasks = {t["model"]: t for t in matrix() if t["seed"] == 20261128}
    results = {}
    for name in MODELS:
        model, initial, _ = _make_model(tasks[name])
        model.to("cuda:0")
        params = [torch.nn.Parameter(torch.zeros_like(p, device="cuda:0")) for p in model.parameters()]
        if any(a.data_ptr() == b.data_ptr() for a, b in zip(params, model.parameters())):
            raise AssertionError("Synthetic Adam shares model storage")
        opt = torch.optim.Adam(params, lr=1e-4, weight_decay=0)
        for p in params:
            p.grad = torch.ones_like(p)
        opt.step()  # synthetic tensors only
        opt.zero_grad(set_to_none=True)
        identity = {"synthetic_only": True, "model": name, "initial_state_sha256": initial}
        config = {"synthetic_only": True, "benchmark": "round26b"}
        base = {"format": tx.FORMAT, "identity": identity, "training_config": config,
                "training_config_sha256": digest(config), "environment": {"device": "cuda:0", "synthetic_only": True},
                "model_state_dict": {k: torch.zeros_like(v, device="cpu") for k, v in model.state_dict().items()},
                "completed_epoch": 1, "best_epoch": 1, "best_metric": 0.0}
        last = base | {"kind": "last", "optimizer_state_dict": opt.state_dict(),
                       "scheduler_state_dict": None, "early_stopping": {"patience": 8, "bad_epochs": 0},
                       "rng_state": capture_rng(torch.Generator().manual_seed(20261128))}
        best = base | {"kind": "best"}
        rows = {}
        for kind, payload in (("last", last), ("best", best)):
            path = temp / f"{name}-{kind}.pt"
            start = time.perf_counter()
            saved = tx.save_checkpoint(path, payload, identity, kind)
            elapsed = time.perf_counter()-start
            start = time.perf_counter()
            read = tx.load_checkpoint(path, saved["sha256"], identity, kind)
            load_seconds = time.perf_counter()-start
            if read["identity"] != identity:
                raise AssertionError("Synthetic checkpoint identity drift")
            rows[kind] = {"bytes": saved["bytes"], "sha256": saved["sha256"],
                          "save_with_fsync_and_sha_seconds": elapsed, "load_validate_seconds": load_seconds}
            path.unlink()  # newly created synthetic file only
        results[name] = rows
        del model, params, opt, last, best, base
        torch.cuda.empty_cache()
        result_path.write_text(json.dumps({"synthetic_only": True, "models": results, "temporary_path": str(temp.relative_to(ROOT))}, indent=2), encoding="utf-8")
    print(json.dumps({"models": len(results), "output": str(result_path)}))


if __name__ == "__main__":
    main()
