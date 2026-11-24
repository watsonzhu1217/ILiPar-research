"""Small follow-up probe for the observed ST100 fusion discrepancy and tuple API."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "LiPar-main" / "new" / "ST_new" / "STpar_new.py"
WEIGHT = ROOT / "LiPar-main" / "new" / "ST_new" / "weight_res_seq" / "ParSTnew_100_epoch15.pth"
OUTPUT = Path(__file__).with_name("runtime_diagnostics.json")
RTOL = 1e-4
ATOL = 1e-5


def compare(a: torch.Tensor, b: torch.Tensor) -> dict:
    delta = (a - b).abs()
    return {"max_abs": float(delta.max().item()),
            "allclose": bool(torch.allclose(a, b, rtol=RTOL, atol=ATOL))}


def spatial_stages(model, x):
    b1 = model.branch1(x)
    b2 = model.branch2(x)
    b3 = model.branch3(x)
    merged = torch.cat((b1, b2, b3), dim=1)
    projected = model.conv(merged)
    pooled = torch.flatten(model.avgpool(projected), 1)
    head = model.fc2(model.dropout(pooled))
    return {name: tensor.detach().clone() for name, tensor in (
        ("branch1", b1), ("branch2", b2), ("branch3", b3),
        ("concat", merged), ("conv", projected), ("pooled", pooled),
        ("spatial_head", head),
    )}


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    torch.manual_seed(20261125)
    x = torch.randn(2, 3, 9, 9, device="cuda:0")
    spec = importlib.util.spec_from_file_location("st100_diagnostic", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.ParST_100(input_size=9, hidden_size=32, num_layers=2,
                             num_classes=5, init_weights=False)
    model.load_state_dict(torch.load(WEIGHT, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    findings = {
        "git_head": subprocess.check_output((r"C:\Program Files\Git\cmd\git.exe", "rev-parse", "HEAD"),
                                             cwd=ROOT, text=True).strip(),
        "command": r"& '.\.venv-ilipar-dw\Scripts\python.exe' -B '.\05_provenance_readiness\runtime_diagnostics.py'",
        "source": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "weight": str(WEIGHT.relative_to(ROOT)).replace("\\", "/"),
        "input_shape": list(x.shape),
        "tolerance": {"rtol": RTOL, "atol": ATOL},
    }
    with torch.no_grad():
        try:
            model(torch.randn(1, 3, 9, 9))
            findings["st100_cpu_probe"] = "unexpected_success"
        except Exception as exc:
            findings["st100_cpu_probe"] = {
                "error_type": type(exc).__name__, "message": str(exc)
            }
        model = model.to("cuda:0")
        before_result = model(x)
        before = before_result[0].detach().clone()
        repeated = model(x)[0].detach().clone()
        before_stages = spatial_stages(model, x)
        labels = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        for name, action in (
            ("cross_entropy_tuple", lambda: torch.nn.CrossEntropyLoss()(before_result, labels)),
            ("torch_max_tuple", lambda: torch.max(before_result, dim=1)),
        ):
            try:
                action()
                findings[name] = "unexpected_success"
            except Exception as exc:
                findings[name] = {"error_type": type(exc).__name__,
                                  "message": str(exc).splitlines()[0]}
        model.switch_to_deploy()
        after = model(x)[0].detach().clone()
        after_stages = spatial_stages(model, x)
        findings["repeat_before_fusion"] = compare(before, repeated)
        findings["logits_before_after"] = compare(before, after)
        findings["stage_differences"] = {
            name: compare(before_stages[name], after_stages[name])
            for name in before_stages
        }
    OUTPUT.write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(findings, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
