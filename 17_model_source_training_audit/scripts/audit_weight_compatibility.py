"""Safe read-only model/weight audit; no backward pass or historical writes."""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
ROUND = ROOT / "17_model_source_training_audit"
OUT = ROUND / "outputs"
MODELS = [
    ("DWPar", "LiPar-main/DWParNet/par_DWconv2.py", "ParDW", (5,), "space", "historical"),
    ("STPar", "LiPar-main/STParNet/par_DW_LSTM4.py", "ParDWLSTM", (9, 32, 2, 5), "spatiotemporal", "historical"),
    ("IDWPar_100", "LiPar-main/new/DW_new/DWpar_new.py", "ParDW_100", (5,), "space", "improved"),
    ("IDWPar_075", "LiPar-main/new/DW_new/DWpar_new.py", "ParDW_075", (5,), "space", "improved"),
    ("IDWPar_050", "LiPar-main/new/DW_new/DWpar_new.py", "ParDW_050", (5,), "space", "improved"),
    ("ISTPar_100", "LiPar-main/new/ST_new/STpar_new.py", "ParST_100", (9, 32, 2, 5), "spatiotemporal", "improved"),
    ("ISTPar_075", "LiPar-main/new/ST_new/STpar_new.py", "ParST_075", (9, 32, 2, 5), "spatiotemporal", "improved"),
    ("ISTPar_050", "LiPar-main/new/ST_new/STpar_new.py", "ParST_050", (9, 32, 2, 5), "spatiotemporal", "improved"),
    ("CANet", "LiPar-main/BaselineModels/CANet/CANet.py", "CANet", (9, 32, 1, 5), "baseline", "historical"),
    ("EfficientNetB0", "LiPar-main/BaselineModels/EfficientNet/EfficientNet.py", "efficientnet_b0", (5,), "baseline", "historical"),
    ("MobileNetV3Small", "LiPar-main/BaselineModels/MobileNetV3/model_v3.py", "mobilenet_v3_small", (5,), "baseline", "historical"),
]
WEIGHTS = [
    ("DWPar", "LiPar-main/DWParNet/weight_res_seq/ParDWconv2.pth"),
    ("STPar", "LiPar-main/STParNet/weight_res_seq/ParDWLSTM7_20_.pth"),
    ("STPar", "LiPar-main/STParNet/weight_res_seq/ParDWLSTM7_20_CPU.pth"),
    *[(f"IDWPar_{w}", f"LiPar-main/new/DW_new/weight_res_seq/ParDWnew_{w}_epoch15{s}.pth")
      for w in ("100", "075", "050") for s in ("", "_NS")],
    *[(f"ISTPar_{w}", f"LiPar-main/new/ST_new/weight_res_seq/ParSTnew_{w}_epoch15.pth")
      for w in ("100", "075", "050")],
]
MODULES: dict[str, object] = {}


def import_file(rel: str):
    if rel not in MODULES:
        name = "round17_" + rel.replace("/", "_").replace(".", "_").replace("-", "_")
        spec = importlib.util.spec_from_file_location(name, ROOT / rel)
        if spec is None or spec.loader is None:
            raise ImportError(rel)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        MODULES[rel] = module
    return MODULES[rel]


def construct(row):
    _, rel, cls, args, _, _ = row
    return getattr(import_file(rel), cls)(*args)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parameter_count(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    by_child = {name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()}
    convs = [{"module": name, "in": layer.in_channels, "out": layer.out_channels,
              "kernel": list(layer.kernel_size), "stride": list(layer.stride),
              "groups": layer.groups} for name, layer in model.named_modules()
             if isinstance(layer, torch.nn.Conv2d)]
    return {"total": total, "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "by_child": by_child, "convolutions": convs}


def forward(model, device: str) -> dict:
    model = model.to(device).eval()
    x = torch.randn((2, 3, 9, 9), dtype=torch.float32, device=device)
    shapes = {}
    hooks = []
    for name in ("branch1", "branch2", "branch3", "conv", "avgpool", "fc", "fc1", "fc2"):
        child = getattr(model, name, None)
        if child is not None:
            hooks.append(child.register_forward_hook(lambda _m, _i, o, n=name: shapes.__setitem__(n, list(o.shape))))
    try:
        with torch.no_grad():
            result = model(x)
        logits = result[0] if isinstance(result, tuple) else result
        return {"status": "PASS", "return_type": type(result).__name__,
                "logits_shape": list(logits.shape), "finite": bool(torch.isfinite(logits).all()),
                "timing": float(result[1]) if isinstance(result, tuple) and len(result) > 1 else None,
                "child_shapes": shapes}
    except Exception as exc:
        return {"status": "FAIL", "error": f"{type(exc).__name__}: {str(exc)[:500]}", "child_shapes": shapes}
    finally:
        for hook in hooks:
            hook.remove()


def compare_state(model, state) -> dict:
    if not isinstance(state, dict):
        return {"status": "NOT_STATE_DICT", "type": type(state).__name__}
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    shape = [{"key": key, "expected": list(expected[key].shape), "actual": list(state[key].shape)}
             for key in sorted(set(expected) & set(state))
             if not hasattr(state[key], "shape") or tuple(expected[key].shape) != tuple(state[key].shape)]
    result = {"missing_keys": missing[:30], "missing_count": len(missing),
              "unexpected_keys": unexpected[:30], "unexpected_count": len(unexpected),
              "shape_mismatch": shape[:30], "shape_mismatch_count": len(shape)}
    try:
        model.load_state_dict(state, strict=True)
        result["strict_load"] = "PASS"
    except Exception as exc:
        result["strict_load"] = "FAIL"
        result["error"] = f"{type(exc).__name__}: {str(exc)[:700]}"
    return result


def equivalent(model, x, *, is_block=False) -> dict:
    model.eval()
    deployed = copy.deepcopy(model).eval()
    before = parameter_count(model)["total"]
    deployed.switch_to_deploy()
    after = parameter_count(deployed)["total"]
    with torch.no_grad():
        a = model(x)
        b = deployed(x)
    if not is_block:
        a = a[0] if isinstance(a, tuple) else a
        b = b[0] if isinstance(b, tuple) else b
    diff = (a - b).abs()
    return {"device": str(x.device), "params_before": before, "params_after": after,
            "max_abs": float(diff.max()), "max_rel": float((diff / (a.abs() + 1e-8)).max()),
            "max_tolerance_ratio": float((diff / (1e-5 + 1e-4 * a.abs())).max()),
            "rtol": 1e-4, "atol": 1e-5,
            "allclose": bool(torch.allclose(a, b, rtol=1e-4, atol=1e-5))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(17)
    cuda = torch.cuda.is_available()
    env = {"python": sys.version.split()[0], "torch": torch.__version__,
           "cuda_available": cuda, "gpu": torch.cuda.get_device_name(0) if cuda else None}
    inventory = {"environment": env, "models": {}, "branch_variants": {}}
    smoke = {"environment": env, "models": {}}
    model_rows = {name: row for row in MODELS for name in (row[0],)}
    with (ROUND / "model_registry.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["paper_name", "source", "python_class", "type", "status", "parameters", "trainable", "output_classes"])
        for row in MODELS:
            name, rel, cls, args, kind, status = row
            try:
                model = construct(row)
                details = parameter_count(model)
                inventory["models"][name] = {"source": rel, "class": cls, "type": kind,
                                             "status": status, **details}
                smoke["models"][name] = {"cpu": forward(copy.deepcopy(model), "cpu")}
                if cuda and kind != "baseline":
                    smoke["models"][name]["cuda"] = forward(copy.deepcopy(model), "cuda")
                writer.writerow([name, rel, cls, kind, status, details["total"], details["trainable"], 5])
            except Exception as exc:
                inventory["models"][name] = {"source": rel, "status": "NOT_RUN", "error": repr(exc)}
                writer.writerow([name, rel, cls, kind, "NOT_RUN", "", "", 5])
    try:
        import_file("LiPar-main/new/ST_new/STpar_new_branch.py")
        inventory["branch_variants"] = {name: "imported; static-only audit" for name in
                                        ("ParST_051", "ParST_052", "ParST_053", "ParST_054", "ParST_055", "ParST_050")}
    except Exception as exc:
        inventory["branch_variants"] = {"status": "NOT_RUN", "error": repr(exc),
                                        "reason": "missing import dependency; no package installation authorized"}
    weights = []
    for name, rel in WEIGHTS:
        path = ROOT / rel
        item = {"model": name, "path": rel, "exists": path.is_file()}
        if path.is_file():
            item.update({"bytes": path.stat().st_size, "sha256": sha(path)})
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
                item["training_structure"] = compare_state(construct(model_rows[name]), state)
                if name.startswith(("IDW", "IST")):
                    deploy = construct(model_rows[name])
                    deploy.switch_to_deploy()
                    item["deploy_structure"] = compare_state(deploy, state)
            except Exception as exc:
                item["safe_load_error"] = f"{type(exc).__name__}: {str(exc)[:700]}"
        weights.append(item)
    equivalence = {"tolerance": {"rtol": 1e-4, "atol": 1e-5}, "blocks": {}, "full_models": {}}
    for rel in ("LiPar-main/new/DW_new/DWpar_new.py", "LiPar-main/new/ST_new/STpar_new.py"):
        cls = import_file(rel).CBRblock
        for channels, stride, groups in ((8, 1, 1), (8, 2, 8)):
            block = cls(channels, channels, stride=stride, groups=groups).eval()
            x = torch.randn((2, channels, 9, 9))
            key = f"{Path(rel).name}/channels{channels}/stride{stride}/groups{groups}"
            try:
                equivalence["blocks"][key] = equivalent(block, x, is_block=True)
            except Exception as exc:
                equivalence["blocks"][key] = {"status": "FAIL", "error": repr(exc)}
    if cuda:
        for name in ("IDWPar_100", "ISTPar_100"):
            try:
                model = construct(model_rows[name]).to("cuda").eval()
                equivalence["full_models"][name] = equivalent(model, torch.randn((2, 3, 9, 9), device="cuda"))
            except Exception as exc:
                equivalence["full_models"][name] = {"status": "FAIL", "error": repr(exc)}
    for path, data in ((ROUND / "model_parameter_inventory.json", inventory),
                       (ROUND / "weight_compatibility_results.json", {"environment": env, "weights": weights}),
                       (OUT / "forward_smoke_results.json", smoke),
                       (OUT / "deploy_equivalence_results.json", equivalence)):
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"models": len(inventory["models"]), "weights": len(weights),
                      "strict_training_pass": sum(x.get("training_structure", {}).get("strict_load") == "PASS" for x in weights),
                      "cuda_core_success": sum(x.get("cuda", {}).get("status") == "PASS" for x in smoke["models"].values()),
                      "full_equivalence": {k: v.get("allclose") for k, v in equivalence["full_models"].items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
