"""Prove the HWC-to-CHW temporal reshape effect without touching CAN data."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "17_model_source_training_audit/outputs/temporal_order_test.json"


def run() -> dict:
    original = np.arange(27 * 9, dtype=np.uint8).reshape(27, 9)
    hwc = original.reshape(9, 9, 3)
    # Real PNG encode/decode and the same ToTensor operation used by the trainers.
    with io.BytesIO() as stream:
        Image.fromarray(hwc, mode="RGB").save(stream, format="PNG")
        stream.seek(0)
        with Image.open(stream) as decoded:
            x = transforms.ToTensor()(decoded).unsqueeze(0)
    wrong = (x.reshape(-1, 27, 9) * 255).round().to(torch.uint8)[0].numpy()
    restored = (x.permute(0, 2, 3, 1).reshape(-1, 27, 9) * 255).round().to(torch.uint8)[0].numpy()
    mismatches = np.argwhere(wrong != original)
    samples = [{"t": int(t), "feature": int(f), "expected": int(original[t, f]),
                "actual": int(wrong[t, f]), "source_linear_index": int(3 * ((9 * t + f) % 81) + (9 * t + f) // 81)}
               for t, f in mismatches[:12]]
    return {"input_matrix_shape": list(original.shape), "png_shape_hwc": list(hwc.shape),
            "totensor_shape": list(x.shape), "legacy_reshape_shape": list(wrong.shape),
            "legacy_exact": bool(np.array_equal(wrong, original)),
            "legacy_mismatched_elements": int(len(mismatches)),
            "permuted_exact": bool(np.array_equal(restored, original)),
            "permuted_mismatched_elements": int(np.count_nonzero(restored != original)),
            "first_legacy_row": wrong[0].astype(int).tolist(),
            "first_original_row": original[0].astype(int).tolist(),
            "mismatch_examples": samples,
            "formula": "r=9*t+f; c=floor(r/81); p=r mod 81; received=original_flat[3*p+c]"}


if __name__ == "__main__":
    result = run()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("legacy_exact", "legacy_mismatched_elements",
                                              "permuted_exact", "permuted_mismatched_elements")},
                     ensure_ascii=False))
