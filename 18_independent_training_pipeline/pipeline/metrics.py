"""Fixed-order five-class metrics without extra dependencies."""

import torch

from .constants import CLASS_ORDER


def five_class_metrics(logits, labels):
    if logits.ndim != 2 or logits.shape[1] != 5 or labels.ndim != 1:
        raise ValueError("Expected [N,5] logits and [N] labels")
    if logits.shape[0] != labels.shape[0] or logits.numel() == 0:
        raise ValueError("Empty or misaligned logits/labels")
    if labels.dtype != torch.long or torch.any(labels < 0) or torch.any(labels > 4):
        raise ValueError("Labels must be int64 in [0,4]")
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    pred = logits.argmax(dim=1).to("cpu")
    truth = labels.to("cpu")
    confusion = torch.bincount(truth * 5 + pred, minlength=25).reshape(5, 5)
    tp = confusion.diag().to(torch.float64)
    precision = tp / confusion.sum(dim=0).clamp(min=1)
    recall = tp / confusion.sum(dim=1).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    return {"class_order": list(CLASS_ORDER), "confusion_matrix": confusion.tolist(),
            "accuracy": float(tp.sum() / confusion.sum()),
            "macro_f1": float(f1.mean()),
            "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(),
            "samples": int(labels.numel())}
