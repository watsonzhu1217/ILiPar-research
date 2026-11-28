"""Five-class validation metrics with an explicit frozen class order."""

from __future__ import annotations

import torch

CLASS_ORDER = ("normal", "dos", "fuzzy", "gear", "rpm")


def scores_from_confusion(confusion: torch.Tensor) -> dict:
    """Rows are true classes, columns are predicted classes; absent classes score zero."""
    matrix = torch.as_tensor(confusion)
    if (matrix.shape != (5, 5) or matrix.dtype == torch.bool
            or matrix.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
            or bool(torch.any(matrix < 0))):
        raise ValueError("Expected nonnegative integer 5x5 confusion matrix")
    matrix = matrix.to(dtype=torch.int64, device="cpu")
    samples = int(matrix.sum().item())
    if samples <= 0:
        raise ValueError("Cannot score an empty validation set")
    tp = matrix.diag().to(torch.float64)
    predicted = matrix.sum(dim=0).to(torch.float64)
    actual = matrix.sum(dim=1).to(torch.float64)
    precision = torch.where(predicted > 0, tp / predicted.clamp(min=1), torch.zeros_like(tp))
    recall = torch.where(actual > 0, tp / actual.clamp(min=1), torch.zeros_like(tp))
    denominator = precision + recall
    f1 = torch.where(denominator > 0, 2 * precision * recall / denominator.clamp(min=1e-12),
                     torch.zeros_like(tp))
    return {
        "samples": samples,
        "class_order": list(CLASS_ORDER),
        "confusion_matrix": matrix.tolist(),
        "confusion_rows": "true_class",
        "confusion_columns": "predicted_class",
        "accuracy": float(tp.sum().item() / samples),
        "macro_precision": float(precision.mean().item()),
        "macro_recall": float(recall.mean().item()),
        "macro_f1": float(f1.mean().item()),
        "per_class": {
            name: {"precision": float(precision[index].item()),
                   "recall": float(recall[index].item()),
                   "f1": float(f1[index].item()),
                   "support": int(actual[index].item())}
            for index, name in enumerate(CLASS_ORDER)
        },
    }


class FiveClassAccumulator:
    """Keep a 5x5 table, rather than all validation logits, in memory."""

    def __init__(self) -> None:
        self.confusion = torch.zeros((5, 5), dtype=torch.int64)

    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        if (not isinstance(logits, torch.Tensor) or not isinstance(labels, torch.Tensor)
                or logits.ndim != 2 or logits.shape[1] != 5
                or labels.ndim != 1 or logits.shape[0] != labels.shape[0]
                or labels.numel() == 0 or labels.dtype != torch.long):
            raise ValueError("Expected nonempty [N,5] logits and int64 [N] labels")
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Nonfinite validation logits")
        if bool(torch.any(labels < 0)) or bool(torch.any(labels > 4)):
            raise ValueError("Validation labels outside frozen five classes")
        pred = logits.argmax(dim=1).to(device="cpu", dtype=torch.int64)
        truth = labels.to(device="cpu", dtype=torch.int64)
        self.confusion += torch.bincount(truth * 5 + pred, minlength=25).reshape(5, 5)

    def compute(self) -> dict:
        return scores_from_confusion(self.confusion)
