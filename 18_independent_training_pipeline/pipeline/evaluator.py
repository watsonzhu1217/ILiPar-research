"""Validation interface; test split is for one final, separately authorized run."""

import torch

from .metrics import five_class_metrics
from .model_adapters import forward_logits


@torch.no_grad()
def evaluate_batches(model, loader, criterion, device):
    model.eval()
    all_logits, all_labels = [], []
    weighted_loss, samples = 0.0, 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = forward_logits(model, images)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss")
        n = len(labels)
        weighted_loss += float(loss) * n
        samples += n
        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.detach().cpu())
    if not samples:
        raise ValueError("Empty evaluation loader")
    result = five_class_metrics(torch.cat(all_logits), torch.cat(all_labels))
    result["mean_loss"] = weighted_loss / samples
    return result
