"""Evaluation metrics for classification and semantic segmentation."""
import torch


@torch.no_grad()
def dice_score(logits, targets, num_classes=None, eps=1e-7, include_background=False):
    """Macro Dice for multiclass logits (B,C,...) and integer targets (B,...)."""
    if logits.ndim != targets.ndim + 1:
        raise ValueError("Expected logits (B,C,...) and targets (B,...).")
    classes = num_classes or logits.shape[1]
    pred = logits.argmax(dim=1)
    scores = []
    start = 0 if include_background else 1
    for cls in range(start, classes):
        p = (pred == cls).float()
        t = (targets == cls).float()
        denom = p.sum() + t.sum()
        if denom == 0:
            continue
        scores.append((2 * (p * t).sum() + eps) / (denom + eps))
    return torch.stack(scores).mean().item() if scores else 1.0


@torch.no_grad()
def iou_score(logits, targets, num_classes=None, eps=1e-7, include_background=False):
    """Macro intersection-over-union for multiclass segmentation."""
    pred = logits.argmax(dim=1)
    classes = num_classes or logits.shape[1]
    scores = []
    start = 0 if include_background else 1
    for cls in range(start, classes):
        p = pred == cls
        t = targets == cls
        union = (p | t).sum()
        if union == 0:
            continue
        scores.append(((p & t).sum().float() + eps) / (union.float() + eps))
    return torch.stack(scores).mean().item() if scores else 1.0


@torch.no_grad()
def classification_accuracy(logits, targets):
    return (logits.argmax(dim=1) == targets).float().mean().item()
