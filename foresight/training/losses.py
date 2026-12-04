"""DINO alignment and self-supervised future Event occupancy losses."""

import torch
from torch.nn import functional as F


def event_alignment_loss(events, targets, activity, *, beta=1.0, cosine_weight=0.2):
    if events.shape != targets.shape or activity.shape != targets.shape[:-1]:
        raise ValueError("Event alignment requires matching [B,T,N,D] features and [B,T,N] activity")
    targets = targets.detach().float()
    error = F.smooth_l1_loss(events.float(), targets, beta=beta, reduction="none").mean(-1)
    error = error + cosine_weight * (1 - F.cosine_similarity(events.float(), targets, dim=-1))
    mask = activity.to(error.dtype)
    # Each sample/time contributes equally; an empty active set contributes zero.
    return ((error * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()


def event_future_loss(logits, targets, *, gamma=2.0, return_metrics=False):
    """Present-class-balanced focal loss, averaged over sample/time pairs.

    Inputs have shape [B,T,bins,2,H,W], with binary occupancy targets. Positive
    and negative cells are averaged separately within each sample/time pair;
    the pair's loss averages only the classes present there. An empty Event
    window therefore contributes its negative-cell loss, not half that loss.

    Computation stays in FP32 and uses stable BCE logits. Optional diagnostics
    are detached and local; callers choose when to synchronize their averages.
    """
    scores = logits.float()
    labels = targets.detach().to(dtype=torch.float32)
    probabilities = scores.sigmoid()
    probability_target = probabilities * labels + (1 - probabilities) * (1 - labels)
    focal = F.binary_cross_entropy_with_logits(scores, labels, reduction="none")
    focal = focal * (1 - probability_target).pow(gamma)
    positive_count = labels.flatten(2).sum(-1)
    negative_count = (1 - labels).flatten(2).sum(-1)
    positive_focal = (focal * labels).flatten(2).sum(-1) / positive_count.clamp_min(1)
    negative_focal = (focal * (1 - labels)).flatten(2).sum(-1) / negative_count.clamp_min(1)
    positive_present = (positive_count > 0).to(scores.dtype)
    negative_present = (negative_count > 0).to(scores.dtype)
    present_classes = positive_present + negative_present
    loss = (
        (positive_focal + negative_focal) / present_classes.clamp_min(1)
    ).mean()
    if not return_metrics:
        return loss
    with torch.no_grad():
        metrics = _event_future_metrics(
            probabilities.detach(), labels, positive_count, negative_count,
            positive_focal.detach(), negative_focal.detach(),
        )
    return loss, metrics


def _event_future_metrics(
    probabilities, labels, positive_count, negative_count, positive_focal, negative_focal,
):
    # All summaries average over sample/time pairs. A missing class contributes
    # zero to that class's score/loss; precision/recall/IoU use zero for 0/0.
    positives = (probabilities * labels).flatten(2).sum(-1)
    negatives = (probabilities * (1 - labels)).flatten(2).sum(-1)
    predicted = probabilities >= 0.5
    occupied = labels.bool()
    intersection = (predicted & occupied).flatten(2).sum(-1).float()
    predicted_count = predicted.flatten(2).sum(-1).float()
    union = (predicted | occupied).flatten(2).sum(-1).float()
    return {
        "activity": (positive_count / (positive_count + negative_count).clamp_min(1)).mean(),
        "positive_focal": positive_focal.mean(),
        "negative_focal": negative_focal.mean(),
        "positive_score": (positives / positive_count.clamp_min(1)).mean(),
        "negative_score": (negatives / negative_count.clamp_min(1)).mean(),
        "precision": (intersection / predicted_count.clamp_min(1)).mean(),
        "recall": (intersection / positive_count.clamp_min(1)).mean(),
        "iou": (intersection / union.clamp_min(1)).mean(),
    }


@torch.no_grad()
def event_future_metrics(logits, targets, *, gamma=2.0):
    """Standalone diagnostics; use return_metrics=True with a training loss."""
    _, metrics = event_future_loss(logits, targets, gamma=gamma, return_metrics=True)
    return metrics
