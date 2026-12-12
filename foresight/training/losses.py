"""Auxiliary supervision in the frozen DINO space."""

import torch
from torch.nn import functional as F


def local_correspondence_loss(prediction, target, history, grid_size, *, temperature=0.1):
    """Mean KL(teacher || prediction) over valid 3x3 neighbors in each preceding frame."""
    height, width = grid_size
    if (prediction.ndim != 4 or prediction.shape != target.shape or target.shape != history.shape
            or prediction.shape[2] != height * width):
        raise ValueError("Local correspondence requires matching [B,T,H*W,D] features")

    # Keep batch and time separate. Every output at i+1 uses only frame i as keys.
    keys = F.normalize(history.detach().float(), dim=-1).unflatten(2, grid_size)
    keys = F.pad(keys, (0, 0, 1, 1, 1, 1))
    valid = torch.ones((height, width), dtype=torch.bool, device=keys.device)
    valid = F.pad(valid, (1, 1, 1, 1)).unfold(0, 3, 1).unfold(1, 3, 1).flatten(-2)

    def log_probs(features):
        query = F.normalize(features.float(), dim=-1).unflatten(2, grid_size)
        # Slice the padded keys so only the scalar scores need a nine-neighbor axis.
        scores = torch.stack([
            (query * keys[:, :, r:r + height, c:c + width]).sum(-1)
            for r in range(3) for c in range(3)
        ], dim=-1)
        # A finite sentinel gives zero probability without -inf - (-inf) in KL.
        logits = (scores / temperature).masked_fill(~valid, torch.finfo(scores.dtype).min)
        return F.log_softmax(logits, dim=-1)

    teacher = log_probs(target.detach())
    student = log_probs(prediction)
    return F.kl_div(student, teacher, log_target=True, reduction="none").sum(-1).mean()


def event_alignment_loss(events, targets, activity, *, beta=1.0, cosine_weight=0.2):
    if events.shape != targets.shape or activity.shape != targets.shape[:-1]:
        raise ValueError("Event alignment requires matching [B,T,N,D] features and [B,T,N] activity")
    targets = targets.detach().float()
    error = F.smooth_l1_loss(events.float(), targets, beta=beta, reduction="none").mean(-1)
    error = error + cosine_weight * (1 - F.cosine_similarity(events.float(), targets, dim=-1))
    mask = activity.to(error.dtype)
    # Each sample/time contributes equally; an empty active set contributes zero.
    return ((error * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()
