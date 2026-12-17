"""Event alignment and next-window occupancy supervision."""

from torch.nn import functional as F


def event_alignment_loss(events, targets, activity, *, beta=0.1, cosine_weight=0.2):
    if events.shape != targets.shape or activity.shape != targets.shape[:-1]:
        raise ValueError("Event alignment requires matching [B,T,N,D] features and [B,T,N] activity")
    targets = targets.detach().float()
    error = F.smooth_l1_loss(events.float(), targets, beta=beta, reduction="none").mean(-1)
    error = error + cosine_weight * (1 - F.cosine_similarity(events.float(), targets, dim=-1))
    mask = activity.to(error.dtype)
    # Each sample/time contributes equally; an empty active set contributes zero.
    return ((error * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()


def event_future_loss(logits, targets, *, gamma=2.0):
    """Average focal loss over present classes, then over [batch, time]."""
    scores = logits.float()
    labels = targets.detach().float()
    prob = scores.sigmoid()
    p_target = prob * labels + (1 - prob) * (1 - labels)
    focal = F.binary_cross_entropy_with_logits(scores, labels, reduction="none")
    focal = focal * (1 - p_target).pow(gamma)

    # An empty window contributes its full negative-class loss, and vice versa.
    def class_mean(mask):
        count = mask.flatten(2).sum(-1)
        mean = (focal * mask).flatten(2).sum(-1) / count.clamp_min(1)
        return mean, (count > 0).float()

    positive, has_positive = class_mean(labels)
    negative, has_negative = class_mean(1 - labels)
    return ((positive + negative) / (has_positive + has_negative).clamp_min(1)).mean()
