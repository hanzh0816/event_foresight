"""Local RGB-conditioned channel modulation of observed Event features."""

import torch
from torch import nn


class RGBEventGate(nn.Module):
    """Multiply Event channels by a bounded, initially identity RGB gate.

    Inputs are aligned ``[batch, time, patch, channel]`` feature tensors.
    ``anchor_visible`` marks Event timestamps with an available historical
    RGB anchor; earlier Event features pass through unchanged. The RGB MLP
    shares weights across patches and timestamps and does not mix either.
    """

    def __init__(self, feature_dim, bottleneck_dim):
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.mlp = nn.Sequential(nn.Linear(feature_dim, bottleneck_dim), nn.GELU(),
                                 nn.Linear(bottleneck_dim, feature_dim))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, event_context, rgb_context, anchor_visible=None):
        gamma = self.mlp(self.norm(rgb_context))
        if anchor_visible is not None:
            visible = anchor_visible.to(device=gamma.device).reshape(1, -1, 1, 1)
            gamma = gamma.masked_fill(~visible, 0)
        return event_context * (1 + torch.tanh(gamma))
