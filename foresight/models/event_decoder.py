"""Training-only decoder for future Event occupancy."""

from __future__ import annotations

from torch import Tensor, channels_last, nn
from torch.nn import functional as F


class EventFutureDecoder(nn.Module):
    """Decode each state or forecast multiple windows from the final state.

    Polarity axis 0 is negative and axis 1 is positive. Frames share the same
    spatial decoder; no operation mixes their features or statistics.
    """

    def __init__(
        self, feature_dim: int = 768, grid_size: tuple[int, int] = (32, 64),
        bins: int = 10, hidden_dim: int = 128,
        target_size: tuple[int, int] = (128, 256), horizon_steps: int = 1,
    ) -> None:
        super().__init__()
        self.grid_size = tuple(grid_size)
        self.target_size = tuple(target_size)
        self.bins = bins
        self.horizon_steps = horizon_steps
        self.projection = nn.Sequential(nn.Conv2d(feature_dim, hidden_dim, 1), nn.GELU())
        self.refine_half = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1), nn.GELU(),
        )
        self.refine_full = nn.Sequential(
            nn.Conv2d(hidden_dim // 2, hidden_dim // 4, 3, padding=1), nn.GELU(),
        )
        self.output = nn.Conv2d(hidden_dim // 4, horizon_steps * 2 * bins, 1)
        # Token-to-image views are channels-last. Match convolution weights to
        # that layout so their gradients also match DDP's bucket strides.
        self.to(memory_format=channels_last)
        self.architecture = {
            "feature_dim": feature_dim, "grid_size": self.grid_size,
            "bins": bins, "hidden_dim": hidden_dim, "target_size": self.target_size,
        }
        if horizon_steps > 1:
            self.architecture["horizon_steps"] = horizon_steps

    def forward(self, features: Tensor) -> Tensor:
        if self.horizon_steps > 1:
            features = features[:, -1:]
        batch, steps, _, channels = features.shape
        features = features.reshape(batch * steps, -1, channels).transpose(1, 2)
        features = features.reshape(batch * steps, channels, *self.grid_size)
        features = self.projection(features)
        features = F.interpolate(
            features, size=tuple(size // 2 for size in self.target_size),
            mode="bilinear", align_corners=False,
        )
        features = self.refine_half(features)
        features = F.interpolate(
            features, size=self.target_size, mode="bilinear", align_corners=False,
        )
        logits = self.output(self.refine_full(features))
        return logits.reshape(batch, steps * self.horizon_steps, self.bins, 2, *self.target_size)
