"""Learned event fields followed by the existing recurrent RVT encoder.

Independent F3-inspired implementation: multiresolution coordinate embeddings,
per-pixel event sums, and a ConvNeXt-V2 feature field. Unlike the published F3
configuration, this variant keeps polarity, uses 50 ms packets, and learns
jointly from the project's future RGB feature loss without F3 pretraining.

References: https://arxiv.org/abs/2509.25146 and
https://github.com/grasp-lyrl/fast-feature-fields
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import TypedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .rvt import RVTEventEncoder, RVTState


class EventPacket(TypedDict):
    """A collated packet; events are int64 [x, y, time_bin, polarity, count]."""

    events: Tensor
    batch_indices: Tensor
    batch_size: int


class CoordinateGrid(nn.Module):
    """Trilinear embeddings with dense indexing until the table budget is met."""

    def __init__(
        self, resolution: tuple[int, int, int], features: int, table_size: int,
    ) -> None:
        super().__init__()
        # Resolution counts cells; interpolation uses their boundary vertices.
        vertices = tuple(value + 1 for value in resolution)
        grid_size = math.prod(vertices)
        self.hashed = grid_size > table_size
        self.entries = min(grid_size, table_size)
        self.weight = nn.Parameter(torch.empty(self.entries, features))
        nn.init.uniform_(self.weight, -1e-4, 1e-4)
        self.register_buffer("resolution", torch.tensor(resolution, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "dense_strides", torch.tensor((1, vertices[0], vertices[0] * vertices[1])),
            persistent=False,
        )
        self.register_buffer(
            "corners", torch.tensor(list(itertools.product((0, 1), repeat=3))),
            persistent=False,
        )

    def forward(self, coordinates: Tensor) -> Tensor:
        scaled = coordinates * self.resolution
        lower = scaled.floor().long()
        fraction = scaled - lower.float()
        vertices = lower[:, None, :] + self.corners[None, :, :]
        if self.hashed:
            indices = (
                vertices[..., 0]
                ^ (vertices[..., 1] * 2654435761)
                ^ (vertices[..., 2] * 805459861)
            ).remainder(self.entries)
        else:
            indices = (vertices * self.dense_strides).sum(dim=-1)
        weights = torch.where(
            self.corners[None, :, :].bool(), fraction[:, None, :], 1 - fraction[:, None, :],
        ).prod(dim=-1)
        return (self.weight[indices].float() * weights[..., None]).sum(dim=1)


class GlobalResponseNorm(nn.Module):
    """ConvNeXt-V2 channel response normalization on NHWC features."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor) -> Tensor:
        response = x.norm(p=2, dim=(1, 2), keepdim=True, dtype=torch.float32)
        response = (response / (response.mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)
        return x + self.gamma.to(x.dtype) * (x * response) + self.beta.to(x.dtype)


class FieldBlock(nn.Module):
    """A spatial ConvNeXt-V2 block with no change of resolution."""

    def __init__(self, channels: int, expansion: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.expand = nn.Linear(channels, channels * expansion)
        self.grn = GlobalResponseNorm(channels * expansion)
        self.project = nn.Linear(channels * expansion, channels)

    def forward(self, x: Tensor) -> Tensor:
        update = self.norm(self.depthwise(x).permute(0, 2, 3, 1))
        update = self.project(self.grn(F.gelu(self.expand(update))))
        return x + update.permute(0, 3, 1, 2)


class F3FeatureField(nn.Module):
    """Map timestamped events to a feature field in native sensor coordinates.

    Time bins increase from the packet's start. Their centers are converted to
    normalized age relative to its observation cutoff; polarity 0/1 has separate
    sums with shared coordinate tables. Coalesced counts preserve the sum over
    all original events. No future packet enters this field.
    """

    def __init__(
        self, sensor_size: tuple[int, int] = (480, 640), window_us: int = 50000,
        time_bin_us: int = 1000, levels: int = 4, features_per_level: int = 2,
        base_resolution: tuple[int, int, int] = (8, 8, 1),
        max_resolution: tuple[int, int, int] = (160, 120, 20),
        table_size: int = 524288, output_channels: int = 32, depth: int = 6,
        expansion: int = 2, event_chunk_size: int = 65536,
    ) -> None:
        super().__init__()
        sensor_size = tuple(int(value) for value in sensor_size)
        base_resolution = tuple(int(value) for value in base_resolution)
        max_resolution = tuple(int(value) for value in max_resolution)
        if len(sensor_size) != 2 or min(sensor_size) < 1:
            raise ValueError("F3 sensor_size needs positive height and width")
        if len(base_resolution) != 3 or len(max_resolution) != 3:
            raise ValueError("F3 grid resolutions need x, y, and time cell counts")
        if any(low < 1 or high < low for low, high in zip(base_resolution, max_resolution)):
            raise ValueError("F3 grid cell counts must be positive and nondecreasing")
        if min(window_us, time_bin_us, features_per_level, table_size, output_channels,
               depth, expansion, event_chunk_size) < 1 or levels < 2:
            raise ValueError("F3 dimensions must be positive and levels must be at least two")
        if window_us % time_bin_us:
            raise ValueError("F3 time_bin_us must divide window_us")
        self.sensor_size = sensor_size
        self.output_channels = output_channels
        self.features_per_level = features_per_level
        self.event_chunk_size = event_chunk_size
        resolutions = [
            tuple(round(low * (high / low) ** (level / (levels - 1)))
                  for low, high in zip(base_resolution, max_resolution))
            for level in range(levels)
        ]
        self.grids = nn.ModuleList([
            CoordinateGrid(resolution, features_per_level, table_size) for resolution in resolutions
        ])
        height, width = sensor_size
        self.register_buffer(
            "coordinate_scale", torch.tensor((1 / width, 1 / height, -time_bin_us / window_us)),
            persistent=False,
        )
        self.register_buffer(
            "coordinate_offset", torch.tensor((0.5 / width, 0.5 / height, 1 - 0.5 * time_bin_us / window_us)),
            persistent=False,
        )
        self.input_projection = nn.Conv2d(2 * levels * features_per_level, output_channels, 1).to(
            memory_format=torch.channels_last,
        )
        self.blocks = nn.Sequential(*[FieldBlock(output_channels, expansion) for _ in range(depth)])
        self.architecture = {
            "sensor_size": sensor_size, "window_us": window_us, "time_bin_us": time_bin_us,
            "levels": levels, "features_per_level": features_per_level,
            "base_resolution": base_resolution, "max_resolution": max_resolution,
            "table_size": table_size, "output_channels": output_channels,
            "depth": depth, "expansion": expansion, "event_chunk_size": event_chunk_size,
        }

    def forward(self, events: Tensor, batch_indices: Tensor, batch_size: int) -> Tensor:
        height, width = self.sensor_size
        fields = []
        # Compute one level and a bounded number of events at a time. In
        # particular, do not allocate [all_events, levels, 8, features] tensors.
        for grid in self.grids:
            summed = grid.weight.new_zeros(
                (batch_size * height * width * 2, self.features_per_level), dtype=torch.float32,
            )
            for first in range(0, events.shape[0], self.event_chunk_size):
                chunk = events[first:first + self.event_chunk_size]
                batches = batch_indices[first:first + self.event_chunk_size]
                coordinates = chunk[:, :3].float() * self.coordinate_scale + self.coordinate_offset
                values = grid(coordinates) * chunk[:, 4:5].float()
                destination = ((batches * height + chunk[:, 1]) * width + chunk[:, 0]) * 2 + chunk[:, 3]
                summed.index_add_(0, destination, values)
            # A completely empty packet must still produce zero gradients for
            # every embedding parameter when DDP find_unused_parameters=False.
            if events.shape[0] == 0:
                summed = summed + grid.weight[0].sum().float() * 0
            fields.append(summed.reshape(batch_size, height, width, 2 * self.features_per_level))
        field = torch.cat(fields, dim=-1).permute(0, 3, 1, 2)
        field = field.contiguous(memory_format=torch.channels_last)
        return self.blocks(self.input_projection(field))


class F3EventEncoder(nn.Module):
    """F3 field + RVT with the same token and streaming-state interface as RVT.

    The ragged input has one EventPacket per observation time. Each field is
    resized to the RVT input grid only after native-resolution event encoding.
    Checkpointing a complete step also avoids retaining the large field as the
    input to RVT's first convolution. Recurrent states retain gradients across
    the whole clip, including during non-reentrant checkpoint recomputation.
    """

    def __init__(self, f3_options: dict | None = None, **rvt_options) -> None:
        super().__init__()
        options = dict(f3_options or {})
        self.activation_checkpointing = options.pop("activation_checkpointing", True)
        self.frontend = F3FeatureField(**options)
        rvt_options["in_channels"] = self.frontend.output_channels
        self.rvt = RVTEventEncoder(**rvt_options)
        self.input_size = self.rvt.input_size
        self.output_grid = self.rvt.output_grid
        self.feature_dim = self.rvt.feature_dim
        self.in_channels = self.rvt.in_channels
        self.channels = self.rvt.channels
        self.output_stride = self.rvt.output_stride
        self.architecture = {
            **self.rvt.architecture,
            "f3": {**self.frontend.architecture, "activation_checkpointing": self.activation_checkpointing},
        }

    def _forward_step(
        self, events: Tensor, batch_indices: Tensor, batch_size: int, state: RVTState | None,
    ) -> tuple[Tensor, RVTState]:
        field = self.frontend(events, batch_indices, batch_size)
        field = F.interpolate(field, size=self.input_size, mode="bilinear", align_corners=False)
        return self.rvt(field[:, None], state=state, return_state=True)

    def forward(
        self, events: Sequence[EventPacket], state: RVTState | None = None, *,
        return_state: bool = False,
    ) -> Tensor | tuple[Tensor, RVTState]:
        outputs = []
        for packet in events:
            args = (packet["events"], packet["batch_indices"], packet["batch_size"], state)
            if self.activation_checkpointing and torch.is_grad_enabled():
                features, state = checkpoint(self._forward_step, *args, use_reentrant=False)
            else:
                features, state = self._forward_step(*args)
            outputs.append(features)
        features = torch.cat(outputs, dim=1)
        return (features, state) if return_state else features
