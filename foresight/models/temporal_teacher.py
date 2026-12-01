"""Event-only, bidirectional, target-centered DINOv2 feature reconstruction.

Fine and context event streams keep time as a separate axis until deformable
cross-attention aggregates their observations at the query's spatial grid.
All windows are centered on the target timestamp; no state crosses examples.
"""

from collections.abc import Mapping
from copy import deepcopy
from math import pi, sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .dinov2_teacher import DINOv2EventTeacher, EventPatchAdapter
from .encoder import BACKBONE


DEFAULT_TEMPORAL_OPTIONS = dict(
    temporal_dim=192, temporal_heads=4, temporal_depth=2,
    temporal_adapter_channels=[24, 48, 96], deformable_heads=4,
    deformable_points=4, max_offset_patches=4.0, time_slice_chunk=4,
    attention_site_chunk=4096, local_window_us=50000, local_bins=25,
    context_window_us=200000, context_bins=20,
)


class TemporalAttentionBlock(nn.Module):
    """Bidirectional attention at each spatial site, with bounded CUDA batches."""

    def __init__(self, dim, heads, site_chunk):
        super().__init__()
        self.heads, self.site_chunk = heads, site_chunk
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.projection = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, features):
        batch, time, sites, dim = features.shape
        sequences = features.permute(0, 2, 1, 3).reshape(batch * sites, time, dim)
        outputs = []
        for part in sequences.split(self.site_chunk, dim=0):
            qkv = self.qkv(self.norm1(part)).reshape(
                len(part), time, 3, self.heads, dim // self.heads,
            ).permute(2, 0, 3, 1, 4)
            attended = F.scaled_dot_product_attention(
                qkv[0], qkv[1], qkv[2], dropout_p=0.0, is_causal=False,
            ).transpose(1, 2).reshape(len(part), time, dim)
            mixed = part + self.projection(attended)
            outputs.append(mixed + self.mlp(self.norm2(mixed)))
        return torch.cat(outputs).reshape(batch, sites, time, dim).permute(0, 2, 1, 3)


class TargetTimeDeformableAttention(nn.Module):
    """Query-conditioned spatial samples across every past and future time bin.

Offsets are measured in output patches. Each time chunk returns sufficient
statistics for one global softmax over all (time, sample-point) pairs. Sampling
and exponentials use FP32, including under BF16 autocast. Checkpointing these
chunks avoids keeping full sampled key/value tensors for backward.
"""

    def __init__(self, query_dim, dim, heads, points, grid_size, max_offset, time_chunk):
        super().__init__()
        self.dim, self.heads, self.points = dim, heads, points
        self.grid_size, self.max_offset, self.time_chunk = tuple(grid_size), max_offset, time_chunk
        self.query_norm = nn.LayerNorm(query_dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.query = nn.Linear(query_dim, dim)
        self.key_value = nn.Linear(dim, 2 * dim)
        self.query_offsets = nn.Linear(query_dim, heads * points * 2)
        self.memory_offsets = nn.Linear(dim, heads * points * 2)
        self.point_bias = nn.Linear(query_dim, heads * points)
        self.output = nn.Linear(dim, query_dim)
        self.layer_scale = nn.Parameter(torch.full((query_dim,), 0.1))
        # Nonzero weights preserve first-step gradients into every new branch.
        nn.init.normal_(self.query_offsets.weight, std=0.01)
        nn.init.normal_(self.memory_offsets.weight, std=0.01)
        nn.init.zeros_(self.query_offsets.bias)
        nn.init.zeros_(self.memory_offsets.bias)
        height, width = self.grid_size
        yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        centers = torch.stack(((xx + 0.5) * 2 / width - 1, (yy + 0.5) * 2 / height - 1), -1)
        self.register_buffer("grid_centers", centers.reshape(1, 1, height * width, 1, 2), persistent=False)
        self.register_buffer("offset_units", torch.tensor([2 / width, 2 / height]), persistent=False)

    def _chunk_statistics(self, memory, query, offsets, point_bias):
        batch, time, sites, dim = memory.shape
        heads, points, width = self.heads, self.points, dim // self.heads
        normalized = self.memory_norm(memory)
        temporal_offsets = self.memory_offsets(normalized).reshape(batch, time, sites, heads, points, 2)
        patch_offsets = (temporal_offsets + offsets[:, None]).tanh() * self.max_offset
        # [B,T,H,N,P,2], then batch time and heads for grid_sample.
        grid = self.grid_centers[:, :, :, None] + patch_offsets.float() * self.offset_units
        grid = grid.permute(0, 1, 3, 2, 4, 5).reshape(batch * time * heads, sites, points, 2)
        key_value = self.key_value(normalized).reshape(batch, time, sites, 2, heads, width)
        key_value = key_value.permute(0, 1, 4, 3, 5, 2).reshape(
            batch * time * heads, 2 * width, *self.grid_size,
        )
        with torch.autocast(device_type=memory.device.type, enabled=False):
            sampled = F.grid_sample(
                key_value.float(), grid.float(), mode="bilinear", padding_mode="border", align_corners=False,
            ).reshape(batch, time, heads, 2, width, sites, points)
            keys = sampled[:, :, :, 0].permute(0, 4, 2, 1, 5, 3)
            values = sampled[:, :, :, 1].permute(0, 4, 2, 1, 5, 3)
            logits = (query.float()[:, :, :, None, None] * keys).sum(-1) / sqrt(width)
            logits = logits + point_bias.float()[:, :, :, None]
            maximum = logits.amax(dim=(-2, -1)).detach()
            weights = torch.exp(logits - maximum[..., None, None])
            denominator = weights.sum(dim=(-2, -1))
            numerator = (weights[..., None] * values).sum(dim=(-3, -2))
        return maximum, denominator, numerator

    def forward(self, queries, memory, activation_checkpointing=False):
        batch, sites, _ = queries.shape
        normalized = self.query_norm(queries)
        query = self.query(normalized).reshape(batch, sites, self.heads, self.dim // self.heads)
        offsets = self.query_offsets(normalized).reshape(batch, sites, self.heads, self.points, 2)
        point_bias = self.point_bias(normalized).reshape(batch, sites, self.heads, self.points)
        statistics = []
        for part in memory.split(self.time_chunk, dim=1):
            if activation_checkpointing and self.training and torch.is_grad_enabled():
                item = checkpoint(self._chunk_statistics, part, query, offsets, point_bias, use_reentrant=False)
            else:
                item = self._chunk_statistics(part, query, offsets, point_bias)
            statistics.append(item)
        maxima = torch.stack([item[0] for item in statistics])
        reference = maxima.amax(dim=0)
        factors = (maxima - reference).exp()
        denominator = sum(factor * item[1] for factor, item in zip(factors, statistics, strict=True))
        numerator = sum(factor[..., None] * item[2] for factor, item in zip(factors, statistics, strict=True))
        aggregated = (numerator / denominator[..., None]).reshape(batch, sites, self.dim).to(queries.dtype)
        return queries + self.layer_scale.to(queries.dtype) * self.output(aggregated)


class TemporalDINOv2EventTeacher(DINOv2EventTeacher):
    """Fixed-window Event teacher with explicit time and target-centered fusion."""

    model_name = "temporal-dinov2-event-teacher-v3"

    def __init__(
        self, encoder=None, image_size=(448, 896), event_options=None,
        adapter_channels=(64, 128, 256), activation_checkpointing=False, temporal_options=None,
    ):
        options = deepcopy(DEFAULT_TEMPORAL_OPTIONS)
        supplied = dict(temporal_options or {})
        if set(supplied) - set(options):
            raise ValueError(f"Unsupported temporal options: {sorted(set(supplied) - set(options))}")
        options.update(supplied)
        integer_fields = set(options) - {"temporal_adapter_channels", "max_offset_patches"}
        if any(type(options[key]) is not int or options[key] <= 0 for key in integer_fields):
            raise ValueError("Temporal dimensions, bins, windows and chunk sizes must be positive integers")
        if (options["temporal_dim"] % options["temporal_heads"]
                or options["temporal_dim"] % options["deformable_heads"]):
            raise ValueError("temporal_dim must be divisible by both attention head counts")
        if (type(options["max_offset_patches"]) not in (int, float)
                or not 0 < options["max_offset_patches"] < float("inf")):
            raise ValueError("max_offset_patches must be finite and positive")
        if options["attention_site_chunk"] > 16384:
            raise ValueError("attention_site_chunk must not exceed the safe CUDA batch limit of 16384")
        for scale in ("local", "context"):
            if options[f"{scale}_window_us"] % options[f"{scale}_bins"]:
                raise ValueError("Temporal windows must divide evenly into time bins")
        if options["local_window_us"] > options["context_window_us"]:
            raise ValueError("The local temporal window cannot exceed the context window")
        super().__init__(encoder, image_size, event_options, adapter_channels, activation_checkpointing)
        self.temporal_options = options
        dim = options["temporal_dim"]
        self.temporal_adapter = EventPatchAdapter(
            in_channels=2, input_size=self.event_adapter.input_size,
            channels=options["temporal_adapter_channels"],
        )
        self.temporal_adapter.projection = nn.Conv2d(options["temporal_adapter_channels"][-1], dim, 1)
        self.time_embedding = nn.Sequential(nn.Linear(9, dim), nn.GELU(), nn.Linear(dim, dim))
        self.scale_embedding = nn.Parameter(torch.randn(2, dim) * 0.02)
        times, scales = [], []
        for index, scale in enumerate(("local", "context")):
            bins, window = options[f"{scale}_bins"], options[f"{scale}_window_us"]
            times.append((torch.arange(bins, dtype=torch.float32) + 0.5) * window / bins - window / 2)
            scales.append(torch.full((bins,), index, dtype=torch.long))
        self.register_buffer("relative_time_us", torch.cat(times), persistent=False)
        self.register_buffer("scale_indices", torch.cat(scales), persistent=False)
        self.temporal_blocks = nn.ModuleList(
            TemporalAttentionBlock(dim, options["temporal_heads"], options["attention_site_chunk"])
            for _ in range(options["temporal_depth"])
        )
        self.target_fusion = TargetTimeDeformableAttention(
            self.feature_dim, dim, options["deformable_heads"], options["deformable_points"],
            self.grid_size, options["max_offset_patches"], options["time_slice_chunk"],
        )
        self.architecture["temporal_options"] = deepcopy(options)

    @classmethod
    def from_architecture(cls, architecture, *, activation_checkpointing=False):
        expected = {"model", "image_size", "feature_space", "feature_dim", "backbone", "event_adapter", "temporal_options"}
        adapter_fields = {"in_channels", "input_size", "channels", "strides", "kernels", "paddings", "normalization"}
        if (not isinstance(architecture, Mapping) or set(architecture) != expected
                or architecture["model"] != cls.model_name or architecture["feature_space"] != cls.feature_space
                or architecture["feature_dim"] != cls.feature_dim or architecture["backbone"] != BACKBONE
                or not isinstance(architecture["event_adapter"], Mapping)
                or set(architecture["event_adapter"]) != adapter_fields
                or not isinstance(architecture["temporal_options"], Mapping)
                or set(architecture["temporal_options"]) != set(DEFAULT_TEMPORAL_OPTIONS)):
            raise ValueError("Incompatible temporal DINOv2 event teacher architecture")
        adapter = architecture["event_adapter"]
        if (adapter["strides"] != list(EventPatchAdapter.strides)
                or adapter["kernels"] != list(EventPatchAdapter.kernels)
                or adapter["paddings"] != list(EventPatchAdapter.paddings)
                or adapter["normalization"] != "groupnorm"):
            raise ValueError("Incompatible temporal event adapter geometry")
        return cls(
            image_size=architecture["image_size"],
            event_options={key: adapter[key] for key in ("in_channels", "input_size")},
            adapter_channels=adapter["channels"], temporal_options=architecture["temporal_options"],
            activation_checkpointing=activation_checkpointing,
        )

    def _encode_temporal(self, temporal_events):
        streams = []
        for scale in ("local", "context"):
            events = temporal_events[scale]
            batch, time = events.shape[:2]
            # Chunk the flattened sample/time axis. GroupNorm never mixes bins
            # or examples, so changing chunk size preserves model semantics.
            slices = events.reshape(batch * time, *events.shape[2:])
            encoded = []
            for part in slices.split(self.temporal_options["time_slice_chunk"]):
                if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                    features = checkpoint(self.temporal_adapter, part, use_reentrant=False)
                else:
                    features = self.temporal_adapter(part)
                encoded.append(features)
            streams.append(torch.cat(encoded).reshape(batch, time, -1, self.temporal_options["temporal_dim"]))
        features = torch.cat(streams, dim=1)
        # Fixed physical unit (100 ms), shared between scales: equal real times
        # have equal time codes regardless of the window/bin count.
        relative = self.relative_time_us / 100000.0
        frequencies = relative.new_tensor([1, 2, 4, 8])
        angles = relative[:, None] * frequencies[None] * pi
        time_code = torch.cat((relative[:, None], angles.sin(), angles.cos()), dim=-1)
        embeddings = self.time_embedding(time_code) + self.scale_embedding[self.scale_indices]
        features = features + embeddings.to(features.dtype)[None, :, None]
        for block in self.temporal_blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                features = checkpoint(block, features, use_reentrant=False)
            else:
                features = block(features)
        return features

    def forward(self, centered_events: Tensor, temporal_events=None) -> Tensor:
        expected = (self.event_adapter.in_channels, *self.event_adapter.input_size)
        if (centered_events.ndim != 4 or tuple(centered_events.shape[1:]) != expected
                or centered_events.shape[0] < 1 or not centered_events.is_floating_point()):
            raise ValueError(f"Centered events must be floating-point [B,{','.join(map(str, expected))}] with B > 0")
        if not isinstance(temporal_events, Mapping) or set(temporal_events) != {"local", "context"}:
            raise ValueError("Temporal teacher requires local and context event tensors")
        for scale in ("local", "context"):
            events = temporal_events[scale]
            shape = (len(centered_events), self.temporal_options[f"{scale}_bins"], 2, *self.event_adapter.input_size)
            if (not isinstance(events, Tensor) or tuple(events.shape) != shape
                    or not events.is_floating_point() or events.device != centered_events.device):
                raise ValueError(f"Temporal {scale} events must be floating-point {shape} on the centered-event device")
        queries = self.event_adapter(centered_events)
        memory = self._encode_temporal(temporal_events)
        tokens = self.target_fusion(queries, memory, self.activation_checkpointing)
        batch = len(centered_events)
        tokens = torch.cat((self.backbone.cls_token.expand(batch, -1, -1), tokens), dim=1)
        tokens = tokens + self.backbone.interpolate_pos_encoding(tokens, *self.image_size)
        tokens = torch.cat((tokens[:, :1], self.backbone.register_tokens.expand(batch, -1, -1), tokens[:, 1:]), dim=1)
        for block in self.backbone.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, use_reentrant=False)
            else:
                tokens = block(tokens)
        features = self.backbone.norm(tokens)[:, 1 + self.backbone.num_register_tokens:]
        if features.shape != (batch, self.grid_size[0] * self.grid_size[1], self.feature_dim):
            raise RuntimeError("Temporal DINO teacher returned incompatible patch features")
        return features
