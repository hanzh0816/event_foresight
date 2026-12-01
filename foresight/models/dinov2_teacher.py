"""Pretrained DINOv2 transformer with a trainable event-token adapter."""

from collections.abc import Mapping
from copy import deepcopy
from math import gcd

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .encoder import BACKBONE, DINOFeatureEncoder
from ..vendor.dinov2.models.vision_transformer import vit_base


class EventPatchAdapter(nn.Module):
    """Map every polarity/time bin to tokens centered on stride-16 grid cells.

    Overlapping even kernels give receptive-field centers 7.5, 23.5, ... in
    event pixel coordinates, matching the normalized DINO patch cell centers.
    GroupNorm keeps normalization independent of other batch elements.
    """

    strides = (4, 2, 2)
    kernels = (8, 4, 4)
    paddings = (2, 1, 1)

    def __init__(self, in_channels=20, input_size=(512, 1024), channels=(64, 128, 256)):
        super().__init__()
        if type(in_channels) is not int or in_channels <= 0:
            raise ValueError("Event adapter in_channels must be a positive integer")
        if (not isinstance(input_size, (list, tuple)) or len(input_size) != 2
                or any(type(x) is not int or x <= 0 or x % 16 for x in input_size)):
            raise ValueError("Event adapter input_size must contain two positive multiples of 16")
        if (not isinstance(channels, (list, tuple)) or len(channels) != 3
                or any(type(x) is not int or x <= 0 for x in channels)):
            raise ValueError("adapter_channels must contain three positive integers")
        self.in_channels = in_channels
        self.input_size = tuple(input_size)
        self.output_grid = tuple(x // 16 for x in input_size)
        stages = []
        previous = in_channels
        for width, stride, kernel, padding in zip(
            channels, self.strides, self.kernels, self.paddings, strict=True,
        ):
            stages.append(nn.Sequential(
                nn.Conv2d(previous, width, kernel, stride=stride, padding=padding, bias=False),
                nn.GroupNorm(gcd(width, 8), width),
                nn.GELU(),
            ))
            previous = width
        self.stages = nn.Sequential(*stages)
        self.projection = nn.Conv2d(previous, DINOFeatureEncoder.feature_dim, 1)
        self.architecture = dict(
            in_channels=in_channels, input_size=list(input_size), channels=list(channels),
            strides=list(self.strides), kernels=list(self.kernels), paddings=list(self.paddings),
            normalization="groupnorm",
        )

    def forward(self, events: Tensor) -> Tensor:
        features = self.projection(self.stages(events))
        return features.flatten(2).transpose(1, 2)


class DINOv2EventTeacher(nn.Module):
    """Fine-tune a separate DINOv2 copy on centered-window event reconstruction.

    A stride-16 convolutional adapter replaces the RGB patch embedding. The
    copied positional, CLS and register tokens, all twelve transformer blocks,
    and final LayerNorm retain their pretrained initialization. The RGB target
    encoder is never registered as a child or shared with this trainable model.
    """

    feature_space = DINOFeatureEncoder.feature_space
    feature_dim = DINOFeatureEncoder.feature_dim
    patch_size = DINOFeatureEncoder.patch_size
    model_name = "dinov2-event-teacher-v3"

    def __init__(
        self, encoder=None, image_size=(448, 896), event_options=None,
        adapter_channels=(64, 128, 256), activation_checkpointing=False,
    ):
        super().__init__()
        if (not isinstance(image_size, (list, tuple)) or len(image_size) != 2
                or any(type(x) is not int or x <= 0 or x % self.patch_size for x in image_size)):
            raise ValueError("image_size must contain two positive multiples of 14")
        if type(activation_checkpointing) is not bool:
            raise ValueError("activation_checkpointing must be bool")
        self.image_size = tuple(image_size)
        self.grid_size = tuple(x // self.patch_size for x in image_size)
        self.activation_checkpointing = activation_checkpointing
        options = deepcopy(dict(event_options or {}))
        if options.pop("enabled", True) is not True:
            raise ValueError("Event-to-DINO teacher requires event.enabled=True")
        if options.pop("feature_dim", self.feature_dim) != self.feature_dim:
            raise ValueError("Teacher output must use the 768-dimensional DINO feature space")
        if options.pop("output_stride", 16) != 16:
            raise ValueError("DINO event adapter requires output_stride=16")
        self.event_adapter = EventPatchAdapter(channels=adapter_channels, **options)
        if self.event_adapter.output_grid != self.grid_size:
            raise ValueError("Teacher event adapter output grid must exactly match the DINO patch grid")
        if encoder is not None:
            if (encoder.feature_space != self.feature_space or encoder.feature_dim != self.feature_dim
                    or tuple(encoder.image_size) != self.image_size):
                raise ValueError("Pretrained encoder must match the teacher DINO feature space and image_size")
            self.backbone = deepcopy(encoder.backbone)
        else:
            # Used when reconstructing a full teacher checkpoint: no external
            # encoder asset is necessary, and load_state_dict remains strict.
            self.backbone = vit_base(**BACKBONE)
        if (self.backbone.embed_dim != self.feature_dim or self.backbone.patch_size != self.patch_size
                or self.backbone.num_register_tokens != 4 or len(self.backbone.blocks) != 12
                or self.backbone.chunked_blocks):
            raise ValueError("Teacher requires the unchunked DINOv2 ViT-B/14-reg4 backbone")
        # These RGB-only parameters never participate in event forwarding. Drop
        # them before enabling gradients to avoid unused parameters under DDP.
        del self.backbone.patch_embed
        del self.backbone.mask_token
        del self.backbone.head
        self.backbone.requires_grad_(True)
        self.backbone.train(self.training)
        self.architecture = dict(
            model=self.model_name, image_size=list(self.image_size), feature_space=self.feature_space,
            feature_dim=self.feature_dim, backbone=deepcopy(BACKBONE),
            event_adapter=deepcopy(self.event_adapter.architecture),
        )

    @property
    def event_encoder(self):
        """Expose the existing evaluation geometry interface without duplicating state."""
        return self.event_adapter

    @classmethod
    def from_architecture(cls, architecture, *, activation_checkpointing=False):
        expected = {"model", "image_size", "feature_space", "feature_dim", "backbone", "event_adapter"}
        adapter_fields = {"in_channels", "input_size", "channels", "strides", "kernels", "paddings", "normalization"}
        if (not isinstance(architecture, Mapping) or set(architecture) != expected
                or architecture["model"] != cls.model_name
                or architecture["feature_space"] != cls.feature_space
                or architecture["feature_dim"] != cls.feature_dim
                or architecture["backbone"] != BACKBONE
                or not isinstance(architecture["event_adapter"], Mapping)
                or set(architecture["event_adapter"]) != adapter_fields
                or architecture["event_adapter"]["strides"] != list(EventPatchAdapter.strides)
                or architecture["event_adapter"]["kernels"] != list(EventPatchAdapter.kernels)
                or architecture["event_adapter"]["paddings"] != list(EventPatchAdapter.paddings)
                or architecture["event_adapter"]["normalization"] != "groupnorm"):
            raise ValueError("Incompatible DINOv2 event teacher architecture")
        adapter = architecture["event_adapter"]
        return cls(
            image_size=architecture["image_size"],
            event_options={key: adapter[key] for key in ("in_channels", "input_size")},
            adapter_channels=adapter["channels"], activation_checkpointing=activation_checkpointing,
        )

    def forward(self, events: Tensor) -> Tensor:
        expected = (self.event_adapter.in_channels, *self.event_adapter.input_size)
        if events.ndim != 4 or tuple(events.shape[1:]) != expected or events.shape[0] < 1:
            raise ValueError(f"Teacher events must have shape [B,{','.join(map(str, expected))}] with B > 0")
        if not events.is_floating_point():
            raise ValueError("Teacher event voxels must be floating-point tensors")
        tokens = self.event_adapter(events)
        count = self.grid_size[0] * self.grid_size[1]
        if tokens.shape != (events.shape[0], count, self.feature_dim):
            raise RuntimeError("Event adapter returned an incompatible DINO token grid")
        # Follow DINOv2's token preparation order exactly: CLS, positional
        # encoding, then registers (which do not carry patch positions).
        tokens = torch.cat((self.backbone.cls_token.expand(events.shape[0], -1, -1), tokens), dim=1)
        tokens = tokens + self.backbone.interpolate_pos_encoding(tokens, *self.image_size)
        tokens = torch.cat((tokens[:, :1], self.backbone.register_tokens.expand(events.shape[0], -1, -1),
                            tokens[:, 1:]), dim=1)
        for block in self.backbone.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, use_reentrant=False)
            else:
                tokens = block(tokens)
        features = self.backbone.norm(tokens)[:, 1 + self.backbone.num_register_tokens:]
        if features.shape != (events.shape[0], count, self.feature_dim):
            raise RuntimeError("DINO teacher returned incompatible patch features")
        return features
