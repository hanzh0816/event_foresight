"""Independent centered-window Event-to-DINO alignment teacher for v3."""

from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .encoder import DINOFeatureEncoder
from .rvt import RVTEventEncoder


class EventDINOTeacher(nn.Module):
    """Map one local event window to the corresponding DINO patch features.

    The data loader supplies a fixed 50 ms window centered on the target RGB
    timestamp. RGB is used only by the separate frozen supervision encoder;
    this network has neither RGB inputs nor persistent recurrent state. RVT's
    spatial stages and FPN supply the alignment capacity without a forecasting
    predictor or an additional feature normalization outside the RVT head.

    Defaults map [B,20,512,1024] event voxels to [B,2048,768] tokens, matching
    the last DINOv2 ViT-B/14-reg layer for a 448 x 896 RGB image. Execution-only
    activation checkpointing is excluded from the structural checkpoint metadata.
    """

    feature_space = DINOFeatureEncoder.feature_space
    feature_dim = DINOFeatureEncoder.feature_dim
    patch_size = DINOFeatureEncoder.patch_size

    def __init__(
        self, image_size=(448, 896), event_options=None, activation_checkpointing=False,
    ):
        super().__init__()
        if (len(image_size) != 2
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
        if options.get("output_stride", 16) != 16:
            raise ValueError("Event-to-DINO teacher requires the full-resolution RVT FPN (output_stride=16)")
        self.event_encoder = RVTEventEncoder(feature_dim=self.feature_dim, **options)
        if self.event_encoder.output_grid != self.grid_size:
            raise ValueError("Teacher RVT output grid must exactly match the DINO patch grid")
        self.architecture = dict(
            model="event-dino-teacher-v3", image_size=list(self.image_size),
            feature_space=self.feature_space, feature_dim=self.feature_dim,
            event_encoder=deepcopy(self.event_encoder.architecture),
        )

    @classmethod
    def from_architecture(cls, architecture, *, activation_checkpointing=False):
        """Rebuild the teacher before loading its tensor state_dict strictly."""
        if architecture.get("model") == "temporal-dinov2-event-teacher-v3":
            from .temporal_teacher import TemporalDINOv2EventTeacher
            return TemporalDINOv2EventTeacher.from_architecture(
                architecture, activation_checkpointing=activation_checkpointing,
            )
        if architecture.get("model") == "dinov2-event-teacher-v3":
            from .dinov2_teacher import DINOv2EventTeacher
            return DINOv2EventTeacher.from_architecture(
                architecture, activation_checkpointing=activation_checkpointing,
            )
        if (set(architecture) != {"model", "image_size", "feature_space", "feature_dim", "event_encoder"}
                or architecture["model"] != "event-dino-teacher-v3"
                or architecture["feature_space"] != cls.feature_space
                or architecture["feature_dim"] != cls.feature_dim):
            raise ValueError("Incompatible Event-to-DINO teacher architecture")
        return cls(
            image_size=architecture["image_size"], event_options=architecture["event_encoder"],
            activation_checkpointing=activation_checkpointing,
        )

    def forward(self, events: Tensor) -> Tensor:
        """Encode one independent window per sample; recurrent state starts at zero."""
        expected = (self.event_encoder.in_channels, *self.event_encoder.input_size)
        if events.ndim != 4 or tuple(events.shape[1:]) != expected or events.shape[0] < 1:
            raise ValueError(f"Teacher events must have shape [B,{','.join(map(str, expected))}] with B > 0")
        if not events.is_floating_point():
            raise ValueError("Teacher event voxels must be floating-point tensors")
        clip = events.unsqueeze(1)
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            features = checkpoint(self.event_encoder, clip, use_reentrant=False)
        else:
            features = self.event_encoder(clip)
        return features[:, 0]


def build_teacher(config, *, encoder):
    """Build an RVT teacher or initialize an event transformer from frozen DINO."""
    options = config["model"].get("teacher", {})
    kind = options.get("type", "rvt")
    kwargs = dict(
        image_size=config["data"]["image_size"],
        event_options=config["model"].get("event", {}),
        activation_checkpointing=config.get("optimization", {}).get("activation_checkpointing", True),
    )
    if kind == "rvt":
        return EventDINOTeacher(**kwargs)
    if kind in ("dinov2_adapter", "dinov2_temporal"):
        from .dinov2_teacher import DINOv2EventTeacher
        if encoder is None:
            raise ValueError("DINOv2 event teacher training requires a pretrained encoder")
        # Recipes can inherit RVT structural settings; only the shared event
        # input geometry applies to the transformer adapter.
        kwargs["event_options"] = {key: value for key, value in kwargs["event_options"].items()
                                   if key in ("enabled", "in_channels", "input_size", "feature_dim", "output_stride")}
        teacher_class = DINOv2EventTeacher
        if kind == "dinov2_temporal":
            from .temporal_teacher import TemporalDINOv2EventTeacher
            teacher_class = TemporalDINOv2EventTeacher
            temporal = deepcopy(options.get("temporal_options", {}))
            for window in config["data"]["temporal_event_windows"]:
                temporal[f"{window['name']}_window_us"] = window["window_us"]
                temporal[f"{window['name']}_bins"] = window["bins"]
            kwargs["temporal_options"] = temporal
        return teacher_class(
            encoder=encoder, adapter_channels=options.get("adapter_channels", (64, 128, 256)), **kwargs,
        )
    raise ValueError(f"Unsupported teacher type: {kind}")
