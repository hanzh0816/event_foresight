"""Independent centered-event alignment to frozen, current-frame DINO features."""

from copy import deepcopy

import torch
from torch import distributed as dist
from torch.nn import functional as F

from .base import _ForecastTask, _distributed
from .monitoring import log_training_losses


def teacher_losses(prediction, target, activity, *, beta=1.0, cosine_weight=0.2,
                   active_weight=1.0):
    """Full-map regression plus a separately normalized active-region term.

    No detector labels enter this objective. Empty active regions contribute
    zero to the active term; full-map supervision remains defined.
    """
    if prediction.shape != target.shape or activity.shape != target.shape[:-1]:
        raise ValueError("Teacher needs [B,N,D] features and matching [B,N] activity")
    prediction, target = prediction.float(), target.detach().float()
    smooth = F.smooth_l1_loss(prediction, target, beta=beta, reduction="none").mean(-1)
    cosine = 1 - F.cosine_similarity(prediction, target, dim=-1)
    l1 = (prediction - target).abs().mean(-1)
    active = activity.to(smooth.dtype)

    def active_mean(value):
        return ((value * active).sum(-1) / active.sum(-1).clamp_min(1)).mean()

    error = smooth + cosine_weight * cosine
    full, masked = error.mean(), active_mean(error)
    return {"total": full + active_weight * masked, "full": full, "active": masked,
            "all_l1": l1.mean(), "active_l1": active_mean(l1),
            "all_cosine": cosine.mean(), "active_cosine": active_mean(cosine),
            "active_fraction": active.mean()}


class TeacherTask(_ForecastTask):
    stage = "teacher"

    def __init__(self, config, *, encoder=None, teacher=None):
        if config["data"].get("task") != "current_frame":
            raise ValueError("Teacher requires current-frame data")
        if any(config["model"].get(key) for key in
               ("predictor_checkpoint", "rgb_checkpoint", "detector_checkpoint")):
            raise ValueError("Teacher prealignment does not consume predictor or detector checkpoints")
        super().__init__(config, encoder=encoder)
        self.encoder.requires_grad_(False).eval()
        if teacher is None:
            from ..models.teacher import build_teacher
            teacher = build_teacher(config, encoder=self.encoder)
        self.teacher = teacher
        self.loss_options = deepcopy(config.get("teacher_loss", {}))
        self.validation_totals = None
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, centered_events, temporal_events=None):
        if self.config["model"].get("teacher", {}).get("type") == "dinov2_temporal":
            return self.teacher(centered_events, temporal_events)
        if temporal_events is not None:
            raise ValueError("Temporal event inputs require a temporal teacher")
        return self.teacher(centered_events)

    def optimizer_parameter_groups(self):
        kind = self.config["model"].get("teacher", {}).get("type", "rvt")
        if kind not in ("dinov2_adapter", "dinov2_temporal"):
            return super().optimizer_parameter_groups()
        options = self.config["optimization"]
        backbone = [p for p in self.teacher.backbone.parameters() if p.requires_grad]
        backbone_ids = {id(parameter) for parameter in backbone}
        # The temporal teacher adds time encoders, attention and query fusion
        # outside event_adapter. Every new module uses the adapter learning rate.
        adapter = ([p for p in self.teacher.parameters()
                    if p.requires_grad and id(p) not in backbone_ids]
                   if kind == "dinov2_temporal" else
                   [p for p in self.teacher.event_adapter.parameters() if p.requires_grad])
        groups = [
            {"name": "event_adapter", "lr": options["lr"], "params": adapter},
            {"name": "dino_backbone", "lr": options["backbone_lr"], "params": backbone},
        ]
        grouped_ids = [id(parameter) for group in groups for parameter in group["params"]]
        if (any(not group["params"] for group in groups)
                or len(grouped_ids) != len(set(grouped_ids))
                or set(grouped_ids) != {id(parameter) for parameter in self.trainable_parameters()}):
            raise ValueError("Teacher optimizer must include each trainable adapter/backbone parameter exactly once")
        return groups

    def _training_spec(self):
        spec = super()._training_spec()
        teacher = self.config["model"].get("teacher", {})
        if teacher.get("type", "rvt") in ("dinov2_adapter", "dinov2_temporal"):
            options = self.config["optimization"]
            spec["teacher_model"] = deepcopy(teacher)
            spec["teacher_optimization"] = {
                "lr": options["lr"], "backbone_lr": options["backbone_lr"],
                "weight_decay": options["weight_decay"],
                "betas": list(options.get("betas", (0.9, 0.95))),
                "scheduler": options.get("scheduler", "cosine"),
                "warmup_fraction": options.get("warmup_fraction", 0.05),
                "min_lr": options.get("min_lr", 1e-6),
            }
        return spec

    def feature_outputs(self, batch):
        # Finish target encoding before allocating the trainable activation graph.
        with torch.no_grad():
            target = self.encoder(batch["current_rgb"])
        prediction = self(batch["centered_events"], batch.get("temporal_events"))
        return teacher_losses(prediction, target, batch["event_activity"], **self.loss_options)

    def training_step(self, batch, batch_idx):
        losses = self.feature_outputs(batch)
        size = len(batch["current_rgb"])
        log_training_losses(self, {f"train_{key}_loss": value for key, value in losses.items()},
                            batch_size=size, progress_metric="train_total_loss")
        return self._training_loss(losses["total"], size)

    def on_validation_epoch_start(self):
        self.validation_totals = torch.zeros(9, device=self.device, dtype=torch.float64)

    def validation_step(self, batch, batch_idx):
        if "val" in self.datasets and self.global_rank >= len(self.datasets["val"]):
            return
        losses = self.feature_outputs(batch)
        values = torch.stack(list(losses.values())).detach().double()
        size = len(batch["current_rgb"])
        self.validation_totals[:-1].add_(values * size)
        self.validation_totals[-1].add_(size)

    def on_validation_epoch_end(self):
        if _distributed():
            dist.all_reduce(self.validation_totals)
        values = self.validation_totals.cpu().tolist()
        count = int(values[-1])
        if count == 0:
            raise RuntimeError("No teacher validation samples were evaluated")
        names = ("prediction_loss", "full_loss", "active_loss", "all_l1", "active_l1",
                 "all_cosine", "active_cosine", "active_fraction")
        self.last_report = {
            "metrics": {key: value / count for key, value in zip(names, values[:-1])},
            "metadata": {"stage": self.stage, "split": "val", "num_samples": count,
                         "input_spec": self.input_spec,
                         "phases": self.config["data"].get("val_phases", [0, 1, 2, 3]),
                         "feature_source": "centered_events_to_current_dino"},
        }
        self._log_validation_report()
        self.last_validation_step = int(self.global_step)

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["teacher_architecture"] = deepcopy(self.teacher.architecture)

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint.get("teacher_architecture") != self.teacher.architecture:
            raise ValueError("Teacher architecture differs from the resume checkpoint")
