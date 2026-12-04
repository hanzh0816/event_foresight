"""Event-only pretraining from causal history to next-window occupancy."""

from copy import deepcopy

import torch
from torch import distributed as dist

from ..models.event_decoder import EventFutureDecoder
from .base import _ForecastTask, _distributed
from .losses import event_future_loss
from .monitoring import log_training_losses


class EventSSLTask(_ForecastTask):
    """Train RVT and a spatial decoder without RGB features or detection labels."""

    stage = "event_ssl"
    diagnostic_names = (
        "positive_focal", "negative_focal", "activity", "positive_score",
        "negative_score", "precision", "recall", "iou",
    )
    validation_names = ("event_future_loss", "total_loss") + tuple(
        f"event_{name}" for name in diagnostic_names
    )

    def __init__(self, config):
        super().__init__(config)
        self.event_decoder = EventFutureDecoder(
            feature_dim=self.event_encoder.feature_dim,
            grid_size=self.event_encoder.output_grid,
            bins=config["data"].get("event_bins", 10),
            **config["model"].get("event_decoder", {}),
        )
        self.focal_gamma = config["optimization"].get("event_focal_gamma", 2.0)
        self.validation_totals = None

    def forward(self, history_events):
        # RVT consumes only observed windows. The decoder keeps each time step
        # separate, so later inputs cannot enter an earlier prediction.
        return self.event_decoder(self.event_encoder(history_events))

    def loss_outputs(self, batch):
        return event_future_loss(
            self(batch["history_events"]), batch["future_event_target"],
            gamma=self.focal_gamma, return_metrics=True,
        )

    def training_step(self, batch, batch_idx):
        loss, diagnostics = self.loss_outputs(batch)
        batch_size = len(batch["history_events"])
        metrics = {"train_event_future_loss": loss, "train_total_loss": loss}
        metrics.update({f"train_event_{name}": diagnostics[name]
                        for name in self.diagnostic_names})
        log_training_losses(self, metrics, batch_size=batch_size,
                            progress_metric="train_total_loss")
        return self._training_loss(loss, batch_size)

    def on_validation_epoch_start(self):
        self.validation_totals = torch.zeros(
            len(self.validation_names) + 1, device=self.device, dtype=torch.float64,
        )

    def validation_step(self, batch, batch_idx):
        # ValidationSampler gives a harmless placeholder to ranks with no real
        # samples. They still join the epoch reduction but must not count it.
        if "val" in self.datasets and self.global_rank >= len(self.datasets["val"]):
            return
        loss, diagnostics = self.loss_outputs(batch)
        batch_size = len(batch["history_events"])
        values = [loss, loss] + [diagnostics[name] for name in self.diagnostic_names]
        self.validation_totals[:-1] += torch.stack(
            [value.detach().double() for value in values]
        ) * batch_size
        self.validation_totals[-1] += batch_size

    def on_validation_epoch_end(self):
        if _distributed():
            dist.all_reduce(self.validation_totals)
        count = self.validation_totals[-1].item()
        if count <= 0:
            raise RuntimeError("No validation Event windows were evaluated")
        means = (self.validation_totals[:-1] / count).tolist()
        self.last_report = {
            "metrics": dict(zip(self.validation_names, means, strict=True)),
            "metadata": {
                "num_samples": int(count), "stage": self.stage,
                "supervision": "causal_next_window_event_occupancy",
                "event_focal_gamma": self.focal_gamma,
                "aggregation": "mean over sample and predicted time; empty ratios are zero",
                "input_spec": deepcopy(self.input_spec),
            },
        }
        self._log_validation_report()
        self.last_validation_step = int(self.global_step)

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["event_decoder_architecture"] = deepcopy(self.event_decoder.architecture)

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint.get("event_decoder_architecture") != self.event_decoder.architecture:
            raise ValueError("Event decoder architecture differs from the resume checkpoint")
