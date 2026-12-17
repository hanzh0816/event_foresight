"""Event-only pretraining from causal history to future occupancy."""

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
        self.horizon_steps = config.get("event_ssl", {}).get("horizon_steps", 1)
        self.event_decoder = EventFutureDecoder(
            feature_dim=self.event_encoder.feature_dim,
            grid_size=self.event_encoder.output_grid,
            bins=config["data"].get("event_bins", 10),
            horizon_steps=self.horizon_steps,
            **config["model"].get("event_decoder", {}),
        )
        self.focal_gamma = config["optimization"].get("event_focal_gamma", 2.0)
        self.validation_totals = None

    def forward(self, history_events):
        # Only observed windows enter RVT. Direct decoding uses the final state.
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
        # The legacy recipe has one prediction horizon across all history states.
        self.validation_count = torch.zeros((), device=self.device, dtype=torch.long)
        self.validation_totals = torch.zeros(
            len(self.validation_names), self.horizon_steps, self.horizon_steps,
            device=self.device, dtype=torch.float64,
        )

    def validation_step(self, batch, batch_idx):
        # ValidationSampler gives a harmless placeholder to ranks with no real
        # samples. They still join the epoch reduction but must not count it.
        if "val" in self.datasets and self.global_rank >= len(self.datasets["val"]):
            return
        batch_size = len(batch["history_events"])
        predictions = self(batch["history_events"]).chunk(self.horizon_steps, dim=1)
        targets = batch["future_event_target"].chunk(self.horizon_steps, dim=1)
        # Score one pair at a time, without expanding the spatial tensors to H x H.
        # Rows are predictions and columns are ground truth. Only the diagonal
        # contributes to the validation loss used for checkpoint selection.
        for i, prediction in enumerate(predictions):
            for j, target in enumerate(targets):
                loss, diagnostics = event_future_loss(
                    prediction, target, gamma=self.focal_gamma, return_metrics=True,
                )
                values = [loss, loss] + [diagnostics[name] for name in self.diagnostic_names]
                self.validation_totals[:, i, j] += torch.stack(values).detach().double() * batch_size
        self.validation_count += batch_size

    def on_validation_epoch_end(self):
        if _distributed():
            dist.all_reduce(self.validation_totals)
            dist.all_reduce(self.validation_count)
        count = self.validation_count.item()
        if count <= 0:
            raise RuntimeError("No validation Event windows were evaluated")
        scores = self.validation_totals / count
        diagonal = scores.diagonal(dim1=1, dim2=2)
        means = diagonal.mean(dim=1).tolist()
        self.last_report = {
            "metrics": dict(zip(self.validation_names, means, strict=True)),
            "metadata": {
                "num_samples": int(count), "stage": self.stage,
                "supervision": ("direct_event_occupancy" if self.horizon_steps > 1
                                else "causal_next_window_event_occupancy"),
                "event_focal_gamma": self.focal_gamma,
                "aggregation": "mean over sample and predicted time; empty ratios are zero",
                "input_spec": deepcopy(self.input_spec),
            },
        }
        if self.horizon_steps > 1:
            horizons = self.input_spec["event_target"]["horizon_ms"]
            matrices = dict(zip(self.validation_names, scores.tolist(), strict=True))
            self.last_report["cross_horizon"] = {
                "prediction_ms": horizons, "target_ms": horizons,
                "focal_loss": matrices["event_future_loss"], "iou": matrices["event_iou"],
            }
            for name, matrix in matrices.items():
                if name != "total_loss":
                    for i, horizon in enumerate(horizons):
                        self.last_report["metrics"][f"{name}_{horizon}ms"] = matrix[i][i]
        self._log_validation_report()
        self.last_validation_step = int(self.global_step)

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["event_decoder_architecture"] = deepcopy(self.event_decoder.architecture)

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint.get("event_decoder_architecture") != self.event_decoder.architecture:
            raise ValueError("Event decoder architecture differs from the resume checkpoint")
