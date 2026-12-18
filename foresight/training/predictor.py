"""Predictor training with shifted next-frame or fixed-cutoff direct supervision."""

from copy import deepcopy
import math

import torch
from torch import distributed as dist
from torch.nn import functional as F

from .base import _ForecastTask, _detection_report, _distributed
from .monitoring import log_training_losses
from ..data.rollout import HORIZONS
from ..timing import ForecastTiming


class PredictorTask(_ForecastTask):
    """Train absolute DINO predictions from observed RGB and optional Event features."""

    stage = "predictor"

    def __init__(self, config, *, forecaster=None):
        supervision = config.get("supervision", "next_frame")
        if supervision not in ("direct", "next_frame"):
            raise ValueError("supervision must be direct or next_frame")
        if supervision == "direct":
            if config["data"].get("context_frames", 4) != 4:
                raise ValueError("Direct training requires four observed frames")
            if config["optimization"].get("align_weight", 0):
                raise ValueError("Direct training requires align_weight to be zero")
        super().__init__(config, forecaster=forecaster)
        self.direct = supervision == "direct"
        self.horizons = HORIZONS if self.direct else (1,)
        if self.direct:
            self.input_spec.update(supervision="direct", prediction_ms=[50*h for h in HORIZONS])
        self.timing = ForecastTiming.from_config(config)
        self.forecaster.requires_grad_(False)
        self.forecaster.predictor.requires_grad_(True)
        if getattr(self.forecaster, "event_encoder", None) is not None:
            self.forecaster.event_encoder.requires_grad_(True)
        self.detector = None
        if config.get("resume_detector_checkpoint"):
            from ..models.checkpoints import component_state, read_checkpoint
            from ..models.detection.detector import FutureDetector
            saved = read_checkpoint(config["resume_detector_checkpoint"])
            self.detector = FutureDetector(**saved["detector_architecture"])
            self.detector.load_state_dict(component_state(saved, "detector."), strict=True)
            self.detector.eval().requires_grad_(False)
        elif config["model"].get("detector_checkpoint"):
            from ..models.checkpoints import load_shared_detector
            self.detector = load_shared_detector(config["model"]["detector_checkpoint"], self.forecaster)
        options = self.config["optimization"]
        self.predictor_dropout = options.get("predictor_dropout", True)
        self.smooth_l1_beta = options.setdefault("smooth_l1_beta", 0.1)
        if not math.isfinite(self.smooth_l1_beta) or self.smooth_l1_beta <= 0:
            raise ValueError("smooth_l1_beta must be finite and positive")
        self.change_weight = options.get("change_weight", 0.0)
        if not math.isfinite(self.change_weight) or self.change_weight < 0:
            raise ValueError("change_weight must be finite and nonnegative")
        if self.change_weight and not self.direct:
            raise ValueError("change_weight requires direct supervision from a single observation cutoff")
        if hasattr(self.forecaster.predictor, "activation_checkpointing"):
            self.forecaster.predictor.activation_checkpointing = options.get("activation_checkpointing", True)
        self.align_weight = options.get("align_weight", 0.0 if self.direct else 0.1)
        self.align_cosine_weight = options.get("align_cosine_weight", 0.2)
        if any(not math.isfinite(x) or x < 0 for x in (self.align_weight, self.align_cosine_weight)):
            raise ValueError("Alignment weights must be finite and nonnegative")
        self.event_future_weight = options.get("event_future_weight", 0.0)
        self.event_focal_gamma = options.get("event_focal_gamma", 2.0)
        if any(not math.isfinite(x) or x < 0 for x in (self.event_future_weight, self.event_focal_gamma)):
            raise ValueError("Event loss weight and focal gamma must be finite and nonnegative")
        self.event_decoder = None
        initializer = config["model"].get("event_checkpoint")
        if initializer or self.event_future_weight:
            encoder = getattr(self.forecaster, "event_encoder", None)
            if not self.direct or encoder is None or options.get("rgb_finetune"):
                raise ValueError("Event SSL requires Direct training with an Event encoder and a fresh predictor")
            if self.event_future_weight:
                from ..models.event_decoder import EventFutureDecoder
                # Do not change data-loader seeds when adding a pretrained decoder.
                with torch.random.fork_rng(devices=[]):
                    self.event_decoder = EventFutureDecoder(
                        feature_dim=encoder.feature_dim, grid_size=encoder.output_grid,
                        bins=config["data"].get("event_bins", 10), **config["model"]["event_decoder"])
            if initializer:
                from ..models.checkpoints import load_event_initializer
                load_event_initializer(encoder, initializer, events=self.input_spec["events"],
                                       decoder=self.event_decoder)
        self.train()
        self.validation_totals = None

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        if self.detector is not None:
            checkpoint["detector_architecture"] = deepcopy(self.detector.architecture)
        if self.event_decoder is not None:
            checkpoint["event_decoder_architecture"] = deepcopy(self.event_decoder.architecture)

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        expected = self.detector.architecture if self.detector is not None else None
        if checkpoint.get("detector_architecture") != expected:
            raise ValueError("Frozen validation head differs from the resume checkpoint")
        decoder = self.event_decoder.architecture if self.event_decoder is not None else None
        if checkpoint.get("event_decoder_architecture") != decoder:
            raise ValueError("Event decoder differs from the resume checkpoint")

    def train(self, mode=True):
        super().train(mode)
        self.forecaster.encoder.eval()
        self.forecaster.predictor.train(mode and self.predictor_dropout)
        if getattr(self.forecaster, "event_encoder", None) is not None:
            self.forecaster.event_encoder.train(mode)
        if getattr(self, "detector", None) is not None:
            self.detector.eval()
        return self

    def _encode_history(self, history_rgb):
        """Encode a stack of real frames without gradients (history or targets)."""
        batch, frames = history_rgb.shape[:2]
        with torch.no_grad():
            history = self.forecaster.encode_latents(history_rgb.flatten(0, 1))
        return history.reshape(batch, frames, *history.shape[1:])

    def _predict(self, history, events=None):
        predictor = self.forecaster.predictor
        if self.direct:
            predict = predictor.predict_at
            kwargs = self.timing.direct_kwargs(len(HORIZONS))
        else:
            predict = predictor.predict_sequence
            kwargs = self.timing.sequence_kwargs()
        if getattr(self.forecaster, "event_encoder", None) is None:
            if events is not None:
                raise ValueError("RGB baseline cannot consume events")
            return predict(history, **kwargs), None
        if events is None:
            raise ValueError("Event-RGB prediction requires history_events")
        encoded = self.forecaster.encode_events(events)
        predicted = predict(
            history, **kwargs, event_context=encoded,
            event_grid_size=self.forecaster.event_encoder.output_grid)
        return predicted, encoded

    def forward(self, history_rgb, history_events=None):
        return self._predict(self._encode_history(history_rgb), history_events)[0]

    def feature_outputs(self, batch):
        from .losses import event_alignment_loss, event_future_loss
        if "future_rgb_target" not in batch:
            raise ValueError("Predictor training requires a separate future_rgb_target")
        history = self._encode_history(batch["history_rgb"])
        future = batch["future_rgb_target"]
        if self.direct:
            if future.ndim != 5 or future.shape[1] != len(HORIZONS):
                raise ValueError("Direct targets must be four future RGB frames [B,4,C,H,W]")
            target = self._encode_history(future)
        else:
            with torch.no_grad():
                target = torch.cat((history[:, 1:], self.forecaster.encode_latents(future)[:, None]), dim=1)
        prediction, event_features = self._predict(history, batch.get("history_events"))
        if prediction.shape != target.shape:
            raise ValueError("Predicted and target latent shapes differ")
        if self.direct:
            # Each query sees the same history. No predictions or targets are fed back.
            per_h = F.smooth_l1_loss(prediction.float(), target.float(), beta=self.smooth_l1_beta,
                                      reduction="none").mean((0, 2, 3))
            loss = per_h.mean()
            losses = {f"h{50*h}": value for h, value in zip(HORIZONS, per_h.unbind())}
            losses["prediction"] = loss
            if self.change_weight:
                # Three adjacent future pairs only. Gradients reach both ends of each pair.
                change = F.smooth_l1_loss(prediction.float().diff(dim=1), target.float().diff(dim=1),
                                          beta=self.smooth_l1_beta)
                losses["change"] = change
                loss = loss + self.change_weight * change
            if self.event_decoder is not None:
                # Decode the same causal RVT states used by all four RGB queries.
                event_loss = event_future_loss(self.event_decoder(event_features),
                                               batch["future_event_target"], gamma=self.event_focal_gamma)
                losses["event_future"] = event_loss
                loss = loss + self.event_future_weight * event_loss
            losses["total"] = loss
            return losses, prediction, target
        pred_loss = F.smooth_l1_loss(prediction.float(), target.float(), beta=self.smooth_l1_beta)
        align = pred_loss.new_zeros(())
        if event_features is not None and self.align_weight:
            if "event_activity" not in batch:
                raise ValueError("Event alignment requires event_activity from raw counts")
            event_grid = self.forecaster.event_encoder.output_grid
            aligned = event_features
            if tuple(event_grid) != tuple(self.forecaster.grid_size):
                b, t, _, d = aligned.shape
                aligned = F.interpolate(aligned.reshape(b*t, *event_grid, d).permute(0,3,1,2),
                                        size=self.forecaster.grid_size, mode="bilinear", align_corners=False)
                aligned = aligned.permute(0,2,3,1).reshape(b,t,-1,d)
            align = event_alignment_loss(aligned, history, batch["event_activity"],
                                         beta=self.smooth_l1_beta, cosine_weight=self.align_cosine_weight)
        losses = dict(prediction=pred_loss, alignment=align, total=pred_loss+self.align_weight*align)
        return losses, prediction, target

    def feature_loss(self, batch):
        return self.feature_outputs(batch)[0]["total"]

    def training_step(self, batch, batch_idx):
        losses, _, _ = self.feature_outputs(batch)
        batch_size = len(batch["history_rgb"])
        log_training_losses(self, {f"train_{key}_loss": value for key, value in losses.items()},
                            batch_size=batch_size, progress_metric="train_total_loss")
        return self._training_loss(losses["total"], batch_size)

    def on_validation_epoch_start(self):
        self.loss_keys = (["prediction", "total"] + [f"h{50*h}" for h in self.horizons]
                          if self.direct else ["prediction", "alignment", "total"])
        if self.event_decoder is not None:
            self.loss_keys.append("event_future")
        if self.change_weight:
            self.loss_keys.append("change")
        self.validation_totals = torch.zeros(len(self.loss_keys) + 1, device=self.device, dtype=torch.float64)
        self.region_totals = torch.zeros(len(self.horizons), 3, 3, device=self.device, dtype=torch.float64)
        self.validation_predictions = {h: [] for h in self.horizons}

    def validation_step(self, batch, batch_idx):
        from ..evaluation.latent import latent_region_totals
        from ..models.detection.detector import postprocess
        if "val" in self.datasets and self.global_rank >= len(self.datasets["val"]):
            return
        losses, prediction, target = self.feature_outputs(batch)
        if not torch.isfinite(losses["total"]):
            raise FloatingPointError("Non-finite validation feature loss")
        batch_size = len(batch["history_rgb"])
        self.validation_totals[:-1] += torch.stack([losses[k].detach() for k in self.loss_keys]).double() * batch_size
        self.validation_totals[-1] += batch_size
        for i, h in enumerate(self.horizons):
            # The shifted recipe evaluates only its final query at +50 ms.
            j = i if self.direct else -1
            if "targets" in batch:
                boxes = batch["targets"][i] if self.direct else batch["targets"]
                totals = latent_region_totals(prediction[:, j], target[:, j], boxes, self.forecaster.grid_size)
                self.region_totals[i] += torch.stack(list(totals.values()))
            if self.detector is not None:
                detections = postprocess(self.detector(prediction[:, j]))
                for pred, meta in zip(detections, batch["meta"], strict=True):
                    self.validation_predictions[h].append(dict(
                        sample_id=meta["sample_id"], target_id=meta["target_ids"][i] if self.direct else meta["target_id"],
                        boxes=pred["boxes"].float().cpu().numpy(), class_ids=pred["labels"].cpu().numpy(),
                        scores=pred["scores"].float().cpu().numpy()))

    def on_validation_epoch_end(self):
        if _distributed():
            dist.all_reduce(self.validation_totals)
            dist.all_reduce(self.region_totals)
        *values, count = self.validation_totals.tolist()
        if count <= 0:
            raise RuntimeError("No validation samples were evaluated")
        metrics = {f"{key}_loss": value/count for key, value in zip(self.loss_keys, values)}
        metadata = dict(num_samples=int(count), stage=self.stage, input_spec=self.input_spec,
                        supervision="direct" if self.direct else "all_shifted_next_frames",
                        smooth_l1_beta=self.smooth_l1_beta, align_weight=self.align_weight)
        if self.event_decoder is not None:
            metadata.update(event_future_weight=self.event_future_weight, event_focal_gamma=self.event_focal_gamma)
        if self.change_weight:
            metadata["change_weight"] = self.change_weight
        if getattr(self.forecaster.predictor, "event_guided_keys", False):
            metadata["event_key_alpha"] = [block.event_key_alpha.detach().item()
                                           for block in self.forecaster.predictor.blocks
                                           if block.event_key_alpha is not None]
        self.last_report = {"metrics": metrics, "metadata": metadata}

        horizons = {}
        for h, regions in zip(self.horizons, self.region_totals.tolist()):
            report = {"metrics": {}, "metadata": {"prediction_ms": 50*h, "num_samples": int(count)}}
            if self.detector is not None:
                # Gather predictions before COCO scoring, separately for each target inventory.
                report = _detection_report(self, self.validation_predictions.pop(h), horizon=h if self.direct else None)
            step = report["metrics"]
            for name, (l1, cosine, patches) in zip(("all", "foreground", "background"), regions):
                if patches:
                    step[f"{name}_l1"] = l1 / patches
                    step[f"{name}_cosine"] = cosine / patches
            if self.direct:
                step["prediction_loss"] = metrics.pop(f"h{50*h}_loss")
                horizons[str(h)] = report
            else:
                metrics.update(step)
                if self.detector is not None:
                    self.last_report["per_class"] = report["per_class"]
                    metadata["detection"] = report["metadata"]

        if self.direct:
            self.last_report["horizons"] = horizons
            # Equal weight per horizon, including val_AP used for best.ckpt.
            if self.detector is not None:
                metrics["AP"] = sum(r["metrics"]["AP"] for r in horizons.values()) / len(self.horizons)
            for key in ("all_l1", "foreground_l1", "background_l1", "all_cosine",
                        "foreground_cosine", "background_cosine"):
                observed = [r["metrics"][key] for r in horizons.values() if r["metrics"].get(key) is not None]
                if observed:
                    metrics[key] = sum(observed) / len(observed)
        self._log_validation_report()
        self.last_validation_step = int(self.global_step)
