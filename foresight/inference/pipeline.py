"""Assemble a trained predictor and one shared frozen detection head."""

from contextlib import nullcontext

import torch
from torch import nn

from ..models.checkpoints import load_predictor, load_shared_detector
from ..models.forecaster import DINOWorldForecaster
from ..models.detection import postprocess
from ..timing import ForecastTiming


class ForecastDetector(nn.Module):
    def __init__(self, forecaster, detector, *, timing):
        super().__init__()
        self.forecaster, self.detector = forecaster, detector
        self.timing = timing

    def _encode_history(self, history_rgb):
        b, t = history_rgb.shape[:2]
        return self.forecaster.encode_latents(history_rgb.flatten(0, 1)).reshape(
            b, t, -1, self.forecaster.feature_dim)

    def _event_kwargs(self, history_events, *, event_off=False):
        if getattr(self.forecaster, "event_encoder", None) is not None:
            if history_events is None and not event_off:
                raise ValueError("Event-RGB inference requires history_events")
            return dict(event_context=None if event_off else self.forecaster.encode_events(history_events),
                        event_grid_size=self.forecaster.event_encoder.output_grid, event_off=event_off)
        if history_events is not None:
            raise ValueError("RGB baseline cannot consume events")
        return {}

    def rollout_features(self, history_rgb, history_events=None, *, horizon_steps=4):
        """Return [B,H,N,D] predictions from a single encoding of the observed history."""
        history = self._encode_history(history_rgb)
        return self.forecaster.predictor.rollout(
            history, **self.timing.forecast_kwargs(horizon_steps), **self._event_kwargs(history_events))

    def direct_features(self, history_rgb, history_events=None, *, horizon_steps=4, last_only=False, event_off=False):
        """Query one fixed history for steps 1..H, or only H as [B,1,N,D]."""
        times = self.timing.direct_kwargs(horizon_steps)
        if last_only:
            times = dict(times, query_times=times["query_times"][-1:],
                         observation_times=times["observation_times"][-1:])
        history = self._encode_history(history_rgb)
        return self.forecaster.predictor.predict_at(
            history, **times, **self._event_kwargs(history_events, event_off=event_off))

    def features(self, history_rgb, history_events=None, *, horizon_steps=1, event_off=False, persistence=False,
                 direct=False):
        if direct:
            if persistence:
                raise ValueError("Direct prediction cannot be combined with persistence")
            return self.direct_features(history_rgb, history_events, horizon_steps=horizon_steps,
                                        last_only=True, event_off=event_off)[:, 0]
        history = self._encode_history(history_rgb)
        if persistence:
            return history[:, -1]
        kwargs = self.timing.forecast_kwargs(horizon_steps)
        kwargs.update(self._event_kwargs(history_events, event_off=event_off))
        if horizon_steps == 1:
            return self.forecaster.predictor(history, **kwargs)
        return self.forecaster.predictor.rollout(history, **kwargs)[:, -1]

    def forward(self, history_rgb, history_events=None, **kwargs):
        return self.detector(self.features(history_rgb, history_events, **kwargs))

    def predict(self, history_rgb, history_events=None, **kwargs):
        return postprocess(self(history_rgb, history_events, **kwargs))


def load_pipeline(config, checkpoint=None, *, persistence=False):
    """A shared-head checkpoint never supplies random predictor weights for inference."""
    model, data = config["model"], config["data"]
    timing = ForecastTiming.from_config(config)
    checkpoint = checkpoint or model.get("detector_checkpoint")
    if not checkpoint:
        raise ValueError("Inference requires a trained shared Detector checkpoint")
    if not persistence and not model.get("predictor_checkpoint"):
        raise ValueError("Forecasting requires a trained model.predictor_checkpoint")
    forecaster = DINOWorldForecaster(
        model["encoder_checkpoint"], image_size=data["image_size"],
        history_length=data.get("context_frames", 4),
        encoder_chunk_size=config["runtime"]["encoder_chunk_size"],
        predictor_options=model.get("predictor", {}), event_options=model.get("event", {}))
    detector = load_shared_detector(checkpoint, forecaster)
    if not persistence:
        load_predictor(forecaster.predictor, model["predictor_checkpoint"], forecaster=forecaster)
    return ForecastDetector(forecaster, detector, timing=timing).eval().requires_grad_(False)


def setup_cuda(config):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; expose GPUs through CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(config["runtime"]["cpu_threads"])
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda", 0)


def inference_context(config):
    if config["runtime"]["precision"] == "bf16-mixed":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()
