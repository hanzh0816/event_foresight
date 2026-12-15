"""Compare a shared-history rollout with the individual evaluation endpoints."""

import pytest
import torch
from torch import nn

from foresight.inference.pipeline import ForecastDetector
from foresight.models.predictor import DINOWorldPredictor
from foresight.models.rvt import RVTEventEncoder
from foresight.timing import ForecastTiming


class TinyForecaster(nn.Module):
    feature_dim = 24

    def __init__(self, with_events):
        super().__init__()
        self.rgb_calls = self.event_calls = 0
        self.encoder = nn.Conv2d(3, self.feature_dim, kernel_size=14, stride=14)
        self.event_encoder = RVTEventEncoder(
            in_channels=4, feature_dim=self.feature_dim, input_size=(32, 64),
            channels=(8, 16, 24, 32), fpn_channels=16, partition_size=(2, 2),
        ) if with_events else None
        self.predictor = DINOWorldPredictor(
            grid_size=(2, 4), feature_dim=self.feature_dim, hidden_dim=64,
            depth=2, heads=1, event_enabled=with_events,
        )

    def encode_latents(self, images):
        self.rgb_calls += 1
        return self.encoder(images).flatten(2).transpose(1, 2)

    def encode_events(self, events):
        self.event_calls += 1
        return self.event_encoder(events)


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("with_events", [False, True])
@torch.inference_mode()
def test_rollout_features_matches_each_endpoint_and_encodes_history_once(with_events):
    torch.manual_seed(73)
    forecaster = TinyForecaster(with_events)
    timing = ForecastTiming.from_config({"data": {}})
    model = ForecastDetector(forecaster, nn.Identity(), timing=timing).eval()
    rgb = torch.randn(2, 4, 3, 28, 56)
    events = torch.randn(2, 4, 4, 32, 64) if with_events else None

    rollout = model.rollout_features(rgb, events)
    assert rollout.shape == (2, 4, 8, 24)
    assert forecaster.rgb_calls == 1
    assert forecaster.event_calls == int(with_events)
    for step in range(1, 5):
        endpoint = model.features(rgb, events, horizon_steps=step)
        torch.testing.assert_close(rollout[:, step - 1], endpoint)
    torch.testing.assert_close(model.rollout_features(rgb, events, horizon_steps=1), rollout[:, :1])

    if with_events:
        with pytest.raises(ValueError, match="requires history_events"):
            model.rollout_features(rgb)
    else:
        with pytest.raises(ValueError, match="cannot consume events"):
            model.rollout_features(rgb, torch.randn(2, 4, 4, 32, 64))


@pytest.mark.parametrize("with_events", [False, True])
@torch.inference_mode()
def test_direct_queries_share_one_history_and_match_single_targets(with_events, monkeypatch):
    torch.manual_seed(73)
    forecaster = TinyForecaster(with_events)
    timing = ForecastTiming.from_config({"data": {}})
    model = ForecastDetector(forecaster, nn.Identity(), timing=timing).eval()
    rgb = torch.randn(2, 4, 3, 28, 56)
    events = torch.randn(2, 4, 4, 32, 64) if with_events else None
    calls = []
    predict_at = forecaster.predictor.predict_at

    def record(history, **kwargs):
        queries = kwargs["query_times"]
        torch.testing.assert_close(kwargs["observation_times"], timing.context_times[-1:].expand_as(queries))
        torch.testing.assert_close(kwargs["context_times"], timing.context_times)
        torch.testing.assert_close(kwargs["event_times"], timing.event_times)
        calls.append(queries)
        return predict_at(history, **kwargs)

    monkeypatch.setattr(forecaster.predictor, "predict_at", record)
    direct = model.direct_features(rgb, events)
    assert direct.shape == (2, 4, 8, 24)
    assert len(calls) == 1 and forecaster.rgb_calls == 1 and forecaster.event_calls == int(with_events)
    times = timing.forecast_kwargs(4)["query_times"]
    torch.testing.assert_close(calls[0], times)
    for step in range(1, 5):
        point = model.features(rgb, events, horizon_steps=step, direct=True)
        torch.testing.assert_close(calls[-1], times[step - 1:step])
        torch.testing.assert_close(point, direct[:, step - 1])
    assert len(calls) == 5
    torch.testing.assert_close(model.rollout_features(rgb, events, horizon_steps=1), direct[:, :1])
