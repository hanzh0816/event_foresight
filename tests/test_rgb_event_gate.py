"""RGB-conditioned Event memory: initialization, gradients, and causal reuse.

Use small tensors without DINO/RVT assets. Run these tests on Delta; local
project execution is intentionally excluded from the development workflow.
"""

from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from foresight.models.predictor import DINOWorldPredictor
from foresight.timing import ForecastTiming


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def small_predictor(**options):
    settings = dict(grid_size=(1, 2), history_length=4, feature_dim=8,
                    hidden_dim=64, depth=2, heads=1, mlp_ratio=2.,
                    dropout=0., query_chunk_size=0, event_enabled=True,
                    event_conditioning="rgb_gate", event_conditioning_dim=4)
    settings.update(options)
    return DINOWorldPredictor(**settings)


def regular_timing():
    return ForecastTiming.from_config({"data": {"context_frames": 4, "frame_interval_s": .05}})


def shared_models():
    baseline = small_predictor(event_conditioning="none").eval()
    gated = small_predictor().eval()
    incompatible = gated.load_state_dict(baseline.state_dict(), strict=False)
    assert not incompatible.unexpected_keys
    assert incompatible.missing_keys
    assert all(name.startswith("event_conditioner.") for name in incompatible.missing_keys)
    return baseline, gated


def enable_nonidentity_gate(predictor):
    with torch.no_grad():
        predictor.event_conditioner.mlp[-1].weight.normal_(std=.3)
        predictor.event_conditioner.mlp[-1].bias.normal_(std=.1)


def test_identity_initialization_preserves_m1_predictions_and_event_features():
    torch.manual_seed(401)
    baseline, gated = shared_models()
    history, events = torch.randn(2, 4, 2, 8), torch.randn(2, 4, 2, 8)
    original_events = events.clone()
    with torch.no_grad():
        conditioned = gated.event_conditioner(events, history)
        expected = baseline.predict_sequence(history, event_context=events,
                                             **regular_timing().sequence_kwargs())
        actual = gated.predict_sequence(history, event_context=events,
                                        **regular_timing().sequence_kwargs())
    torch.testing.assert_close(conditioned, events, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(events, original_events, rtol=0, atol=0)
    assert not any(key.startswith("event_conditioning") for key in baseline.architecture)
    assert not any(key.startswith("event_conditioner.") for key in baseline.state_dict())
    assert gated.architecture["event_conditioning"] == "rgb_gate"
    assert gated.architecture["event_conditioning_dim"] == 4


@pytest.mark.parametrize("activation_checkpointing", [False, True])
def test_prediction_loss_trains_gate_and_event_input_from_identity(activation_checkpointing):
    torch.manual_seed(409)
    predictor = small_predictor().train()
    predictor.activation_checkpointing = activation_checkpointing
    history = torch.randn(2, 4, 2, 8)
    events = torch.randn(2, 4, 2, 8, requires_grad=True)
    target = torch.randn_like(history)
    gate = predictor.event_conditioner
    optimizer = torch.optim.SGD(gate.parameters(), lr=.1)

    prediction = predictor.predict_sequence(history, event_context=events,
                                             **regular_timing().sequence_kwargs())
    F.smooth_l1_loss(prediction, target, beta=.1).backward()
    assert events.grad is not None and torch.isfinite(events.grad).all()
    assert events.grad.abs().sum() > 0
    assert gate.mlp[-1].weight.grad.abs().sum() > 0
    assert torch.count_nonzero(gate.mlp[0].weight.grad) == 0
    optimizer.step()
    predictor.zero_grad(set_to_none=True)
    events.grad = None

    prediction = predictor.predict_sequence(history, event_context=events,
                                             **regular_timing().sequence_kwargs())
    F.smooth_l1_loss(prediction, target, beta=.1).backward()
    assert gate.mlp[0].weight.grad.abs().sum() > 0
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in gate.parameters())
    assert events.grad.abs().sum() > 0


@pytest.mark.parametrize("source", ["rgb", "events"])
@pytest.mark.parametrize("cutoff_index", [0, 2])
def test_nonidentity_gate_preserves_each_parallel_query_cutoff(source, cutoff_index):
    torch.manual_seed(419)
    predictor = small_predictor().eval()
    enable_nonidentity_gate(predictor)
    history, events = torch.randn(1, 4, 2, 8), torch.randn(1, 4, 2, 8)
    changed_history, changed_events = history.clone(), events.clone()
    changed = changed_history if source == "rgb" else changed_events
    changed[:, cutoff_index + 1:] = 10 * torch.randn_like(changed[:, cutoff_index + 1:])
    with torch.no_grad():
        original = predictor.predict_sequence(history, event_context=events,
                                              **regular_timing().sequence_kwargs())
        altered = predictor.predict_sequence(changed_history, event_context=changed_events,
                                             **regular_timing().sequence_kwargs())
    torch.testing.assert_close(altered[:, :cutoff_index + 1], original[:, :cutoff_index + 1],
                               rtol=0, atol=0)
    assert not torch.allclose(altered[:, -1], original[:, -1])


def test_asynchronous_events_use_latest_visible_rgb_and_preserve_unanchored_events():
    torch.manual_seed(421)
    predictor = small_predictor().eval()
    enable_nonidentity_gate(predictor)
    history, events = torch.randn(1, 4, 2, 8), torch.randn(1, 6, 2, 8)
    context_times = torch.tensor([0., .1, .2, .3], dtype=torch.float64)
    event_times = torch.tensor([-.05, 0., .05, .1, .25, .3], dtype=torch.float64)
    captured = []

    def capture_gate(module, inputs, output):
        captured.append((inputs[1].detach().clone(), inputs[2].clone(), output.detach().clone()))

    handle = predictor.event_conditioner.register_forward_hook(capture_gate)
    try:
        with torch.no_grad():
            predictor.predict_at(history, context_times, torch.tensor([.35], dtype=torch.float64),
                                 event_context=events, event_times=event_times)
            changed_history = history.clone()
            changed_history[:, 1:] = 10 * torch.randn_like(changed_history[:, 1:])
            predictor.predict_at(changed_history, context_times,
                                 torch.tensor([.35], dtype=torch.float64),
                                 event_context=events, event_times=event_times)
    finally:
        handle.remove()

    rgb_anchors, visible, conditioned = captured[0]
    torch.testing.assert_close(visible, torch.tensor([False, True, True, True, True, True]))
    torch.testing.assert_close(rgb_anchors[:, 1:], history[:, [0, 0, 1, 2, 3]], rtol=0, atol=0)
    torch.testing.assert_close(conditioned[:, 0], events[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(captured[1][2][:, :3], conditioned[:, :3], rtol=0, atol=0)
    assert not torch.allclose(captured[1][2][:, 3:], conditioned[:, 3:])


def test_events_before_all_rgb_remain_independent_of_rgb_and_keep_event_gradients():
    torch.manual_seed(431)
    predictor = small_predictor().train()
    enable_nonidentity_gate(predictor)
    gate = predictor.event_conditioner
    events = torch.randn(1, 2, 2, 8, requires_grad=True)
    rgb = torch.randn_like(events, requires_grad=True)
    actual = gate(events, rgb, torch.zeros(2, dtype=torch.bool))
    torch.testing.assert_close(actual, events, rtol=0, atol=0)
    actual.square().mean().backward()
    assert events.grad.abs().sum() > 0
    assert torch.count_nonzero(rgb.grad) == 0
    assert all(parameter.grad is not None and torch.count_nonzero(parameter.grad) == 0
               for parameter in gate.parameters())
    torch.testing.assert_close(gate(torch.zeros_like(events), rgb.detach()),
                               torch.zeros_like(events), rtol=0, atol=0)


def test_rollout_conditions_original_observed_memory_once_and_reuses_it():
    torch.manual_seed(433)
    baseline, gated = shared_models()
    enable_nonidentity_gate(gated)
    history, events = torch.randn(1, 4, 2, 8), torch.randn(1, 4, 2, 8)
    captured = []

    def capture_gate(module, inputs, output):
        captured.append((inputs[1].detach().clone(), output.detach().clone()))

    handle = gated.event_conditioner.register_forward_hook(capture_gate)
    timing = regular_timing().forecast_kwargs(horizon_steps=3)
    try:
        with torch.no_grad():
            actual = gated.rollout(history, event_context=events, **timing)
    finally:
        handle.remove()
    assert len(captured) == 1
    torch.testing.assert_close(captured[0][0], history, rtol=0, atol=0)
    assert not torch.allclose(captured[0][1], events)
    with torch.no_grad():
        expected = baseline.rollout(history, event_context=captured[0][1], **timing)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_event_off_bypasses_rgb_gate_and_preserves_rgb_only_prediction():
    torch.manual_seed(439)
    baseline, gated = shared_models()
    enable_nonidentity_gate(gated)
    history = torch.randn(1, 4, 2, 8)
    with patch.object(gated.event_conditioner, "forward", side_effect=AssertionError("gate was called")):
        with torch.no_grad():
            actual = gated(history, event_off=True, **regular_timing().forecast_kwargs())
            expected = baseline(history, event_off=True, **regular_timing().forecast_kwargs())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_rgb_gate_rejects_compact_event_grid_without_affecting_ungated_model():
    torch.manual_seed(443)
    baseline, gated = shared_models()
    history, events = torch.randn(1, 4, 2, 8), torch.randn(1, 4, 1, 8)
    kwargs = dict(event_context=events, event_grid_size=(1, 1),
                  **regular_timing().forecast_kwargs())
    with pytest.raises(ValueError, match="matching RGB and Event grids"):
        gated(history, **kwargs)
    with torch.no_grad():
        actual = baseline(history, **kwargs)
    assert actual.shape == (1, 2, 8) and torch.isfinite(actual).all()
