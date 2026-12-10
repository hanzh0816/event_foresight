"""Residual prediction preserves observed features without bypassing causality."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from foresight.config import load_config
from foresight.models.checkpoints import TRAINING_FORMAT, load_predictor
from foresight.models.predictor import DINOWorldPredictor, PREDICTOR_DEFAULTS


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def predictor(**options):
    settings = dict(grid_size=(2, 3), history_length=4, feature_dim=12,
                    hidden_dim=64, depth=2, heads=1, mlp_ratio=2.,
                    query_chunk_size=0, output_mode="residual")
    settings.update(options)
    return DINOWorldPredictor(**settings)


def test_zero_head_preserves_every_target_anchor_and_nonmonotonic_cutoffs():
    model = predictor().eval()
    history = torch.randn(2, 4, 6, 12)
    times = torch.tensor([0., .035, .09, .16], dtype=torch.float64)
    next_times = torch.tensor([.035, .09, .16, .21], dtype=torch.float64)
    parallel = model.predict_sequence(history, times, next_times)
    torch.testing.assert_close(parallel, history, rtol=0, atol=0)

    cutoffs = times.new_tensor([.16, .01, .10, .035])
    queries = times.new_tensor([.22, .03, .15, .08])
    irregular = model.predict_at(history, times, queries, observation_times=cutoffs)
    torch.testing.assert_close(irregular, history[:, [3, 0, 2, 1]], rtol=0, atol=0)
    with pytest.raises(ValueError, match="observed RGB"):
        model.predict_at(history, times, queries[:1], observation_times=times.new_tensor([-.01]))
    with pytest.raises(ValueError, match="before every query"):
        model.predict_at(history, times, times[:1])


@pytest.mark.parametrize("checkpointing", [False, True])
def test_nonzero_residual_cannot_read_rgb_or_events_after_each_cutoff(checkpointing):
    torch.manual_seed(311)
    model = predictor(event_enabled=True).eval()
    model.activation_checkpointing = checkpointing
    nn.init.normal_(model.output_proj.weight, std=.02)
    history = torch.randn(2, 4, 6, 12, requires_grad=True)
    events = torch.randn(2, 4, 6, 12, requires_grad=True)
    times = torch.tensor([0., .035, .09, .16], dtype=torch.float64)
    kwargs = dict(context_times=times, query_times=times.new_tensor([.22, .08]),
                  observation_times=times.new_tensor([.16, .04]), event_times=times)
    original = model.predict_at(history, event_context=events, **kwargs)
    changed_history, changed_events = history.detach().clone(), events.detach().clone()
    changed_history[:, 2:] += 30 * torch.randn_like(changed_history[:, 2:])
    changed_events[:, 2:] += 30 * torch.randn_like(changed_events[:, 2:])
    changed = model.predict_at(changed_history, event_context=changed_events, **kwargs)
    torch.testing.assert_close(changed[:, 1], original[:, 1], rtol=0, atol=0)
    assert not torch.allclose(changed[:, 0], original[:, 0])
    original[:, 1].square().mean().backward()
    for value in (history, events):
        assert value.grad[:, :2].abs().sum() > 0
        assert torch.count_nonzero(value.grad[:, 2:]) == 0


def test_rollout_anchors_to_previous_prediction_not_initial_observation():
    model = predictor().eval()
    history = torch.randn(2, 4, 6, 12)
    times = torch.tensor([0., .05, .10, .15], dtype=torch.float64)
    queries = times.new_tensor([.2, .25, .3])
    with torch.no_grad():
        model.output_proj.bias.fill_(.25)
    actual = model.rollout(history, times, queries)
    expected = torch.stack([history[:, -1] + .25 * step for step in (1, 2, 3)], dim=1)
    torch.testing.assert_close(actual, expected)


def test_zero_head_opens_backbone_and_event_gradients_after_first_update():
    torch.manual_seed(313)
    model = predictor(event_enabled=True).train()
    history = torch.randn(2, 4, 6, 12)
    events = torch.randn(2, 4, 6, 12, requires_grad=True)
    target = torch.randn_like(history)
    times = torch.tensor([0., .05, .10, .15], dtype=torch.float64)
    queries = times + .05
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)

    initial = model.predict_sequence(history, times, queries, event_context=events)
    F.smooth_l1_loss(initial, target, beta=.1).backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        if name.startswith("output_proj."):
            assert parameter.grad.abs().sum() > 0, name
        else:
            assert torch.count_nonzero(parameter.grad) == 0, name
    assert events.grad is not None and torch.count_nonzero(events.grad) == 0

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    events.grad = None
    updated = model.predict_sequence(history, times, queries, event_context=events)
    F.smooth_l1_loss(updated, target, beta=.1).backward()
    assert model.context_proj[0].weight.grad.abs().sum() > 0
    assert model.query_token.grad.abs().sum() > 0
    assert events.grad.abs().sum() > 0
    for block in model.blocks:
        assert block.rgb_attention.kv.weight.grad.abs().sum() > 0
        assert block.event_attention.kv.weight.grad.abs().sum() > 0
        assert block.gamma.grad.abs() > 0


def checkpoint_holder(mode):
    holder = nn.Module()
    holder.encoder = nn.Linear(2, 2)
    holder.predictor = predictor(output_mode=mode)
    holder.architecture = dict(predictor=deepcopy(holder.predictor.architecture))
    return holder


@pytest.mark.parametrize("mode", ["absolute", "residual"])
def test_checkpoint_preserves_legacy_absolute_metadata_and_rejects_cross_mode(tmp_path, mode):
    assert PREDICTOR_DEFAULTS["output_mode"] == "absolute"
    source = checkpoint_holder(mode)
    if mode == "absolute":
        assert "output_mode" not in source.predictor.architecture
    else:
        assert source.predictor.architecture["output_mode"] == "residual"
    payload = dict(foresight_format=TRAINING_FORMAT, stage="predictor",
                   forecaster_architecture=deepcopy(source.architecture),
                   state_dict={f"forecaster.{key}": value.clone()
                               for key, value in source.state_dict().items()})
    path = tmp_path / "predictor.ckpt"
    torch.save(payload, path)
    restored = checkpoint_holder(mode)
    restored.encoder.load_state_dict(source.encoder.state_dict())
    load_predictor(restored.predictor, path, forecaster=restored)
    for key, value in source.predictor.state_dict().items():
        torch.testing.assert_close(restored.predictor.state_dict()[key], value, rtol=0, atol=0)

    other = checkpoint_holder("residual" if mode == "absolute" else "absolute")
    before = deepcopy(other.predictor.state_dict())
    with pytest.raises(ValueError, match="architecture differs"):
        load_predictor(other.predictor, path, forecaster=other)
    for key, value in other.predictor.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_residual_config_changes_only_mode_and_output_and_uses_shared_best_evaluation(monkeypatch, tmp_path):
    monkeypatch.setenv("Work", str(tmp_path))
    baseline = load_config("configs/event_no_align_beta01.yaml")
    actual = load_config("configs/event_no_align_beta01_residual.yaml")
    assert actual["model"]["predictor"].pop("output_mode") == "residual"
    assert actual.pop("output_dir") == str(tmp_path / "outputs/v31_m1_beta01_residual")
    baseline.pop("output_dir")
    assert actual == baseline
    for split in ("val", "test"):
        suffix = "_test" if split == "test" else ""
        evaluated = load_config(f"configs/evaluate_m1_beta01_residual{suffix}.yaml")
        assert evaluated["model"]["predictor"]["output_mode"] == "residual"
        assert evaluated["model"]["predictor_checkpoint"] == str(
            tmp_path / "outputs/v31_m1_beta01_residual/checkpoints/best.ckpt")
        assert evaluated["model"]["detector_checkpoint"] == str(
            tmp_path / "outputs/v31_detector/checkpoints/best.ckpt")
        assert evaluated["evaluation"]["split"] == split
        assert evaluated["evaluation"]["manifest"] is None
        assert evaluated["evaluation"]["max_samples"] is None
        assert evaluated["evaluation"]["horizon_steps"] == 1
        assert evaluated["evaluation"]["event_mode"] == "correct"
