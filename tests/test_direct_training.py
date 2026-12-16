"""Direct forecasting uses the entire observed history for every target."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from foresight.training import PredictorTask
from foresight.config import load_config
from foresight.data.definitions import DEFAULT_SPLITS
from foresight.data.rollout import collate_rollout, direct_dataset
from foresight.training.monitoring import validation_scalars
from foresight.training.runner import resume_config
from test_data import rgb_fixture
from test_v31_training import TinyEventForecaster, cpu_threads, parameter_gradient_norm, recipe


class FourFrameForecaster(TinyEventForecaster):
    history_length = 4


@pytest.mark.parametrize("with_events,beta", [(False, None), (True, None), (True, 0.7)])
def test_direct_targets_independent_queries_and_gradients(tmp_path, with_events, beta):
    torch.manual_seed(359)
    cfg = recipe(tmp_path, event_enabled=with_events, align_weight=0)
    cfg["supervision"] = "direct"
    cfg["data"]["context_frames"] = 4
    if beta is not None:
        cfg["optimization"]["smooth_l1_beta"] = beta
    model = FourFrameForecaster(event_enabled=with_events)
    task = PredictorTask(cfg, forecaster=model)
    assert task.input_spec["prediction_ms"] == [50, 100, 150, 200]
    rgb = torch.randn(2, 4, 3, 14, 28, requires_grad=True)
    future = torch.randn_like(rgb, requires_grad=True)
    batch = dict(history_rgb=rgb, future_rgb_target=future)
    if with_events:
        batch["history_events"] = torch.randn(2, 4, 4, 2, 4, requires_grad=True)

    losses, pred, target = task.feature_outputs(batch)
    assert pred.shape == target.shape == (2, 4, 2, 8)
    assert not target.requires_grad
    with torch.no_grad():
        truth = torch.stack([model.encode_latents(frame) for frame in future.unbind(1)], dim=1)
        torch.testing.assert_close(target, truth)
        history = torch.stack([model.encode_latents(frame) for frame in rgb.unbind(1)], dim=1)
        times = torch.arange(4, dtype=torch.float64) * 0.05
        events = model.encode_events(batch["history_events"]) if with_events else None
        for h in range(1, 5):
            single = model.predictor(history, times, times[-1:] + h * 0.05,
                                     observation_times=times[-1:], event_context=events, event_times=times)
            torch.testing.assert_close(pred[:, h - 1], single)
        torch.testing.assert_close(task(rgb, batch.get("history_events")), pred)
        changed = dict(batch, future_rgb_target=future + 10)
        torch.testing.assert_close(task.feature_outputs(changed)[1], pred)

    expected = torch.stack([F.smooth_l1_loss(p, t, beta=0.1 if beta is None else beta)
                            for p, t in zip(pred.unbind(1), truth.unbind(1), strict=True)]).mean()
    torch.testing.assert_close(losses["prediction"], expected)
    torch.testing.assert_close(losses["total"], expected)
    losses["total"].backward()
    assert parameter_gradient_norm(model.predictor) > 0
    assert rgb.grad is None and future.grad is None
    assert all(not p.requires_grad and p.grad is None for p in model.encoder.parameters())
    if with_events:
        assert parameter_gradient_norm(model.event_encoder) > 0
        assert all(block.gamma.grad.abs() > 0 for block in model.predictor.blocks)
        assert batch["history_events"].grad.abs().sum() > 0


@torch.no_grad()
def test_validation_scores_four_target_frames_and_monitors_mean_ap(rgb_fixture, monkeypatch):
    root = rgb_fixture[0]
    monkeypatch.setitem(DEFAULT_SPLITS, "val", ("seq",))
    cfg = recipe(root, event_enabled=False, align_weight=0)
    cfg["supervision"] = "direct"
    cfg["data"].update(root=root, context_frames=4)
    task = PredictorTask(cfg, forecaster=FourFrameForecaster(event_enabled=False))
    task._trainer = SimpleNamespace(global_rank=0, global_step=3, world_size=1)
    monkeypatch.setattr(task, "_log_validation_report", lambda: None)
    task.detector = torch.nn.Identity()
    # Detector is perfect only at +50. A last-step or pooled monitor would be wrong.
    labels = iter([2, 0, 0, 0])

    def detections(features):
        label = next(labels)
        return [dict(boxes=torch.tensor([[10., 20., 40., 60.]]), labels=torch.tensor([label]),
                     scores=torch.tensor([.9])) for _ in features]

    monkeypatch.setattr("foresight.models.detection.detector.postprocess", detections)
    with direct_dataset(cfg, "val") as ds:
        task.datasets["val"] = ds
        task.on_validation_epoch_start()
        task.validation_step(collate_rollout([ds[0], ds[1]]), 0)
        task.on_validation_epoch_end()
    report = task.last_report
    metrics = validation_scalars(report)
    assert report["metadata"]["num_samples"] == 2
    assert metrics["val_AP"] == pytest.approx(0.25)
    assert metrics["val_horizon/50ms/AP"] == pytest.approx(1)
    assert metrics["val_horizon/200ms/AP"] == 0
    assert metrics["val_feature_loss"] == pytest.approx(
        sum(r["metrics"]["prediction_loss"] for r in report["horizons"].values()) / 4)
    assert [r["metadata"]["prediction_ms"] for r in report["horizons"].values()] == [50, 100, 150, 200]


def test_direct_recipes_and_resume_boundaries(tmp_path, monkeypatch):
    monkeypatch.setenv("Work", str(tmp_path))
    rgb, m1 = [load_config(f"configs/direct_{name}.yaml") for name in ("rgb", "m1")]
    assert rgb["supervision"] == m1["supervision"] == "direct"
    assert not rgb["model"]["event"]["enabled"] and m1["model"]["event"]["enabled"]
    assert rgb["model"]["detector_checkpoint"] == m1["model"]["detector_checkpoint"]
    assert rgb["output_dir"] != m1["output_dir"]
    assert rgb["optimization"] == m1["optimization"]
    assert rgb["optimization"]["smooth_l1_beta"] == 0.1
    assert rgb["optimization"]["align_weight"] == 0
    for config in (rgb, m1):
        assert config["data"]["batch_size"] == 8
        assert config["data"]["num_workers"] == 16
        assert config["optimization"]["accumulation_steps"] == 1
    cfg = recipe(tmp_path, event_enabled=False, align_weight=0)
    cfg["data"].update(root=tmp_path, context_frames=4)
    task = PredictorTask(cfg, forecaster=FourFrameForecaster(event_enabled=False))
    checkpoint = {}
    task.on_save_checkpoint(checkpoint)
    monkeypatch.setattr("foresight.models.checkpoints.read_checkpoint", lambda path: checkpoint)
    with pytest.raises(ValueError, match="supervision"):
        resume_config(rgb, "next_frame.ckpt", "predictor")


def test_direct_bin_mean_changes_only_event_representation_and_output(tmp_path, monkeypatch):
    monkeypatch.setenv("Work", str(tmp_path))
    base = load_config("configs/direct_m1.yaml")
    averaged = load_config("configs/direct_m1_bin_mean.yaml")
    assert averaged["output_dir"] != base["output_dir"]
    assert averaged == dict(base, output_dir=averaged["output_dir"],
                            data=dict(base["data"], event_bin_mean=True))

    cfg = recipe(tmp_path, align_weight=0)
    cfg["supervision"] = "direct"
    cfg["data"].update(root=tmp_path, context_frames=4, event_bin_mean=True)
    task = PredictorTask(cfg, forecaster=FourFrameForecaster())
    checkpoint = {}
    task.on_save_checkpoint(checkpoint)
    assert checkpoint["input_spec"]["events"]["representation"] == "polarity-major-bin-mean-log1p"
    monkeypatch.setattr("foresight.models.checkpoints.read_checkpoint", lambda path: checkpoint)
    assert resume_config(averaged, "last.ckpt", "predictor")["data"]["event_bin_mean"]
    with pytest.raises(ValueError, match="event_bin_mean"):
        resume_config(base, "last.ckpt", "predictor")
