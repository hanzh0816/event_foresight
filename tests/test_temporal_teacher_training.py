"""Temporal teacher wiring, optimizer coverage and checkpoint protocol contracts."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from foresight import evaluate_teacher as evaluation
from foresight.config import load_config
from foresight.models.checkpoints import input_spec
from foresight.models.teacher import build_teacher
from foresight.training.teacher import TeacherTask
from test_current_frame_data import current_frame_fixture
from test_teacher_training import TinyEncoder, batch, dinov2_recipe
from test_teacher_evaluation import (TinyRGBEncoder, TinyTeacher, RecordingDetector,
                                     checkpoint_pair, tiny_config)


WINDOWS = [{"name": "local", "window_us": 50000, "bins": 25},
           {"name": "context", "window_us": 200000, "bins": 20}]


class TinyTemporalTeacher(nn.Module):
    architecture = {"model": "tiny-temporal-teacher"}

    def __init__(self, encoder):
        super().__init__()
        self.event_adapter = nn.Conv2d(4, 3, 1)
        self.temporal_projection = nn.Linear(2, 3)
        self.query_fusion = nn.Linear(3, 3)
        self.backbone = deepcopy(encoder.projection).requires_grad_(True)
        self.seen = []

    def forward(self, centered_events, temporal_events):
        assert set(temporal_events) == {"local", "context"}
        self.seen.append((centered_events, temporal_events))
        tokens = F.adaptive_avg_pool2d(self.event_adapter(centered_events), (1, 2)).flatten(2).transpose(1, 2)
        temporal = sum(events.mean((1, 3, 4)) for events in temporal_events.values())
        return self.backbone(tokens + self.query_fusion(self.temporal_projection(temporal))[:, None])


def temporal_recipe(tmp_path):
    config = dinov2_recipe(tmp_path)
    config["model"]["teacher"]["type"] = "dinov2_temporal"
    config["data"]["temporal_event_windows"] = deepcopy(WINDOWS)
    return config


def temporal_batch():
    result = batch()
    result["temporal_events"] = {window["name"]: torch.randn(2, window["bins"], 2, 2, 4,
                                                          requires_grad=True)
                                 for window in WINDOWS}
    return result


def test_temporal_training_only_passes_events_and_updates_every_new_module(tmp_path):
    encoder = TinyEncoder()
    teacher = TinyTemporalTeacher(encoder)
    task = TeacherTask(temporal_recipe(tmp_path), encoder=encoder, teacher=teacher)
    original_encoder = deepcopy(encoder.state_dict())
    original_teacher = deepcopy(teacher.state_dict())
    optimizer = task.configure_optimizers()
    groups = optimizer.param_groups
    assert [group["lr"] for group in groups] == [1e-3, 1e-4]
    adapter_ids = {id(parameter) for parameter in groups[0]["params"]}
    assert all(id(parameter) in adapter_ids for module in
               (teacher.event_adapter, teacher.temporal_projection, teacher.query_fusion)
               for parameter in module.parameters())
    parameter_ids = [id(parameter) for group in groups for parameter in group["params"]]
    assert len(parameter_ids) == len(set(parameter_ids))
    assert set(parameter_ids) == {id(parameter) for parameter in teacher.parameters()}
    inputs = temporal_batch()
    inputs["current_rgb"].requires_grad_(True)
    task.feature_outputs(inputs)["total"].backward()
    assert teacher.seen[-1][0] is inputs["centered_events"]
    assert teacher.seen[-1][1] is inputs["temporal_events"]
    assert inputs["current_rgb"].grad is None
    assert all(value.grad is not None and value.grad.abs().sum() > 0
               for value in inputs["temporal_events"].values())
    assert all(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for parameter in teacher.parameters())
    optimizer.step()
    assert all(not torch.equal(value, teacher.state_dict()[key])
               for key, value in original_teacher.items())
    assert all(torch.equal(value, encoder.state_dict()[key])
               for key, value in original_encoder.items())
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in encoder.parameters())
    assert not encoder.training and all(not grad_enabled for _, grad_enabled in encoder.seen)


def test_temporal_checkpoint_records_time_geometry_and_rejects_changed_resume(tmp_path):
    config = temporal_recipe(tmp_path)
    encoder = TinyEncoder()
    task = TeacherTask(config, encoder=encoder, teacher=TinyTemporalTeacher(encoder))
    saved = {}
    task.on_save_checkpoint(saved)
    temporal_spec = saved["input_spec"]["events"]["temporal"]
    assert temporal_spec["windows"] == WINDOWS
    assert temporal_spec["layout"] == "time-polarity-height-width"
    assert temporal_spec["time_order"] == "oldest-to-newest"
    assert temporal_spec["polarity_order"] == ["negative", "positive"]
    assert temporal_spec["input_size"] == [16, 32]
    assert temporal_spec["alignment"] == "centered-half-open"
    assert saved["training_spec"]["teacher_optimization"]["backbone_lr"] == 1e-4
    task.on_load_checkpoint(saved)
    changed = deepcopy(config)
    changed["data"]["temporal_event_windows"][1]["window_us"] = 400000
    restored = TeacherTask(changed, encoder=encoder, teacher=TinyTemporalTeacher(encoder))
    with pytest.raises(ValueError, match="protocol differ"):
        restored.on_load_checkpoint(saved)


def test_temporal_factory_maps_data_windows_without_rgb_inputs(tmp_path, monkeypatch):
    import foresight.models.temporal_teacher as temporal_module
    config = temporal_recipe(tmp_path)
    config["model"]["teacher"]["temporal_options"] = {"temporal_dim": 96}
    captured = {}

    def construct(**kwargs):
        captured.update(kwargs)
        return "constructed"

    monkeypatch.setattr(temporal_module, "TemporalDINOv2EventTeacher", construct)
    encoder = TinyEncoder()
    assert build_teacher(config, encoder=encoder) == "constructed"
    assert captured["encoder"] is encoder
    assert captured["temporal_options"] == {"temporal_dim": 96, "local_window_us": 50000,
                                              "local_bins": 25, "context_window_us": 200000,
                                              "context_bins": 20}


def test_temporal_recipe_preserves_training_budget_loss_and_feature_geometry(tmp_path, monkeypatch):
    monkeypatch.setenv("Work", str(tmp_path))
    baseline = load_config("configs/teacher_dinov2.yaml")
    config = load_config("configs/teacher_temporal.yaml")
    assert config["data"]["temporal_event_windows"] == WINDOWS
    assert {key: value for key, value in config["data"].items()
            if key != "temporal_event_windows"} == baseline["data"]
    assert config["optimization"] == baseline["optimization"]
    assert config["teacher_loss"] == baseline["teacher_loss"]
    assert config["model"]["encoder_checkpoint"] == baseline["model"]["encoder_checkpoint"]


def test_temporal_config_defaults_training_and_validation_to_20hz(tmp_path, monkeypatch):
    monkeypatch.setenv("Work", str(tmp_path))
    config = load_config("configs/teacher_temporal.yaml")
    for key in ("train_phases", "val_phases"):
        del config["data"][key]
    filename = tmp_path / "defaults.yaml"
    filename.write_text(yaml.safe_dump(config))
    loaded = load_config(filename)
    assert loaded["data"]["train_phases"] == loaded["data"]["val_phases"] == [0, 1, 2, 3]


@pytest.mark.parametrize("change,match", [
    ({"temporal_event_windows": None}, "requires local and context"),
    ({"temporal_event_windows": WINDOWS[:1]}, "requires local and context"),
    ({"temporal_event_windows": [WINDOWS[0], {**WINDOWS[1], "bins": 21}]}, "divisible"),
])
def test_temporal_config_rejects_invalid_data_protocol(tmp_path, monkeypatch, change, match):
    monkeypatch.setenv("Work", str(tmp_path))
    config = load_config("configs/teacher_temporal.yaml")
    config["data"].update(change)
    filename = tmp_path / "invalid.yaml"
    filename.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=match):
        load_config(filename)


@pytest.mark.parametrize("change,match", [
    ({"temporal_dim": 191}, "divisible"), ({"temporal_heads": 0}, "positive integer"),
    ({"temporal_depth": True}, "positive integer"),
    ({"max_offset_patches": float("nan")}, "finite positive"),
    ({"temporal_adapter_channels": [8, 0, 32]}, "three positive"),
    ({"local_bins": 10}, "unsupported fields"),
])
def test_temporal_config_rejects_invalid_model_options(tmp_path, monkeypatch, change, match):
    monkeypatch.setenv("Work", str(tmp_path))
    config = load_config("configs/teacher_temporal.yaml")
    config["model"]["teacher"]["temporal_options"].update(change)
    filename = tmp_path / "invalid.yaml"
    filename.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=match):
        load_config(filename)


class TinyEvaluationTemporalTeacher(TinyTeacher):
    def __init__(self, image_size=(28, 56)):
        super().__init__(image_size)
        self.architecture["model"] = "temporal-dinov2-event-teacher-v3"
        self.architecture["temporal_options"] = {
            "local_window_us": 50000, "local_bins": 25,
            "context_window_us": 200000, "context_bins": 20,
        }
        self.temporal_seen = []

    def forward(self, events, temporal_events):
        assert set(temporal_events) == {"local", "context"}
        assert all(value.device == events.device for value in temporal_events.values())
        self.temporal_seen.append(temporal_events)
        temporal = sum(value.mean((1, 2, 3, 4)) for value in temporal_events.values())
        return super().forward(events) + temporal[:, None, None]


def temporal_checkpoint(checkpoint_pair, monkeypatch):
    config, paths, saved, detector_saved = checkpoint_pair
    config["model"]["teacher"] = {"type": "dinov2_temporal"}
    config["data"]["temporal_event_windows"] = deepcopy(WINDOWS)
    teacher = TinyEvaluationTemporalTeacher()
    saved["teacher_architecture"] = teacher.architecture
    saved["input_spec"] = input_spec(config, TinyRGBEncoder())
    saved["config"] = deepcopy(config)
    torch.save(saved, paths[0])
    monkeypatch.setattr(evaluation, "EventDINOTeacher", TinyEvaluationTemporalTeacher)
    return config, paths, saved


def test_temporal_evaluation_loads_legacy_shared_detector(checkpoint_pair, monkeypatch):
    config, paths, saved = temporal_checkpoint(checkpoint_pair, monkeypatch)
    detector_saved = checkpoint_pair[3]
    detector_saved["config"]["data"].update(train_phases=[0], val_phases=[0])
    detector_saved["training_spec"] = {"train_phases": [0]}
    torch.save(detector_saved, paths[1])
    encoder, teacher, detector, _ = evaluation.load_models(config, *paths, device="cpu")
    assert isinstance(teacher, TinyEvaluationTemporalTeacher)
    assert all(not parameter.requires_grad for module in (encoder, teacher, detector)
               for parameter in module.parameters())


def test_temporal_evaluation_rejects_changed_model_recipe(checkpoint_pair, monkeypatch):
    config, paths, _ = temporal_checkpoint(checkpoint_pair, monkeypatch)
    config["model"]["teacher"]["temporal_options"] = {"deformable_points": 8}
    with pytest.raises(ValueError, match="model configuration differs"):
        evaluation.load_models(config, *paths, device="cpu")


@pytest.mark.parametrize("field,value", [
    ("windows", [WINDOWS[0], {**WINDOWS[1], "window_us": 400000}]),
    ("layout", "polarity-time-height-width"),
    ("input_size", [64, 128]), ("time_order", "newest-to-oldest"),
])
def test_temporal_evaluation_rejects_changed_protocol(checkpoint_pair, monkeypatch, field, value):
    config, paths, saved = temporal_checkpoint(checkpoint_pair, monkeypatch)
    saved["input_spec"]["events"]["temporal"][field] = value
    torch.save(saved, paths[0])
    with pytest.raises(ValueError, match="temporal event protocol differs"):
        evaluation.load_models(config, *paths, device="cpu")


def test_temporal_evaluation_forwards_nested_events_and_keeps_paired_variants(
        current_frame_fixture, monkeypatch, tmp_path):
    config = tiny_config(current_frame_fixture[0])
    config["model"]["teacher"] = {"type": "dinov2_temporal"}
    config["data"]["temporal_event_windows"] = deepcopy(WINDOWS)
    teacher = TinyEvaluationTemporalTeacher()
    detector = RecordingDetector()
    monkeypatch.setattr(evaluation, "load_models", lambda *args: (
        TinyRGBEncoder(), teacher, detector, {"epoch": 19, "global_step": 100}))
    report = evaluation.evaluate(config, "teacher.ckpt", "detector.ckpt", device="cpu",
                                 batch_size=2, num_workers=0, output=tmp_path / "temporal.json")
    assert teacher.temporal_seen
    assert all(events["local"].shape[1:3] == (25, 2) and events["context"].shape[1:3] == (20, 2)
               for events in teacher.temporal_seen)
    assert len(detector.inputs) == 4 * len(teacher.temporal_seen)
    assert report["metadata"]["num_samples"] > 0
    assert all(variant["overall"]["metadata"]["num_samples"] == report["metadata"]["num_samples"]
               for variant in report["variants"].values())
