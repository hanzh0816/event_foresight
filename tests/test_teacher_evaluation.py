"""Paired current-frame diagnostics and frozen-feature checkpoint provenance."""

from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from foresight import evaluate_teacher as evaluation
from foresight.data.current_frame import current_frame_dataset_from_config
from foresight.models.checkpoints import TRAINING_FORMAT, input_spec
from foresight.models.detection import FutureDetector
from test_current_frame_data import current_frame_fixture


VARIANTS = ("dino_current", "teacher_raw", "anchor_persistence", "teacher_active_anchor")


class TinyRGBEncoder(nn.Module):
    feature_space = "test-frozen-dino-feature-space"
    feature_dim = 4

    def __init__(self, checkpoint=None, image_size=(28, 56), chunk_size=1):
        super().__init__()
        self.image_size = tuple(image_size)
        self.grid_size = tuple(size // 14 for size in image_size)
        self.weight = nn.Parameter(torch.ones(self.feature_dim))

    def forward(self, images):
        value = images[:, 1].mean((-1, -2))
        return value[:, None, None].expand(-1, np.prod(self.grid_size), self.feature_dim) * self.weight


class TinyTeacher(nn.Module):
    def __init__(self, image_size=(28, 56)):
        super().__init__()
        self.image_size = tuple(image_size)
        self.weight = nn.Parameter(torch.arange(4, dtype=torch.float32) + 2)
        self.event_encoder = SimpleNamespace(input_size=(32, 64), in_channels=20)
        self.architecture = {"model": "event-dino-teacher-v3", "image_size": list(image_size),
                             "feature_space": TinyRGBEncoder.feature_space, "feature_dim": 4,
                             "event_encoder": {"input_size": [32, 64], "in_channels": 20}}

    @classmethod
    def from_architecture(cls, architecture):
        return cls(image_size=architecture["image_size"])

    def forward(self, events):
        value = events.mean((1, 2, 3))
        patches = np.prod([size // 14 for size in self.image_size])
        return value[:, None, None].expand(-1, patches, 4) + self.weight


class RecordingDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, features):
        self.inputs.append(features.detach().clone())
        logits = features.new_full((len(features), 1, 8), -20)
        logits[:, 0, 2] = 10 + features.mean((1, 2))
        boxes = features.new_tensor([25/640, 40/480, 30/640, 40/480])
        return {"pred_logits": logits, "pred_boxes": boxes[None, None].expand(len(features), 1, 4)}


def tiny_config(root):
    return {"stage": "teacher",
            "data": {"root": str(root), "task": "current_frame", "image_size": [28, 56],
                     "train_phases": [0], "val_phases": [0], "event_bins": 10,
                     "event_window_us": 50000, "horizontal_flip_prob": 0.},
            "model": {"encoder_checkpoint": "encoder.pth",
                      "event": {"enabled": True, "input_size": [32, 64]}},
            "runtime": {"precision": "32-true", "cpu_threads": 2}}


def fake_model_loader(monkeypatch):
    calls = []

    def load(config, teacher_path, detector_path, device):
        encoder, teacher, detector = TinyRGBEncoder(), TinyTeacher(), RecordingDetector()
        for model in (encoder, teacher, detector):
            model.eval().requires_grad_(False)
        calls.append((encoder, teacher, detector))
        return encoder, teacher, detector, {"epoch": 19, "global_step": 2500}

    monkeypatch.setattr(evaluation, "load_models", load)
    return calls


def test_full_evaluation_is_paired_for_all_four_phases_and_writes_exact_report(
        current_frame_fixture, monkeypatch, tmp_path):
    config = tiny_config(current_frame_fixture[0])
    fake_model_loader(monkeypatch)
    scored = []
    original = evaluation.score_records

    def record(dataset, records, sample_ids):
        scored.append((list(sample_ids), [(item["sample_id"], item["target_id"]) for item in records]))
        return original(dataset, records, sample_ids)

    monkeypatch.setattr(evaluation, "score_records", record)
    output = tmp_path / "result/metrics.json"
    report = evaluation.evaluate(config, "teacher.ckpt", "detector.ckpt", output=output,
                                 batch_size=4, num_workers=0, device="cpu")
    ids = [f"seq:{frame}" for frame in range(1, 16) if frame not in (4, 9)]
    expected_pairs = [(sample_id, f"seq/{int(sample_id.split(':')[1]):06d}") for sample_id in ids]
    assert report["metadata"]["num_samples"] == len(ids) == 13
    assert report["metadata"]["phases"] == [0, 1, 2, 3]  # Overrides val_phases=[0].
    assert report["metadata"]["task"] == "centered_event_current_frame_reconstruction"
    assert report["metadata"]["teacher_epoch"] == 19
    assert report["metadata"]["teacher_global_step"] == 2500
    assert report["metadata"]["sample_ids_sha256"] == hashlib.sha256("\n".join(ids).encode()).hexdigest()
    assert not report["metadata"]["limited"]
    assert len(scored) == len(VARIANTS) * 5
    for index, name in enumerate(VARIANTS):
        variant = report["variants"][name]
        assert scored[index * 5] == (ids, expected_pairs)
        assert variant["overall"]["metadata"]["num_samples"] == len(ids)
        assert variant["overall"]["metadata"]["num_missing_prediction_records"] == 0
        assert variant["overall"]["metrics"]["AP"] == pytest.approx(1.)
        assert set(variant["phases"]) == {"0", "50", "100", "150"}
        assert sum(phase["metadata"]["num_samples"] for phase in variant["phases"].values()) == len(ids)
        for phase in range(4):
            expected = [sample_id for sample_id in ids if int(sample_id.split(':')[1]) % 4 == phase]
            assert scored[index * 5 + phase + 1][0] == expected
            assert variant["phases"][str(phase * 50)]["metadata"]["num_samples"] == len(expected)
    assert json.loads(output.read_text()) == json.loads(json.dumps(report))
    assert not output.with_suffix(".json.tmp").exists()


def test_sample_limit_metadata_hash_and_phase_subsets_match_actual_evaluated_ids(
        current_frame_fixture, monkeypatch, tmp_path):
    config = tiny_config(current_frame_fixture[0])
    fake_model_loader(monkeypatch)
    report = evaluation.evaluate(config, "teacher.ckpt", "detector.ckpt", output=tmp_path / "limited.json",
                                 batch_size=2, num_workers=0, max_samples=5, device="cpu")
    ids = ["seq:1", "seq:2", "seq:3", "seq:5", "seq:6"]
    assert report["metadata"]["num_samples"] == 5
    assert report["metadata"]["full_inventory_size"] == 13
    assert report["metadata"]["limited"]
    assert report["metadata"]["sample_ids_sha256"] == hashlib.sha256("\n".join(ids).encode()).hexdigest()
    for variant in report["variants"].values():
        assert variant["overall"]["metadata"]["num_samples"] == 5
        assert set(variant["phases"]) == {"50", "100", "150"}
        assert [variant["phases"][phase]["metadata"]["num_samples"] for phase in ("50", "100", "150")] == [2, 2, 1]


def test_raw_teacher_never_uses_target_rgb_and_hybrid_uses_previous_global_anchor(
        current_frame_fixture, monkeypatch, tmp_path):
    root, path, _, _ = current_frame_fixture
    config = tiny_config(root)
    config["data"]["val_sample_ids"] = ["seq:6"]
    calls = fake_model_loader(monkeypatch)

    def run(name):
        evaluation.evaluate(config, "teacher.ckpt", "detector.ckpt", output=tmp_path / f"{name}.json",
                            batch_size=1, num_workers=0, device="cpu")
        return calls[-1][2].inputs

    before = run("original")
    with current_frame_dataset_from_config(config, "val", require_labels=True,
                                           phases=[0, 1, 2, 3], include_anchor=True) as dataset:
        sample = dataset[0]
        assert sample["meta"]["anchor_index"] == 4
        mask = sample["event_activity"][None, :, None].expand_as(before[3])
        assert mask.any() and not mask.all()
        torch.testing.assert_close(before[3], torch.where(mask, before[1], before[2]))
    Image.new("RGB", (640, 480), (20, 255, 20)).save(path / "images/left/distorted/000006.png")
    changed_target = run("target_changed")
    assert not torch.equal(before[0], changed_target[0])
    for index in (1, 2, 3):
        torch.testing.assert_close(before[index], changed_target[index])
    Image.new("RGB", (640, 480), (20, 128, 20)).save(path / "images/left/distorted/000004.png")
    changed_anchor = run("anchor_changed")
    torch.testing.assert_close(changed_target[0], changed_anchor[0])
    torch.testing.assert_close(changed_target[1], changed_anchor[1])
    assert not torch.equal(changed_target[2], changed_anchor[2])
    torch.testing.assert_close(changed_target[3][mask], changed_anchor[3][mask])
    assert not torch.equal(changed_target[3][~mask], changed_anchor[3][~mask])


@pytest.fixture
def checkpoint_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "DINOFeatureEncoder", TinyRGBEncoder)
    monkeypatch.setattr(evaluation, "EventDINOTeacher", TinyTeacher)
    config = tiny_config(tmp_path)
    encoder, teacher = TinyRGBEncoder(), TinyTeacher()
    owner = SimpleNamespace(encoder=encoder, feature_space=encoder.feature_space,
                            image_size=encoder.image_size, feature_dim=encoder.feature_dim,
                            grid_size=encoder.grid_size)
    detector = FutureDetector(feature_dim=4, grid_size=(2, 4), hidden_dim=8, num_queries=1,
                              num_levels=1, encoder_layers=1, decoder_layers=1,
                              heads=1, points=1, mlp_dim=16, dropout=0.)
    encoder_state = {f"encoder.{name}": value for name, value in encoder.state_dict().items()}
    common = {"foresight_format": TRAINING_FORMAT, "input_spec": input_spec(config, owner),
              "training_spec": {"train_phases": [0]}, "config": deepcopy(config)}
    teacher_saved = {**deepcopy(common), "stage": "teacher", "teacher_architecture": teacher.architecture,
                     "state_dict": {**encoder_state,
                                    **{f"teacher.{name}": value for name, value in teacher.state_dict().items()}}}
    detector_saved = {**deepcopy(common), "stage": "detector", "detector_architecture": detector.architecture,
                      "state_dict": {**encoder_state,
                                     **{f"detector.{name}": value for name, value in detector.state_dict().items()}}}
    detector_saved["config"]["stage"] = "detector"
    paths = tmp_path / "teacher.ckpt", tmp_path / "detector.ckpt"
    torch.save(teacher_saved, paths[0])
    torch.save(detector_saved, paths[1])
    return config, paths, teacher_saved, detector_saved


def test_load_models_verifies_shared_encoder_and_freezes_all_components(checkpoint_pair):
    config, paths, _, detector_saved = checkpoint_pair
    encoder, teacher, detector, saved = evaluation.load_models(config, *paths, device="cpu")
    assert saved["stage"] == "teacher"
    for model in (encoder, teacher, detector):
        assert not model.training
        assert all(not parameter.requires_grad for parameter in model.parameters())
    torch.testing.assert_close(encoder.weight, torch.ones(4))
    torch.testing.assert_close(teacher.weight, torch.arange(4, dtype=torch.float32) + 2)
    for name, value in detector.state_dict().items():
        torch.testing.assert_close(value, detector_saved["state_dict"][f"detector.{name}"])


@pytest.mark.parametrize("component", ["teacher", "detector"])
def test_different_frozen_encoder_in_either_checkpoint_is_rejected(checkpoint_pair, component):
    config, paths, teacher_saved, detector_saved = checkpoint_pair
    index = ("teacher", "detector").index(component)
    saved = deepcopy((teacher_saved, detector_saved)[index])
    saved["state_dict"]["encoder.weight"][0] += 1
    torch.save(saved, paths[index])
    with pytest.raises(ValueError, match="different frozen encoder"):
        evaluation.load_models(config, *paths, device="cpu")


@pytest.mark.parametrize("field,value,message", [
    ("stage", "predictor", "full teacher"),
    ("foresight_format", "old", "full teacher"),
    ("alignment", "causal", "centered-window"),
    ("bins", 5, "geometry or representation differs"),
    ("window_us", 100000, "window_us differs"),
    ("activity_threshold", 2, "activity_threshold differs"),
])
def test_teacher_checkpoint_stage_and_centered_event_protocol_are_verified(
        checkpoint_pair, field, value, message):
    config, paths, saved, _ = checkpoint_pair
    saved = deepcopy(saved)
    if field in ("stage", "foresight_format"):
        saved[field] = value
    else:
        saved["input_spec"]["events"][field] = value
    torch.save(saved, paths[0])
    with pytest.raises(ValueError, match=message):
        evaluation.load_models(config, *paths, device="cpu")


def test_detector_feature_preprocessing_mismatch_is_rejected(checkpoint_pair):
    config, paths, _, saved = checkpoint_pair
    saved = deepcopy(saved)
    saved["input_spec"]["preprocessing"] = "different-normalization"
    torch.save(saved, paths[1])
    with pytest.raises(ValueError, match="preprocessing protocol differs"):
        evaluation.load_models(config, *paths, device="cpu")


@pytest.mark.parametrize("field,value", [("keyframe_stride", 1), ("keyframe_phase", 1)])
def test_teacher_checkpoint_must_use_original_phase_zero_5hz(checkpoint_pair, field, value):
    config, paths, saved, _ = checkpoint_pair
    saved = deepcopy(saved)
    saved["input_spec"][field] = value
    torch.save(saved, paths[0])
    with pytest.raises(ValueError, match="phase-zero 5 Hz"):
        evaluation.load_models(config, *paths, device="cpu")


@pytest.mark.parametrize("field,value", [("coordinates", "rectified"),
                                         ("representation", "different-voxel"),
                                         ("input_size", [64, 128])])
def test_teacher_checkpoint_event_geometry_matches_architecture(checkpoint_pair, field, value):
    config, paths, saved, _ = checkpoint_pair
    saved = deepcopy(saved)
    saved["input_spec"]["events"][field] = value
    torch.save(saved, paths[0])
    with pytest.raises(ValueError, match="geometry or representation differs"):
        evaluation.load_models(config, *paths, device="cpu")


@pytest.mark.parametrize("field,value", [("task", "forecasting"), ("prediction_ms", 50),
                                         ("keyframe_stride", 1), ("keyframe_phase", 1),
                                         ("train_phases", [0, 1, 2, 3])])
def test_detector_checkpoint_must_be_current_frame_and_use_5hz_training(checkpoint_pair, field, value):
    config, paths, _, saved = checkpoint_pair
    saved = deepcopy(saved)
    section = "training_spec" if field == "train_phases" else "input_spec"
    saved[section][field] = value
    torch.save(saved, paths[1])
    with pytest.raises(ValueError, match="current-frame phase-zero 5 Hz"):
        evaluation.load_models(config, *paths, device="cpu")


def test_teacher_weights_load_strictly(checkpoint_pair):
    config, paths, saved, _ = checkpoint_pair
    saved = deepcopy(saved)
    saved["state_dict"]["teacher.unexpected"] = torch.ones(1)
    torch.save(saved, paths[0])
    with pytest.raises(RuntimeError, match="Unexpected key"):
        evaluation.load_models(config, *paths, device="cpu")


@pytest.mark.parametrize("kwargs", [{"split": "train"}, {"batch_size": 0},
                                    {"num_workers": -1}, {"max_samples": 0}])
def test_invalid_evaluation_request_fails_before_models_are_loaded(monkeypatch, tmp_path, kwargs):
    def fail(*args, **kwargs):
        raise AssertionError("Input validation must happen before loading weights")

    monkeypatch.setattr(evaluation, "load_models", fail)
    with pytest.raises(ValueError):
        evaluation.evaluate(tiny_config(tmp_path), "teacher.ckpt", "detector.ckpt",
                            output=tmp_path / "metrics.json", device="cpu", **kwargs)
