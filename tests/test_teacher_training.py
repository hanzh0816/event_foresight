"""Current-frame teacher optimization and detector isolation without model assets."""

from copy import deepcopy
from types import SimpleNamespace

from lightning.pytorch import Callback, Trainer
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import yaml

from foresight.config import load_config
from foresight.models.checkpoints import TRAINING_FORMAT
from foresight.training.detector import DetectorTask
from foresight.training.teacher import TeacherTask, teacher_losses


class TinyEncoder(nn.Module):
    image_size = (14, 28)
    grid_size = (1, 2)
    feature_dim = 8
    feature_space = "tiny-current-dino"
    architecture = dict(model="tiny-encoder", image_size=[14, 28], feature_dim=8)

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 8)
        self.dropout = nn.Dropout(0.5)
        self.seen = []

    def forward(self, rgb):
        self.seen.append((rgb.detach().clone(), torch.is_grad_enabled()))
        pixels = F.adaptive_avg_pool2d(rgb, self.grid_size).flatten(2).transpose(1, 2)
        return self.dropout(self.projection(pixels))


class TinyTeacher(nn.Module):
    architecture = dict(model="tiny-event-teacher", feature_dim=8)

    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(4, 8, 1)
        self.seen = []

    def forward(self, events):
        self.seen.append(events.detach().clone())
        features = F.adaptive_avg_pool2d(self.projection(events), (1, 2))
        return features.flatten(2).transpose(1, 2)


def recipe(tmp_path, stage="teacher"):
    return dict(
        stage=stage, output_dir=str(tmp_path),
        data=dict(task="current_frame", image_size=[14, 28], batch_size=2, num_workers=0,
                  train_phases=[0], val_phases=[0], event_bins=2,
                  sample_history_frames=1, context_frames=1),
        model=dict(encoder_checkpoint="unused.pt", event=dict(enabled=stage == "teacher",
                                                             input_size=[16, 32])),
        optimization=dict(lr=1e-3, weight_decay=0, scheduler="constant", accumulation_steps=1,
                          max_steps=2, epochs=3, activation_checkpointing=False),
        teacher_loss=dict(beta=1., cosine_weight=0.2, active_weight=1.),
        runtime=dict(seed=42, precision="32-true", log_every=1),
    )


def sample(index):
    rng = torch.Generator().manual_seed(index)
    return dict(current_rgb=torch.randn(3, 14, 28, generator=rng),
                centered_events=torch.randn(4, 2, 4, generator=rng),
                event_activity=torch.tensor([True, index % 2 == 0]))


def batch():
    return next(iter(DataLoader([sample(1), sample(2)], batch_size=2)))


class TinyTeacherTask(TeacherTask):
    def train_dataloader(self):
        return DataLoader([sample(index) for index in range(4)], batch_size=2, shuffle=False)


def cpu_trainer(tmp_path, max_steps=2, **kwargs):
    return Trainer(
        accelerator="cpu", devices=1, max_epochs=3, max_steps=max_steps,
        logger=False, enable_checkpointing=False, enable_progress_bar=False,
        enable_model_summary=False, num_sanity_val_steps=0, limit_val_batches=0,
        default_root_dir=tmp_path, **kwargs,
    )


def test_teacher_supervision_freezes_dino_and_rgb_never_enters_teacher(tmp_path, monkeypatch):
    task = TeacherTask(recipe(tmp_path), encoder=TinyEncoder(), teacher=TinyTeacher())
    task.train()
    inputs = batch()
    inputs["current_rgb"].requires_grad_(True)
    inputs["centered_events"].requires_grad_(True)
    original_forward = task.teacher.forward

    def teacher_after_target(events):
        assert task.encoder.seen and task.encoder.seen[-1][1] is False
        return original_forward(events)

    monkeypatch.setattr(task.teacher, "forward", teacher_after_target)
    losses = task.feature_outputs(inputs)
    first_prediction = task(inputs["centered_events"]).detach().clone()
    modified = dict(inputs, current_rgb=inputs["current_rgb"] + 10)
    changed_losses = task.feature_outputs(modified)
    torch.testing.assert_close(first_prediction, task(inputs["centered_events"]), atol=0, rtol=0)
    assert not torch.equal(losses["total"], changed_losses["total"])
    losses["total"].backward()
    assert not task.encoder.training and task.teacher.training
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in task.encoder.parameters())
    assert all(parameter.grad is not None and parameter.grad.isfinite().all()
               and parameter.grad.abs().sum() > 0 for parameter in task.teacher.parameters())
    assert inputs["current_rgb"].grad is None
    assert inputs["centered_events"].grad.abs().sum() > 0
    assert all(torch.equal(seen, inputs["centered_events"].detach()) for seen in task.teacher.seen)
    grouped = {id(parameter) for group in task.configure_optimizers().param_groups for parameter in group["params"]}
    assert grouped == {id(parameter) for parameter in task.teacher.parameters()}


def test_teacher_loss_normalizes_full_and_active_terms_per_sample():
    prediction = torch.zeros(2, 3, 2, requires_grad=True)
    target = torch.tensor([[[1., 1.], [3., 3.], [5., 5.]],
                           [[2., 2.], [4., 4.], [6., 6.]]], requires_grad=True)
    activity = torch.tensor([[True, False, False], [True, True, False]])
    result = teacher_losses(prediction, target, activity, cosine_weight=0, active_weight=2)
    torch.testing.assert_close(result["full"], torch.tensor(3.))
    torch.testing.assert_close(result["active"], torch.tensor((0.5 + (1.5 + 3.5) / 2) / 2))
    torch.testing.assert_close(result["total"], torch.tensor(6.))
    torch.testing.assert_close(result["all_l1"], torch.tensor(3.5))
    torch.testing.assert_close(result["active_l1"], torch.tensor((1. + (2. + 4.) / 2) / 2))
    torch.testing.assert_close(result["active_fraction"], torch.tensor(0.5))
    result["total"].backward()
    assert target.grad is None
    assert prediction.grad.isfinite().all() and prediction.grad.abs().sum() > 0
    # Dense regression remains present even outside the activity mask.
    assert prediction.grad[~activity].abs().sum() > 0


def test_teacher_empty_activity_keeps_dense_supervision_and_zero_active_gradient():
    prediction = torch.randn(2, 3, 8, requires_grad=True)
    target = torch.randn_like(prediction, requires_grad=True)
    result = teacher_losses(prediction, target, torch.zeros(2, 3, dtype=torch.bool))
    assert all(torch.isfinite(value) for value in result.values())
    assert result["active"].item() == result["active_l1"].item() == result["active_cosine"].item() == 0
    torch.testing.assert_close(result["total"], result["full"])
    result["active"].backward(retain_graph=True)
    assert prediction.grad is not None and torch.count_nonzero(prediction.grad) == 0
    result["total"].backward()
    assert prediction.grad.abs().sum() > 0 and target.grad is None


def test_teacher_loss_cosine_direction_and_shape_contract():
    prediction = torch.tensor([[[1., 0.], [-1., 0.]]])
    target = torch.tensor([[[1., 0.], [1., 0.]]])
    result = teacher_losses(prediction, target, torch.tensor([[False, True]]),
                            cosine_weight=0.2, active_weight=1)
    assert result["all_cosine"].item() == 1
    assert result["active_cosine"].item() == 2
    torch.testing.assert_close(result["full"], torch.tensor(0.375 + 0.2))
    torch.testing.assert_close(result["active"], torch.tensor(0.75 + 0.4))
    with pytest.raises(ValueError, match="matching"):
        teacher_losses(prediction, target, torch.ones(1, 2, 1))


def test_teacher_validation_weights_short_batch_and_records_feature_protocol(tmp_path):
    task = TeacherTask(recipe(tmp_path), encoder=TinyEncoder(), teacher=TinyTeacher()).eval()
    task._trainer = SimpleNamespace(global_rank=0, global_step=7)
    task._log_validation_report = lambda: None
    inputs = [batch(), next(iter(DataLoader([sample(3)], batch_size=1)))]
    expected = 0
    task.on_validation_epoch_start()
    with torch.no_grad():
        for index, items in enumerate(inputs):
            expected += task.feature_outputs(items)["total"].item() * len(items["current_rgb"])
            task.validation_step(items, index)
    task.on_validation_epoch_end()
    assert task.last_report["metrics"]["prediction_loss"] == pytest.approx(expected / 3)
    assert task.last_report["metadata"]["num_samples"] == 3
    assert task.last_report["metadata"]["phases"] == [0]
    assert task.last_report["metadata"]["feature_source"] == "centered_events_to_current_dino"
    assert task.last_report["metadata"]["input_spec"] == task.input_spec
    assert task.last_validation_step == 7


def test_actual_lightning_teacher_checkpoint_restores_optimizer_and_protocol(tmp_path):
    torch.manual_seed(30)
    task = TinyTeacherTask(recipe(tmp_path), encoder=TinyEncoder(), teacher=TinyTeacher())
    frozen = deepcopy(task.encoder.state_dict())
    trainer = cpu_trainer(tmp_path)
    trainer.fit(task)
    path = tmp_path / "teacher.ckpt"
    trainer.save_checkpoint(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["foresight_format"] == TRAINING_FORMAT and payload["stage"] == "teacher"
    assert payload["global_step"] == 2
    assert payload["teacher_architecture"] == task.teacher.architecture
    assert payload["encoder_architecture"] == task.encoder.architecture
    assert payload["input_spec"]["prediction_ms"] == 0
    assert payload["input_spec"]["events"]["window_us"] == 50000
    assert payload["input_spec"]["events"]["alignment"] == "centered-half-open"
    assert payload["training_spec"]["train_phases"] == [0]
    assert all(int(state["step"]) == 2 for state in payload["optimizer_states"][0]["state"].values())

    class CaptureRestored(Callback):
        def on_train_start(self, trainer, pl_module):
            self.optimizer = deepcopy(trainer.optimizers[0].state_dict())
            self.weights = deepcopy(pl_module.state_dict())

    capture = CaptureRestored()
    restored = TinyTeacherTask(recipe(tmp_path), encoder=TinyEncoder(), teacher=TinyTeacher())
    resumed = cpu_trainer(tmp_path, max_steps=3, callbacks=[capture])
    resumed.fit(restored, ckpt_path=path)
    for key, value in payload["state_dict"].items():
        torch.testing.assert_close(capture.weights[key], value, atol=0, rtol=0)
    for key, saved in payload["optimizer_states"][0]["state"].items():
        for field, value in saved.items():
            torch.testing.assert_close(capture.optimizer["state"][key][field], value, atol=0, rtol=0)
    assert resumed.global_step == 3
    assert all(int(state["step"]) == 3 for state in resumed.optimizers[0].state.values())
    assert all(torch.equal(restored.encoder.state_dict()[key], value) for key, value in frozen.items())
    assert any(not torch.equal(value, payload["state_dict"][f"teacher.{key}"])
               for key, value in restored.teacher.state_dict().items())


@pytest.mark.parametrize("field,bad,match", [
    ("teacher_architecture", {}, "Teacher architecture"),
    ("encoder_architecture", {}, "encoder architecture"),
    ("input_spec", {}, "protocol"),
    ("training_spec", {}, "batch"),
    ("stage", "predictor", "different training stage"),
])
def test_teacher_resume_rejects_changed_contracts(tmp_path, field, bad, match):
    task = TeacherTask(recipe(tmp_path), encoder=TinyEncoder(), teacher=TinyTeacher())
    payload = {}
    task.on_save_checkpoint(payload)
    task.on_load_checkpoint(payload)
    payload[field] = bad
    with pytest.raises(ValueError, match=match):
        task.on_load_checkpoint(payload)


def test_current_frame_detector_updates_only_head_and_ignores_event_fields(tmp_path):
    class Criterion(nn.Module):
        def forward(self, output, targets, sync_num_boxes=False):
            assert sync_num_boxes
            return {"loss": (output - 1).square().mean()}

    task = DetectorTask(recipe(tmp_path, "detector"), encoder=TinyEncoder(),
                        detector=nn.Linear(8, 1), criterion=Criterion())
    task.log = lambda *args, **kwargs: None
    task.train()
    inputs = batch()
    inputs["current_rgb"].requires_grad_(True)
    inputs["centered_events"].requires_grad_(True)
    inputs["targets"] = [{}, {}]
    inputs["future_rgb_target"] = inputs["current_rgb"] + 100
    original_encoder = deepcopy(task.encoder.state_dict())
    original_head = deepcopy(task.detector.state_dict())
    optimizer = task.configure_optimizers()
    task.training_step(inputs, 0).backward()
    optimizer.step()
    torch.testing.assert_close(task.encoder.seen[-1][0], inputs["current_rgb"].detach())
    assert not task.encoder.training and task.detector.training
    assert inputs["current_rgb"].grad is None and inputs["centered_events"].grad is None
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in task.encoder.parameters())
    assert all(torch.equal(task.encoder.state_dict()[key], value) for key, value in original_encoder.items())
    assert any(not torch.equal(task.detector.state_dict()[key], value) for key, value in original_head.items())
    assert not hasattr(task, "forecaster") and not hasattr(task, "teacher")


def test_teacher_and_detector_recipes_use_sparse_current_frames_and_twenty_epochs(tmp_path, monkeypatch):
    monkeypatch.setenv("Work", str(tmp_path))
    teacher = load_config("configs/teacher.yaml")
    detector = load_config("configs/teacher_detector.yaml")
    for config in (teacher, detector):
        assert config["data"]["task"] == "current_frame"
        assert config["data"]["train_phases"] == [0]
        assert config["optimization"]["epochs"] == 20
        assert config["optimization"]["max_steps"] == -1
        assert not config["model"].get("predictor_checkpoint")
        assert not config["model"].get("rgb_checkpoint")
        assert not config["model"].get("detector_checkpoint")
    assert teacher["stage"] == "teacher" and teacher["model"]["event"]["enabled"]
    assert teacher["model"]["event"]["output_stride"] == 16
    assert detector["stage"] == "detector" and not detector["model"]["event"]["enabled"]
    assert detector["optimization"]["accumulation_steps"] == 1
    changed = deepcopy(detector)
    changed["optimization"]["accumulation_steps"] = 2
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError, match="accumulation_steps=1"):
        load_config(path)
