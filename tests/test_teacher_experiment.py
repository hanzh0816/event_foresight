"""Experiment orchestration checks without CUDA, DSEC, or actual training."""

import argparse
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_teacher_experiment.py"
spec = importlib.util.spec_from_file_location("teacher_experiment", SCRIPT)
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


def checkpoint(output, stage, *, epoch=19, completed=20, budget=20, phases=(0, 1, 2, 3)):
    directory = output / stage / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    saved = {"stage": stage, "epoch": epoch, "global_step": 10,
             "config": {"optimization": {"epochs": budget, "max_steps": -1},
                        "runtime": {"limit_train_batches": 1.0},
                        "data": {"task": "current_frame", "train_phases": list(phases),
                                 "val_phases": list(phases)}},
             "loops": {"fit_loop": {"epoch_progress": {"current": {"completed": completed}}}}}
    for name in ("last", "best"):
        torch.save(saved, directory / f"{name}.ckpt")
    return directory / "last.ckpt"


def report(output, split):
    payload = {"metadata": {"split": split, "limited": False, "num_samples": 4},
               "variants": {}}
    for variant in ("dino_current", "teacher_raw", "anchor_persistence", "teacher_active_anchor"):
        payload["variants"][variant] = {"overall": {"metrics": {"AP": 0.1}},
                                          "phases": {str(value): {} for value in (0, 50, 100, 150)}}
    path = output / f"metrics_{split}.json"
    path.write_text(json.dumps(payload))
    return path


class FakeProcess:
    pid = 987654321

    def __init__(self, returncodes):
        self.returncodes = iter(returncodes)
        self.returncode = None
        self.polls = 0

    def poll(self):
        self.polls += 1
        self.returncode = next(self.returncodes, self.returncode)
        return self.returncode


def args(output, *, resume=False, teacher_gpu="3", detector_gpu="3", teacher_config=None,
         detector_checkpoint=None):
    return argparse.Namespace(output_dir=output, teacher_gpu=teacher_gpu, detector_gpu=detector_gpu,
                              teacher_config=teacher_config, detector_checkpoint=detector_checkpoint,
                              resume=resume)


def external_detector(output, *, completed=20, phases=(0,)):
    from foresight.models.checkpoints import TRAINING_FORMAT
    last = checkpoint(output, "detector", completed=completed, phases=phases)
    saved = torch.load(last, weights_only=False)
    saved.update(foresight_format=TRAINING_FORMAT,
                 state_dict={"encoder.weight": torch.ones(2), "detector.weight": torch.ones(2)},
                 input_spec={"task": "current_frame", "keyframe_stride": 4, "keyframe_phase": 0},
                 detector_architecture={"feature_dim": 2}, encoder_architecture={"feature_dim": 2})
    torch.save(saved, last)
    # The selected best checkpoint legitimately precedes completed training.
    saved["epoch"] = 13
    saved["loops"]["fit_loop"]["epoch_progress"]["current"]["completed"] = 13
    best = last.with_name("best.ckpt")
    torch.save(saved, best)
    return best


def test_nonzero_training_exit_keeps_waiting_for_independent_job(tmp_path):
    checkpoint(tmp_path, "detector")
    teacher, detector = FakeProcess([7]), FakeProcess([None, None, 0])
    state = {"jobs": {"teacher": {}, "detector": {}}}
    jobs = {"teacher": (teacher, io.StringIO()), "detector": (detector, io.StringIO())}
    experiment.wait_training(jobs, state, tmp_path, lambda: None, sleep=lambda _: None)
    assert detector.polls == 3
    assert not jobs
    assert state["jobs"]["teacher"]["status"] == "failed"
    assert state["jobs"]["detector"]["status"] == "completed"


def test_zero_exit_with_short_training_is_not_success(tmp_path):
    checkpoint(tmp_path, "teacher", epoch=2, completed=3)
    record = {}
    experiment.finish_training(record, 0, tmp_path, "teacher")
    assert record["status"] == "failed"
    assert "did not reach epoch" in record["error"]


def test_zero_exit_requires_complete_twentieth_epoch(tmp_path):
    checkpoint(tmp_path, "teacher", epoch=19, completed=19)
    record = {}
    experiment.finish_training(record, 0, tmp_path, "teacher")
    assert record["status"] == "failed"
    assert "only 19 full epochs" in record["error"]
    checkpoint(tmp_path, "teacher", epoch=20, completed=20)
    experiment.finish_training(record, 0, tmp_path, "teacher")
    assert record["status"] == "completed"


@pytest.mark.parametrize("changed", [
    {"runtime": {"limit_train_batches": 1}},
    {"runtime": {"limit_train_batches": 0.5}},
    {"data": {"task": "forecast", "train_phases": [0]}},
])
def test_formal_checkpoint_rejects_partial_batches_and_wrong_data_protocol(tmp_path, changed):
    path = checkpoint(tmp_path, "teacher")
    saved = torch.load(path, weights_only=False)
    saved["config"].update(changed)
    torch.save(saved, path)
    with pytest.raises(ValueError):
        experiment.checkpoint_summary(path, "teacher")


def test_resume_distinguishes_partial_last_epoch_from_completed(tmp_path):
    path = checkpoint(tmp_path, "teacher", epoch=19, completed=19)
    summary, resume = experiment.resume_training_plan("teacher", tmp_path, {"status": "running"})
    assert summary is None and resume == path
    checkpoint(tmp_path, "teacher", epoch=19, completed=20)
    summary, resume = experiment.resume_training_plan("teacher", tmp_path, {"status": "running"})
    assert summary["completed_epochs"] == 20 and resume is None


def test_resume_rejects_changed_recipe_and_missing_recovery_checkpoint(tmp_path):
    checkpoint(tmp_path, "teacher", budget=40)
    with pytest.raises(ValueError, match="exactly 20 epochs"):
        experiment.resume_training_plan("teacher", tmp_path, {})
    (tmp_path / "detector").mkdir()
    (tmp_path / "detector/config_train.yaml").write_text("stage: detector\n")
    with pytest.raises(FileNotFoundError, match="no last.ckpt"):
        experiment.resume_training_plan("detector", tmp_path, {})


def test_full_run_evaluates_only_after_both_trainings_and_resumes_without_rerun(tmp_path, monkeypatch):
    output = tmp_path / "experiment"
    calls = []

    def launch(command, gpu, log):
        assert gpu == "3"
        if command[2] == "foresight.train":
            stage = Path(command[command.index("--output-dir") + 1]).name
            checkpoint(output, stage)
            calls.append(stage)
        else:
            assert set(calls[:2]) == {"teacher", "detector"}
            split = command[command.index("--split") + 1]
            report(output, split)
            calls.append(split)
        return FakeProcess([0]), io.StringIO()

    monkeypatch.setattr(experiment, "launch", launch)
    assert experiment.run(args(output)) == 0
    state = json.loads((output / "status.json").read_text())
    assert state["status"] == "completed"
    assert calls == ["teacher", "detector", "val", "test"]
    with pytest.raises(FileExistsError):
        experiment.run(args(output))
    assert experiment.run(args(output, resume=True)) == 0
    assert calls == ["teacher", "detector", "val", "test"]


def test_failure_retains_other_checkpoint_and_does_not_evaluate(tmp_path, monkeypatch):
    output = tmp_path / "experiment"
    calls = []

    def launch(command, gpu, log):
        assert command[2] == "foresight.train"
        stage = Path(command[command.index("--output-dir") + 1]).name
        calls.append(stage)
        if stage == "detector":
            checkpoint(output, stage)
        return FakeProcess([1 if stage == "teacher" else 0]), io.StringIO()

    monkeypatch.setattr(experiment, "launch", launch)
    with pytest.raises(RuntimeError, match="Training failed"):
        experiment.run(args(output))
    state = json.loads((output / "status.json").read_text())
    assert state["status"] == "failed"
    assert state["jobs"]["detector"]["status"] == "completed"
    assert calls == ["teacher", "detector"]


def test_resume_rejects_live_child(tmp_path, monkeypatch):
    payload = {"jobs": {"teacher": {"pid": 123, "process_start_ticks": "456"}}}
    (tmp_path / "status.json").write_text(json.dumps(payload))
    monkeypatch.setattr(experiment, "process_identity", lambda pid: "456")
    with pytest.raises(RuntimeError, match="still alive"):
        experiment.run(args(tmp_path, resume=True))


def test_evaluation_requires_full_four_phase_report(tmp_path):
    path = report(tmp_path, "val")
    assert experiment.check_evaluation(path, "val")["num_samples"] == 4
    data = json.loads(path.read_text())
    del data["variants"]["teacher_raw"]["phases"]["150"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="all four"):
        experiment.check_evaluation(path, "val")


@pytest.mark.parametrize("phases", [(0,), (0, 1, 2, 3)])
def test_external_detector_requires_completed_last_but_allows_earlier_best(tmp_path, phases):
    best = external_detector(tmp_path, completed=19, phases=phases)
    with pytest.raises(experiment.UnfinishedTraining, match="only 19 full epochs"):
        experiment.external_detector_identity(best)
    external_detector(tmp_path, phases=phases)
    identity = experiment.external_detector_identity(best)
    assert identity["checkpoint"]["epoch"] == 13
    assert identity["completion_checkpoint"]["completed_epochs"] == 20
    assert identity["sha256"] == experiment.file_sha256(best)
    best.with_name("last.ckpt").unlink()
    with pytest.raises(FileNotFoundError):
        experiment.external_detector_identity(best)


@pytest.mark.parametrize("change", ["format", "stage", "weights", "protocol", "recipe", "architecture",
                                    "partial_validation", "event_conditioned"])
def test_external_detector_rejects_incompatible_or_partial_checkpoints(tmp_path, change):
    best = external_detector(tmp_path)
    for path in (best, best.with_name("last.ckpt")):
        saved = torch.load(path, weights_only=False)
        if change == "format":
            saved["foresight_format"] = "old"
        elif change == "stage":
            saved["stage"] = "teacher"
        elif change == "weights":
            saved["state_dict"].pop("encoder.weight")
        elif change == "protocol":
            saved["input_spec"]["keyframe_phase"] = 1
        elif change == "recipe":
            saved["config"]["runtime"]["limit_train_batches"] = 1
        elif change == "partial_validation":
            saved["config"]["runtime"]["limit_val_batches"] = 0.5
        elif change == "event_conditioned":
            saved["config"]["model"] = {"event": {"enabled": True}}
        else:
            saved.pop("detector_architecture")
        torch.save(saved, path)
    with pytest.raises(ValueError):
        experiment.external_detector_identity(best)


def test_reuse_detector_trains_only_teacher_and_evaluates_on_first_gpu(tmp_path, monkeypatch):
    detector = external_detector(tmp_path / "previous")
    output = tmp_path / "experiment"
    teacher_config = tmp_path / "new_teacher.yaml"
    teacher_config.write_text(f"extends: {experiment.ROOT / 'configs/teacher.yaml'}\n")
    calls = []

    def launch(command, gpu, log):
        assert command[command.index("--config") + 1] == str(teacher_config)
        if command[2] == "foresight.train":
            assert gpu == "3,5"
            assert Path(command[command.index("--output-dir") + 1]).name == "teacher"
            checkpoint(output, "teacher")
            calls.append("teacher")
        else:
            assert gpu == "3"
            assert calls[0] == "teacher"
            assert command[command.index("--detector-checkpoint") + 1] == str(detector)
            split = command[command.index("--split") + 1]
            report(output, split)
            calls.append(split)
        return FakeProcess([0]), io.StringIO()

    monkeypatch.setattr(experiment, "launch", launch)
    options = args(output, teacher_config=teacher_config, teacher_gpu="3, 5", detector_gpu=None,
                   detector_checkpoint=detector)
    assert experiment.run(options) == 0
    assert calls == ["teacher", "val", "test"]
    state = json.loads((output / "status.json").read_text())
    assert state["jobs"]["detector"]["reused"] is True
    assert state["jobs"]["detector"]["path"] == str(detector)
    assert state["jobs"]["evaluate_val"]["gpu"] == "3"
    options.resume = True
    assert experiment.run(options) == 0
    assert calls == ["teacher", "val", "test"]


@pytest.mark.parametrize("change", ["teacher_path", "teacher_contents", "inherited_contents",
                                    "detector_path", "detector_weights", "detector_completion"])
def test_resume_pins_teacher_config_and_reused_detector_identity(tmp_path, monkeypatch, change):
    detector = external_detector(tmp_path / "previous")
    config = tmp_path / "teacher.yaml"
    parent = tmp_path / "base.yaml"
    parent.write_text("stage: teacher\n")
    config.write_text("extends: base.yaml\n")
    inputs = {"teacher_config": experiment.config_identity(config),
              "detector_checkpoint": experiment.external_detector_identity(detector)}
    output = tmp_path / "experiment"
    output.mkdir()
    original_status = json.dumps({"status": "failed", "jobs": {}, "inputs": inputs})
    (output / "status.json").write_text(original_status)
    if change == "teacher_path":
        replacement = tmp_path / "renamed.yaml"
        replacement.write_text(config.read_text())
        config = replacement
    elif change == "teacher_contents":
        config.write_text("extends: base.yaml\noptimization: {lr: 0.01}\n")
    elif change == "inherited_contents":
        parent.write_text("stage: teacher\noptimization: {lr: 0.01}\n")
    elif change == "detector_path":
        detector = external_detector(tmp_path / "another")
    else:
        changed_path = detector if change == "detector_weights" else detector.with_name("last.ckpt")
        saved = torch.load(changed_path, weights_only=False)
        saved["state_dict"]["detector.weight"].zero_()
        torch.save(saved, changed_path)
    monkeypatch.setattr(experiment, "launch", lambda *args: pytest.fail("changed inputs must not launch"))
    with pytest.raises(ValueError, match="inputs changed"):
        experiment.run(args(output, resume=True, teacher_config=config,
                            detector_checkpoint=detector, detector_gpu=None))
    assert (output / "status.json").read_text() == original_status


def test_cli_detector_gpu_is_only_required_for_new_detector(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="detector-gpu is required"):
        experiment.run(args(tmp_path / "new", detector_gpu=None))
    captured = []
    monkeypatch.setattr(experiment, "run", lambda options: captured.append(options) or 0)
    assert experiment.main(["--output-dir", str(tmp_path), "--teacher-gpu", "3,5",
                            "--detector-checkpoint", "previous/best.ckpt"]) == 0
    assert captured[0].detector_gpu is None
    assert captured[0].teacher_config == experiment.ROOT / "configs/teacher.yaml"


def test_direct_script_resolves_project_without_pythonpath_or_working_directory(tmp_path):
    detector = external_detector(tmp_path / "previous", completed=19)
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    # Isolated mode excludes cwd, user site and PYTHON* environment settings.
    # An incomplete external checkpoint stops before any training is launched.
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--output-dir", str(tmp_path / "experiment"),
         "--teacher-gpu", "3", "--detector-checkpoint", str(detector)],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0
    assert "UnfinishedTraining" in result.stderr
    assert "only 19 full epochs completed" in result.stderr
    assert "ModuleNotFoundError" not in result.stderr
