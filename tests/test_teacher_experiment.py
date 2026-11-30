"""Experiment orchestration checks without CUDA, DSEC, or actual training."""

import argparse
import importlib.util
import io
import json
from pathlib import Path

import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_teacher_experiment.py"
spec = importlib.util.spec_from_file_location("teacher_experiment", SCRIPT)
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


def checkpoint(output, stage, *, epoch=19, completed=20, budget=20):
    directory = output / stage / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    saved = {"stage": stage, "epoch": epoch, "global_step": 10,
             "config": {"optimization": {"epochs": budget, "max_steps": -1},
                        "runtime": {"limit_train_batches": 1.0},
                        "data": {"task": "current_frame", "train_phases": [0]}},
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


def args(output, *, resume=False):
    return argparse.Namespace(output_dir=output, teacher_gpu="3", detector_gpu="3", resume=resume)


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
    {"data": {"task": "current_frame", "train_phases": [0, 1, 2, 3]}},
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
