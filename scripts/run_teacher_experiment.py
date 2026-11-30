"""Run both 20-epoch training jobs, then paired teacher detection evaluation.

GPU assignment is explicit. Check availability and peak memory before launching
two jobs on the same device; this script never selects or evicts other jobs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
EPOCHS = 20


class UnfinishedTraining(ValueError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def process_identity(pid):
    """Linux start ticks distinguish a surviving child from a reused PID."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def live_record(record):
    pid, identity = record.get("pid"), record.get("process_start_ticks")
    return bool(pid and identity and process_identity(pid) == identity)


def training_command(stage, output, resume_checkpoint=None):
    recipe = "teacher.yaml" if stage == "teacher" else "teacher_detector.yaml"
    command = [sys.executable, "-m", "foresight.train", "--config", str(ROOT / "configs" / recipe),
               "--output-dir", str(output / stage)]
    if resume_checkpoint is not None:
        command.extend(["--resume", str(resume_checkpoint)])
    return command


def evaluation_command(split, output):
    return [sys.executable, "-m", "foresight.evaluate_teacher", "--config", str(ROOT / "configs/teacher.yaml"),
            "--teacher-checkpoint", str(output / "teacher/checkpoints/best.ckpt"),
            "--detector-checkpoint", str(output / "detector/checkpoints/best.ckpt"),
            "--split", split, "--output", str(output / f"metrics_{split}.json")]


def checkpoint_summary(path, stage):
    """Inspect a checkpoint produced by this experiment, not an external asset."""
    import torch
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    config = saved.get("config", {})
    options = config.get("optimization", {})
    if saved.get("stage") != stage:
        raise ValueError(f"{path}: checkpoint stage differs from {stage}")
    if options.get("epochs") != EPOCHS or options.get("max_steps", -1) != -1:
        raise ValueError(f"{path}: expected exactly {EPOCHS} epochs without a step limit")
    train_limit = config.get("runtime", {}).get("limit_train_batches", 1.0)
    if type(train_limit) is not float or train_limit != 1.0:
        raise ValueError(f"{path}: formal training requires limit_train_batches=1.0")
    data = config.get("data", {})
    if data.get("task") != "current_frame" or data.get("train_phases") != [0]:
        raise ValueError(f"{path}: expected current-frame training on global phase zero")
    epoch = saved.get("epoch", -1)
    if epoch < EPOCHS - 1 or saved.get("global_step", 0) < 1:
        raise UnfinishedTraining(f"{path}: training did not reach epoch {EPOCHS}")
    completed = saved.get("loops", {}).get("fit_loop", {}).get("epoch_progress", {}).get("current", {}).get("completed", 0)
    if completed < EPOCHS:
        raise UnfinishedTraining(f"{path}: only {completed} full epochs completed; expected {EPOCHS}")
    return {"path": str(path), "epoch": epoch, "global_step": saved["global_step"],
            "completed_epochs": completed, "epochs": EPOCHS, "max_steps": -1}


def finish_training(record, returncode, output, stage):
    record.update(returncode=returncode, ended_at=now())
    if returncode:
        record.update(status="failed", error=f"Training exited with code {returncode}")
        return
    try:
        record["checkpoint"] = checkpoint_summary(output / stage / "checkpoints/last.ckpt", stage)
        if not (output / stage / "checkpoints/best.ckpt").is_file():
            raise FileNotFoundError(f"{stage}: best.ckpt is missing")
        record.update(status="completed", error=None)
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")


def refresh_progress(record, output, stage):
    path = output / stage / "metrics_val.json"
    if path.is_file():
        try:
            report = json.loads(path.read_text())
            metadata = report.get("metadata", {})
            record["last_validation"] = {
                key: metadata[key] for key in ("epoch", "global_step", "num_samples", "recorded_at_utc")
                if key in metadata}
            record["last_validation"]["metrics"] = report.get("metrics", {})
        except (OSError, ValueError):
            pass  # The process handle, not a partially written log, determines state.


def resume_training_plan(stage, output, previous):
    last = output / stage / "checkpoints/last.ckpt"
    if last.is_file():
        try:
            summary = checkpoint_summary(last, stage)
        except UnfinishedTraining:
            summary = None
        if summary and (previous.get("status") == "completed" or summary["completed_epochs"] >= EPOCHS):
            if not (output / stage / "checkpoints/best.ckpt").is_file():
                raise FileNotFoundError(f"{stage}: completed training has no best.ckpt")
            return summary, None
        return None, last
    if (output / stage / "config_train.yaml").exists():
        raise FileNotFoundError(f"{stage}: interrupted run has no last.ckpt; use a new output directory")
    return None, None


def wait_training(jobs, state, output, save, *, poll_interval=10, sleep=time.sleep):
    """A failed training child never terminates the other independent child."""
    while jobs:
        for stage, (process, log) in list(jobs.items()):
            record = state["jobs"][stage]
            refresh_progress(record, output, stage)
            returncode = process.poll()
            if returncode is not None:
                log.close()
                finish_training(record, returncode, output, stage)
                del jobs[stage]
                print(f"{stage}: {record['status']} (exit={returncode})", flush=True)
        save()
        if jobs:
            sleep(poll_interval)


def check_evaluation(path, split):
    report = json.loads(path.read_text())
    metadata = report.get("metadata", {})
    if metadata.get("split") != split or metadata.get("limited") or metadata.get("num_samples", 0) < 1:
        raise ValueError(f"{path}: missing or incomplete full-split evaluation")
    expected = {"dino_current", "teacher_raw", "anchor_persistence", "teacher_active_anchor"}
    if set(report.get("variants", {})) != expected:
        raise ValueError(f"{path}: evaluation variants differ")
    for name, result in report["variants"].items():
        if result.get("overall", {}).get("metrics", {}).get("AP") is None:
            raise ValueError(f"{path}: {name} has no overall AP")
        if set(result.get("phases", {})) != {"0", "50", "100", "150"}:
            raise ValueError(f"{path}: {name} does not cover all four RGB phases")
    return {"path": str(path), "num_samples": metadata["num_samples"],
            "sample_ids_sha256": metadata.get("sample_ids_sha256")}


def launch(command, gpu, log_path):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")
    env.pop("FORESIGHT_TRAIN_OUTPUT", None)
    log = log_path.open("a", buffering=1)
    log.write(f"\n[{now()}] {json.dumps(command)}\n")
    try:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    except BaseException:
        log.close()
        raise
    return process, log


def run(args):
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    with (output / ".orchestrator.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("An orchestrator already owns this experiment") from error
        status_path = output / "status.json"
        if args.resume:
            state = json.loads(status_path.read_text())
            live = [name for name, record in state.get("jobs", {}).items() if live_record(record)]
            if live:
                raise RuntimeError(f"Existing child processes are still alive: {live}; do not restart them")
            state.setdefault("attempts", []).append({
                "resumed_at": now(), "previous_status": state.get("status"), "previous_pid": state.get("pid")})
        else:
            state = {"created_at": now(), "output_dir": str(output), "jobs": {}, "attempts": []}
        state.update(status="running", pid=os.getpid(), process_start_ticks=process_identity(os.getpid()),
                     started_at=now(), ended_at=None, error=None)
        logs = output / "logs"
        logs.mkdir(exist_ok=True)

        def save():
            state["updated_at"] = now()
            atomic_json(status_path, state)

        save()
        jobs = {}
        try:
            for stage, gpu in (("teacher", args.teacher_gpu), ("detector", args.detector_gpu)):
                previous = state["jobs"].get(stage, {})
                record = {"status": "pending", "gpu": gpu, "started_at": now(), "log": str(logs / f"{stage}.log")}
                state["jobs"][stage] = record
                save()
                try:
                    summary, last = resume_training_plan(stage, output, previous) if args.resume else (None, None)
                    if summary is not None:
                        state["jobs"][stage] = {**previous, "status": "completed", "checkpoint": summary,
                                                 "resumed_as_completed": True}
                        continue
                    command = training_command(stage, output, last)
                    record["command"] = command
                    process, log = launch(command, gpu, Path(record["log"]))
                    record.update(status="running", pid=process.pid, process_start_ticks=process_identity(process.pid))
                    jobs[stage] = (process, log)
                except Exception as error:
                    record.update(status="failed", error=f"{type(error).__name__}: {error}", ended_at=now())
                save()
            wait_training(jobs, state, output, save)
            failed = [name for name in ("teacher", "detector") if state["jobs"][name]["status"] != "completed"]
            if failed:
                raise RuntimeError(f"Training failed: {failed}; independent successful training was retained")
            for split in ("val", "test"):
                name = f"evaluate_{split}"
                previous = state["jobs"].get(name, {})
                metrics = output / f"metrics_{split}.json"
                if args.resume and previous.get("status") == "completed":
                    previous["report"] = check_evaluation(metrics, split)
                    continue
                command = evaluation_command(split, output)
                record = {"status": "pending", "command": command, "gpu": args.teacher_gpu,
                          "started_at": now(), "log": str(logs / f"{name}.log")}
                state["jobs"][name] = record
                save()
                process, log = launch(command, args.teacher_gpu, Path(record["log"]))
                record.update(status="running", pid=process.pid, process_start_ticks=process_identity(process.pid))
                save()
                with log:
                    while process.poll() is None:
                        save()
                        time.sleep(10)
                record.update(returncode=process.returncode, ended_at=now())
                if process.returncode:
                    record.update(status="failed", error=f"Evaluation exited with code {process.returncode}")
                    raise RuntimeError(record["error"])
                try:
                    record["report"] = check_evaluation(metrics, split)
                except Exception as error:
                    record.update(status="failed", error=f"{type(error).__name__}: {error}")
                    raise
                record.update(status="completed")
                save()
            state.update(status="completed", ended_at=now())
            save()
            return 0
        except BaseException as error:
            state.update(status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
                         ended_at=now(), error=f"{type(error).__name__}: {error}")
            # Child process handles remain in status.json. Do not kill independent
            # expensive jobs, and refuse a resume while any child is still alive.
            save()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--teacher-gpu", required=True)
    parser.add_argument("--detector-gpu", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
