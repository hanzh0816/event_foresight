"""Exercise the Lightning adapter and the actual local dashboard files."""

import csv
import json
import multiprocessing
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from lightning.pytorch.utilities.rank_zero import rank_zero_only
import pytest
import requests

from foresight.swanlab_logger import swanlab_session, training_loggers
from foresight.swanlab_store import shared_log_dir


@pytest.fixture(autouse=True)
def isolate_dashboard(tmp_path, monkeypatch):
    monkeypatch.setenv("Work", str(tmp_path))
    monkeypatch.delenv("FORESIGHT_SWANLAB_DIR", raising=False)


def test_dashboard_follows_work_across_hosts(tmp_path, monkeypatch):
    for root in (tmp_path / "first", tmp_path / "other volume"):
        monkeypatch.setenv("Work", str(root))
        assert shared_log_dir() == root / "outputs/swanlog"


@pytest.mark.parametrize("value", [None, "", "relative", "/data/$UNEXPANDED"])
def test_dashboard_requires_valid_work(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("Work")
    else:
        monkeypatch.setenv("Work", value)
    with pytest.raises(ValueError, match="Work"):
        shared_log_dir()


def test_nonzero_rank_never_starts_swanlab(tmp_path, monkeypatch):
    init = Mock()
    monkeypatch.setattr("swanlab.init", init)
    monkeypatch.setattr(rank_zero_only, "rank", 1)
    loggers = training_loggers(tmp_path, "detector")
    with swanlab_session(SimpleNamespace(loggers=loggers)) as logger:
        # Lightning also accesses experiment directly during setup.
        _ = logger.experiment
        logger.log_hyperparams({"config": {}})
        logger.log_metrics({"val_AP": 0.5}, step=0)
        logger.finalize("success")
    init.assert_not_called()


def test_local_run_spans_fit_and_final_validation(tmp_path, monkeypatch):
    init = MagicMock()
    monkeypatch.setattr("swanlab.init", init)
    monkeypatch.setenv("FORESIGHT_SWANLAB_DIR", str(tmp_path / "shared"))
    loggers = training_loggers(tmp_path / "m1", "predictor", tag=lambda key: f"monitor/{key}")
    init.assert_not_called()
    params = {"config": {"optimization": {"lr": 0.0001}}}
    with swanlab_session(SimpleNamespace(loggers=loggers)) as logger:
        logger.log_hyperparams(params)
        logger.log_metrics({"train_loss": 1.5}, step=17)
        logger.finalize("success")
        logger.log_metrics({"val_AP": 0.25}, step=17)
        logger.finalize("success")
        init.return_value.finish.assert_not_called()
    init.assert_called_once()
    options = init.call_args.kwargs
    assert options["mode"] == "local" and options["parallel"] == "none"
    assert options["log_dir"] == str(tmp_path / "shared")
    assert options["name"] == "m1-predictor-v0"
    assert options["settings"]["integration"]["webhook"]["url"] == ""
    run = init.return_value
    run.config.update.assert_called_once_with(params)
    assert [call.args[0] for call in run.log.call_args_list] == [
        {"monitor/train_loss": 1.5}, {"monitor/val_AP": 0.25}]
    assert [call.kwargs["step"] for call in run.log.call_args_list] == [17, 17]
    run.finish.assert_called_once_with()


def test_failure_finishes_once(tmp_path, monkeypatch):
    init = MagicMock()
    monkeypatch.setattr("swanlab.init", init)
    loggers = training_loggers(tmp_path, "predictor")
    with pytest.raises(RuntimeError, match="fit failed"):
        with swanlab_session(SimpleNamespace(loggers=loggers)) as logger:
            logger.log_metrics({"loss": 1.0}, step=1)
            logger.finalize("failed")
            raise RuntimeError("fit failed")
    init.return_value.finish.assert_called_once()
    assert init.return_value.finish.call_args.kwargs["state"] == "crashed"
    assert "fit failed" in init.return_value.finish.call_args.kwargs["error"]


def test_offline_dashboard_readback_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("SWANLAB_LOG_DIR", str(tmp_path / "unused"))
    monkeypatch.setenv("SWANLAB_MODE", "online")
    monkeypatch.setenv("SWANLAB_WEBHOOK", "https://example.invalid/test")
    request = Mock(side_effect=AssertionError("Unexpected HTTP request"))
    monkeypatch.setattr("requests.sessions.Session.request", request)
    folder = tmp_path / "m1"
    for version, step in enumerate((0, 42)):
        csv_logger, logger = training_loggers(folder, "predictor")
        assert logger.version == csv_logger.version == version
        for log in (csv_logger, logger):
            log.log_hyperparams({"config": {"stage": "predictor"}})
            log.log_metrics({"train_loss": 1.25}, step=step)
            log.log_metrics({"val_AP": 0.5}, step=step)
            log.finalize("success")
        with (Path(csv_logger.log_dir) / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert rows[0]["train_loss"] == "1.25" and rows[1]["val_AP"] == "0.5"

    from swanboard.db.models import Experiment, Tag

    root = tmp_path / "outputs/swanlog"
    assert (root / "runs.swanlab").is_file()
    runs = list(Experiment.select().order_by(Experiment.id))
    assert [run.name for run in runs] == ["m1-predictor-v0", "m1-predictor-v1"]
    for run, step in zip(runs, (0, 42)):
        assert run.status == 1
        for name, expected in (("train_loss", 1.25), ("val_AP", 0.5)):
            tag = Tag.get(experiment_id=run.id, name=name)
            path = root / run.run_id / "logs" / tag.folder
            records = [json.loads(line) for file in path.glob("*.log") for line in file.read_text().splitlines()]
            assert [(row["index"], row["data"]) for row in records] == [(step, expected)]
    request.assert_not_called()


def test_one_dashboard_discovers_runs_from_different_directories(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    client = requests.Session()
    client.trust_env = False

    def get(path):
        response = client.get(url + path, timeout=5)
        response.raise_for_status()
        return response.json()

    # The real dashboard caches its root at import time and runs separately.
    server = subprocess.Popen([sys.executable, "-m", "foresight.swanlab_watch", "--port", str(port)])
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                revision = get("/api/foresight/revision")
                break
            except requests.ConnectionError:
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        assert get("/api/v1/project")["data"]["experiments"] == []
        assert get("/api/v1/project/charts")["data"]["charts"] == []
        page = client.get(url + "/charts", timeout=5).text
        assert "/api/foresight/revision" in page and revision in page

        names = set()
        for folder in (tmp_path / "outputs/m1", tmp_path / "other/experiment/m2"):
            _, logger = training_loggers(folder, "predictor")
            loss = 0.25 + len(names)
            with logger:
                logger.log_hyperparams({"stage": "predictor"})
                started = get("/api/foresight/revision")
                assert started != revision
                logger.log_metrics({"train_loss": loss}, step=7)
            revision = get("/api/foresight/revision")
            assert revision != started
            name = f"{folder.name}-predictor-v0"
            names.add(name)
            charts = get("/api/v1/project/charts")["data"]["charts"]
            assert any(set(chart["source"]) == names for chart in charts)
            experiments = get("/api/v1/project")["data"]["experiments"]
            run_id = next(run["id"] for run in experiments if run["name"] == name)
            points = get(f"/api/v1/experiment/{run_id}/tag/train_loss")["data"]["list"]
            assert [(point["index"], point["data"]) for point in points] == [(7, loss)]
    finally:
        client.close()
        server.terminate()
        server.wait(timeout=10)


def _write_shared_metrics(folder, barrier):
    _, logger = training_loggers(folder, "predictor")
    with logger:
        logger.log_hyperparams({"name": folder.name})
        barrier.wait(timeout=30)
        logger.log_metrics({"train_loss": 0.25, "val_AP": 0.5}, step=1)


def test_simultaneous_first_metrics_reach_both_charts(tmp_path):
    # Two independent rank-zero trainers, each with its own SDK and writer.
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    trainers = [ctx.Process(target=_write_shared_metrics, args=(tmp_path / name, barrier))
                for name in ("m1", "m2")]
    for trainer in trainers:
        trainer.start()
    try:
        for trainer in trainers:
            trainer.join(timeout=90)
            assert trainer.exitcode == 0
    finally:
        for trainer in trainers:
            if trainer.is_alive():
                trainer.terminate()
                trainer.join()

    with sqlite3.connect(tmp_path / "outputs/swanlog/runs.swanlab") as db:
        sources = db.execute("""
            SELECT chart.name, COUNT(DISTINCT tag.experiment_id)
            FROM chart JOIN source ON source.chart_id = chart.id
            JOIN tag ON source.tag_id = tag.id
            WHERE chart.project_id IS NOT NULL GROUP BY chart.name
        """)
        assert dict(sources) == {"train_loss": 2, "val_AP": 2}
