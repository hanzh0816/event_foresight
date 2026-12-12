"""Exercise the Lightning adapter and the actual local dashboard files."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from lightning.pytorch.utilities.rank_zero import rank_zero_only
import pytest

from foresight.swanlab_logger import swanlab_session, training_loggers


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
    init = Mock()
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
    init = Mock()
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
    monkeypatch.delenv("FORESIGHT_SWANLAB_DIR", raising=False)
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

    root = folder / "swanlog"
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
