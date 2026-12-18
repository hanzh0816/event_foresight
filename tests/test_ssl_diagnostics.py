"""Offline Event SSL diagnostics from saved Lightning and validation records."""

import json

import pytest
import torch

from scripts.ssl_diagnostics import HORIZONS, budget, main, validation


def record(step, loss):
    metrics = {"event_future_loss": loss}
    for i, h in enumerate(HORIZONS):
        metrics.update({f"event_precision_{h}ms": 0.5 + 0.1 * i, f"event_recall_{h}ms": 0.4,
                        f"event_activity_{h}ms": 0.05})
    return dict(metadata=dict(epoch=step // 10 - 1, global_step=step, num_samples=180),
                metrics=metrics, cross_horizon=dict(
                    prediction_ms=HORIZONS, target_ms=HORIZONS,
                    focal_loss=[[loss, 0.5, 0.5, 0.5], [0.3, loss, 0.1, 0.5],
                                [0.6, 0.4, loss, 0.8], [0.5, 0.6, 0.4, loss]],
                    iou=[[0.5, 0.2, 0.2, 0.2], [0.3, 0.4, 0.6, 0.2],
                         [0.3, 0.1, 0.5, 0.4], [0.1, 0.3, 0.2, 0.4]]))


def test_best_history_and_column_advantages(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("Work", str(tmp_path))
    folder = tmp_path / "outputs/event_ssl_multihorizon"
    (folder / "checkpoints").mkdir(parents=True)
    torch.save(dict(stage="event_ssl", global_step=30, state_dict={"unused": torch.ones(2)},
                    training_spec=dict(batch_size_per_gpu=8, world_size=4, accumulation_steps=2),
                    config=dict(runtime=dict(seed=42))), folder / "checkpoints/last.ckpt")
    history = [record(10, 0.3), record(20, 0.2), record(30, 0.4)]
    (folder / "validation_history.jsonl").write_text("\n".join(map(json.dumps, history)))
    (folder / "metrics_val.json").write_text(json.dumps(history[-1]))
    main(["--output-dir", "results"])
    output = tmp_path / "results"
    assert (output / "ssl.md").read_text() == capsys.readouterr().out
    report = json.loads((output / "ssl.json").read_text())
    assert report["multi"]["global_step"] == 30
    assert report["multi"]["effective_batch"] == 64
    assert report["multi"]["train_samples"] is None
    assert report["single"]["notes"]
    best = report["validation"]
    assert best["global_step"] == 20
    assert best["val_samples"] == 180
    assert best["per_horizon"][2] == dict(horizon_ms=150, precision=0.7, recall=0.4, activity=0.05)
    assert best["diagonal_advantage"]["focal_loss"] == pytest.approx([0.1, 0.2, -0.1, 0.3])
    assert best["diagonal_advantage"]["iou"] == pytest.approx([0.2, 0.1, -0.1, 0.0])


def test_partial_records_do_not_imply_full_budget_or_best_validation(tmp_path, capsys):
    (tmp_path / "checkpoints").mkdir()
    torch.save(dict(stage="event_ssl", global_step=50), tmp_path / "checkpoints/best.ckpt")
    (tmp_path / "config_train.yaml").write_text(
        "data: {batch_size: 2, train_sample_ids: [a, b]}\noptimization: {accumulation_steps: 3}\n")
    info = budget(tmp_path)
    assert info["batch_size_per_gpu"] == 2
    assert info["train_samples"] == 2
    assert info["effective_batch"] is info["global_step"] is None
    assert validation(tmp_path) is None
    (tmp_path / "metrics_val.json").write_text(json.dumps(record(80, 0.4)))
    main(["--multi-dir", str(tmp_path), "--single-dir", str(tmp_path / "missing")])
    assert "仅有最近一次验证" in capsys.readouterr().out


def test_recomputed_validation_preserves_original_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("Work", str(tmp_path))
    original = tmp_path / "outputs/event_ssl_multihorizon"
    original.mkdir(parents=True)
    (original / "config_train.yaml").write_text("data: {batch_size: 8}\n")
    fresh = tmp_path / "recomputed"
    fresh.mkdir()
    report = record(30, 0.1)
    report["metadata"].update(recomputed=True, source_checkpoint="best.ckpt",
                              full_val=True, precision="bf16-mixed")
    (fresh / "validation_history.jsonl").write_text(json.dumps(report))
    main(["--validation-dir", str(fresh), "--output-dir", "combined"])
    summary = json.loads((tmp_path / "combined/ssl.json").read_text())
    assert summary["multi"]["batch_size_per_gpu"] == 8
    assert summary["validation"]["global_step"] == 30
    assert "由 best.ckpt 重算" in (tmp_path / "combined/ssl.md").read_text()


def test_latest_requires_matching_epoch_and_step_to_replace_history(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    torch.save(dict(stage="event_ssl", epoch=2, global_step=30), tmp_path / "checkpoints/best.ckpt")
    latest = tmp_path / "metrics_val.json"
    latest.write_text(json.dumps(record(30, 0.2)))
    assert validation(tmp_path)["matches_best"]
    latest.write_text(json.dumps(record(40, 0.3)))
    assert not validation(tmp_path)["matches_best"]
