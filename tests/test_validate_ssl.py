"""Four-window validation fallback on tiny CPU data with original training metadata."""

import json

import pytest
import torch
import yaml

from foresight.data import DEFAULT_SPLITS, EventSSLDataset
from foresight.training import EventSSLTask
from scripts import ssl_diagnostics, validate_ssl
from test_event_data import event_fixture
from test_event_ssl_multihorizon import config


def save_checkpoint(config, path):
    task = EventSSLTask(config)
    saved = dict(epoch=6, global_step=71, state_dict=task.state_dict())
    task.on_save_checkpoint(saved)
    torch.save(saved, path)
    return saved


def test_count_uses_each_original_training_configuration(config, event_fixture, monkeypatch):
    root, _, _ = event_fixture
    monkeypatch.setattr(EventSSLDataset, "__getitem__", lambda *_: pytest.fail("No samples should be loaded"))
    for folder in ("event_ssl_multihorizon", "v31_event_ssl_pretrain"):
        path = root / "outputs" / folder
        path.mkdir(parents=True)
        (path / "config_train.yaml").write_text(yaml.safe_dump(config))
        config.pop("event_ssl", None)
    ssl_diagnostics.main(["--data-root", str(root), "--output-dir", "reports"])
    report = json.loads((root / "reports/ssl.json").read_text())
    assert report["single"]["train_samples"] == 40
    assert report["multi"]["train_samples"] == 37


def test_recompute_full_validation_without_modifying_training(config, event_fixture, monkeypatch):
    root, seq, _ = event_fixture
    monkeypatch.setitem(DEFAULT_SPLITS, "val", ("seq",))
    timestamps = seq / "images/timestamps.txt"
    timestamps.write_text("\n".join(timestamps.read_text().splitlines()[:10]))
    original = root / "original"
    original.mkdir()
    config["output_dir"] = str(original)
    config["data"].update(num_workers=0, val_sample_ids=["seq:4"], val_stride=2)
    config["runtime"].update(precision="32-true", limit_val_batches=1, cpu_threads=2)
    checkpoint = original / "best.ckpt"
    save_checkpoint(config, checkpoint)
    trainer = validate_ssl.Trainer

    def cpu_trainer(**options):
        assert options["precision"] == "32-true"
        assert options["limit_val_batches"] == 1.0
        return trainer(**dict(options, accelerator="cpu", enable_progress_bar=False))

    monkeypatch.setattr(validate_ssl, "Trainer", cpu_trainer)
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda _: None)
    output = root / "validation"
    args = ["--ckpt", str(checkpoint), "--data-root", str(root), "--output-dir", str(output)]
    validate_ssl.main(args)
    report = json.loads((output / "validation_history.jsonl").read_text())
    assert report == json.loads((output / "metrics_val.json").read_text())
    assert report["metadata"]["global_step"] == 71
    assert report["metadata"]["epoch"] == 6
    assert report["metadata"]["num_samples"] == 2
    assert report["metadata"]["recomputed"] and report["metadata"]["full_val"]
    assert report["metadata"]["source_checkpoint"] == "best.ckpt"
    assert report["cross_horizon"]["prediction_ms"] == [50, 100, 150, 200]
    assert list(original.iterdir()) == [checkpoint]
    with pytest.raises(FileExistsError):
        validate_ssl.main(args)


def test_reject_mismatched_architecture_and_weights(config, tmp_path):
    path = tmp_path / "best.ckpt"
    saved = save_checkpoint(config, path)
    torch.save(dict(saved, event_decoder_architecture={}), path)
    with pytest.raises(ValueError, match="architecture"):
        validate_ssl.load_task(path, tmp_path)
    saved["state_dict"].pop("event_decoder.output.bias")
    torch.save(saved, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        validate_ssl.load_task(path, tmp_path)
