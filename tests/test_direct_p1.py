"""P1 runner tests without a DSEC dataset, training or GPUs."""

import json
from pathlib import Path

import pytest

from foresight.config import load_config
from scripts import direct_p1


@pytest.mark.parametrize("variant", ["guided_keys", "change"])
def test_smoke_uses_an_isolated_recipe_and_does_not_export(tmp_path, monkeypatch, variant):
    monkeypatch.setenv("Work", str(tmp_path))
    calls = []

    def record(module, *args):
        config = load_config(args[args.index("--config") + 1])
        calls.append((module, config, args))

    monkeypatch.setattr(direct_p1, "launch", record)
    direct_p1.main([variant, "smoke", "--accumulation-steps", "2"])
    train, evaluate = calls
    assert (train[0], evaluate[0]) == ("train", "evaluate_direct")
    assert train[1]["optimization"]["max_steps"] == 2
    assert train[1]["optimization"]["accumulation_steps"] == 2
    assert train[1]["runtime"]["limit_val_batches"] == 2
    folder = train[2][train[2].index("--output-dir") + 1]
    assert folder.name.startswith(f"smoke-direct_m1_ssl_{variant}-")
    assert folder / "checkpoints/last.ckpt" in evaluate[2]
    assert evaluate[1]["optimization"]["max_steps"] == -1
    assert not Path(evaluate[1]["output_dir"]).exists()


def test_report_sorts_horizons_and_converts_detection_units_only(tmp_path):
    rows = []
    for split in ("val", "test"):
        for subset in ("all", "nonuniform", "high_motion"):
            for h in (2, 4, 3, 1):
                info = dict(subset=subset, horizonMs=h * 50, encoderSha256="encoder",
                            detectorSha256="detector", predictorSha256="predictor", inventorySha256=split)
                metrics = dict(AP=h / 10, AP50=.42, AP75=.14, AR100=.36, APs=.08, foreground_l1=.234567)
                rows.append(dict(split=split, num_samples=12, rollout=info, metrics=metrics))
    (tmp_path / "dashboard-import.json").write_text(json.dumps(dict(experiment_name="demo", results=rows)))
    record = dict(metadata=dict(epoch=1, global_step=5, change_weight=.1),
                  metrics=dict(AP=.25, prediction_loss=.2, change_loss=.05, total_loss=.205))
    text = direct_p1.summarize(tmp_path, record)
    assert text.count("10.000 | 20.000 | 30.000 | 40.000 | 25.000 | 35.000 | 42.000 | "
                      "14.000 | 36.000 | 8.000 | 0.234567") == 6
    assert "Change loss 0.050000" in text
    assert "test inventory test" in text
