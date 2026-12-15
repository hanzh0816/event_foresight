"""Offline COCO regrouping, feature reductions and deployment configuration."""

import json

import pytest
import torch

from foresight.config import resolve_config_path
from foresight.data.rollout import rollout_dataset
from foresight.evaluate_rollout import main
from foresight.evaluation.rollout import _region_rows, inventory, predict, score_cached
from foresight.export_rollout import main as export
from scripts.summarize_rollout import rows
from test_data import rgb_fixture


@pytest.mark.parametrize("args", [
    ["--config", "configs/evaluate_rgb.yaml"],
    ["--ckpt", "best.ckpt"],
    ["--upper-bound", "--ckpt", "best.ckpt"],
    ["--upper-bound", "--direct"],
    ["--direct", "--config", "configs/evaluate_rgb.yaml"],
    ["--upper-bound", "--model", "b1"],
    ["--upper-bound", "--experiment-name", "example"],
])
def test_evaluation_rejects_invalid_arguments(args):
    with pytest.raises(SystemExit):
        main(args)


def test_evaluation_selects_architecture_from_any_config(tmp_path, monkeypatch):
    monkeypatch.setenv("Work", str(tmp_path))
    models = []
    monkeypatch.setattr("foresight.evaluate_rollout.evaluate_rollout",
                        lambda config, *args, **kwargs: models.append(config["model"]))
    for variant in ("rgb", "m1", "m1_beta01", "m1_rvt_m", "m1_rvt_l"):
        main(["--config", f"configs/evaluate_{variant}.yaml", "--ckpt", "actual.ckpt"])
    assert len({m["detector_checkpoint"] for m in models}) == 1
    assert all(m["predictor_checkpoint"] == str(tmp_path / "actual.ckpt") for m in models)
    assert not models[0]["event"]["enabled"]
    assert models[1]["event"] == models[2]["event"]
    assert models[3]["event"]["num_blocks"] == [1] * 4
    assert models[4]["event"]["num_blocks"] == [1, 1, 2, 2]

    custom = tmp_path / "new_method.yaml"
    custom.write_text("extends: " + str(resolve_config_path("configs/evaluate_m1.yaml")) + "\n")
    main(["--config", str(custom), "--ckpt", "new.ckpt", "--detector-checkpoint", "det.ckpt"])
    assert models[-1]["predictor_checkpoint"] == str(tmp_path / "new.ckpt")
    assert models[-1]["detector_checkpoint"] == str(tmp_path / "det.ckpt")
    main(["--upper-bound"])
    assert models[-1]["predictor_checkpoint"] is None


@pytest.mark.parametrize("mode,split", [("autoregressive", "both"), ("future_reference", "val"), ("direct", "both")])
def test_evaluate_once_then_export_named_results(tmp_path, monkeypatch, capsys, mode, split):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from foresight.evaluation import rollout

    monkeypatch.setenv("Work", str(tmp_path))
    loads = []
    upper = mode == "future_reference"
    direct = mode == "direct"
    args = ["--workers", "0", "--max-samples", "2"]
    if upper:
        args += ["--upper-bound"]
    else:
        args += ["--config", "configs/evaluate_m1_beta01.yaml", "--ckpt", "best.ckpt"]
        if direct:
            args += ["--direct"]
    if split != "both":
        args += ["--split", split]
    monkeypatch.setattr(rollout, "setup_cuda", lambda config: "cpu")
    monkeypatch.setattr(rollout, "inference_context", lambda config: nullcontext())
    monkeypatch.setattr(rollout, "_asset", lambda path: {"path": str(path), "sha256": "e" * 64})

    def load(config, persistence):
        loads.append(persistence)
        return SimpleNamespace(to=lambda device: None)

    monkeypatch.setattr(rollout, "load_pipeline", load)
    monkeypatch.setattr(rollout, "rollout_dataset", lambda config, split: nullcontext(
        SimpleNamespace(split=split, full_inventory_size=2)))
    groups = {"all": [0, 1], "high_motion": [0], "nonuniform": [1]}
    monkeypatch.setattr(rollout, "inventory", lambda *args: {"groups": groups})
    calls = []
    monkeypatch.setattr(rollout, "predict", lambda *args, **kwargs: calls.append(kwargs))

    def score(dataset, h, groups, path):
        return {key: dict(metadata=dict(split=dataset.split, subset=key, horizon_steps=h, prediction_ms=50*h,
                                        metrics_unit="0-1", num_missing_prediction_records=0, num_gt=2,
                                        num_samples=len(ids), num_targets=len(ids)),
                          metrics=dict(AP=h / 10, APs=None), per_class={"car": dict(AP=.1, AR=.2, num_gt=2)})
                for key, ids in groups.items()}

    monkeypatch.setattr(rollout, "score_cached", score)
    root = main(args)
    assert loads == [upper]
    splits = ["val", "test"] if split == "both" else [split]
    assert calls == [dict(reference=upper, direct=direct)] * len(splits)
    for name in splits:
        raw = json.loads(((root / name if split == "both" else root) / "metrics.json").read_text())
        assert raw["mode"] == mode
        assert len(raw["horizons"]) == 4
    assert root.name.startswith("smoke-2-")
    destination = root / "dashboard-import.json"
    assert not destination.exists()
    with pytest.raises(SystemExit):
        main([*args, "--output-dir", str(root)])
    export_args = ["--input-dir", str(root), "--experiment-name"]
    with pytest.raises(SystemExit):
        export([*export_args, "  "])
    if direct:
        with pytest.raises(SystemExit):
            export([*export_args, "direct"])
        assert "dashboard does not support direct" in capsys.readouterr().err
        assert not destination.exists()
        return
    export([*export_args, "任意实验"])
    text = destination.read_text()
    assert str(tmp_path) not in text
    assert json.loads(text)["experiment_name"] == "任意实验"
    results = json.loads(text)["results"]
    assert len(results) == 12 * len(splits)
    for name in splits:
        raw = json.loads(((root / name if split == "both" else root) / "metrics.json").read_text())
        assert "model" not in raw and "experiment_name" not in raw
        assert raw["config_name"] == ("evaluate_rgb.yaml" if upper else "evaluate_m1_beta01.yaml")
        for e in [r for r in results if r["split"] == name]:
            r = e["rollout"]
            original = raw["horizons"][str(r["horizonMs"] // 50)][r["subset"]]
            assert e["task"] == "rollout" and e["metrics"] == original["metrics"]
            assert e["config_name"] == raw["config_name"]
            assert e["checkpoint"] == (None if upper else "best.ckpt")
            assert r["perClass"] == original["per_class"]
            assert r["maxSamples"] == 2
            assert (r["predictorSha256"] is None) == upper

    renamed = export([*export_args, "另一个名称"])
    assert renamed == {"experiment_name": "另一个名称", "results": results}
    assert loads == [upper]
    if split == "both":
        test_path = root / "test" / "metrics.json"
        raw = json.loads(test_path.read_text())
        raw["assets"]["predictor_checkpoint"]["sha256"] = "b" * 64
        test_path.write_text(json.dumps(raw))
        with pytest.raises(SystemExit):
            export([*export_args, "mixed"])
        test_path.unlink()
        with pytest.raises(SystemExit):
            export([*export_args, "incomplete"])
        assert json.loads(destination.read_text()) == renamed


def test_reference_detects_each_true_target_without_a_predictor(tmp_path):
    # Distinct images and IDs catch reuse of the same frame or the wrong offset.
    class Encoder:
        @staticmethod
        def encode_latents(rgb):
            return rgb[:, :1, :1, 0] * 2

    class Reference:
        forecaster = Encoder()

        @staticmethod
        def detector(features):
            return dict(pred_logits=features, pred_boxes=torch.full((len(features), 1, 4), 0.5))

    rgb = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4, 1, 1, 1) / 10
    meta = [dict(sample_id=str(i), target_ids=[f"{i}/{h}" for h in range(1, 5)]) for i in range(2)]
    predict(Reference(), [dict(future_rgb_target=rgb, meta=meta)], "cpu", tmp_path, reference=True)
    for h in range(1, 5):
        cache = json.loads((tmp_path / f"h{h}_predictions.json").read_text())
        assert cache["region_totals"] is None
        for i, record in enumerate(cache["predictions"]):
            assert record["target_id"] == f"{i}/{h}"
            expected = (2 * rgb[i, h - 1]).sigmoid().item()
            assert record["scores"] == pytest.approx([expected])
        assert len(cache["predictions"]) == len(meta)


def test_direct_evaluation_scores_each_query_against_its_future_target(tmp_path):
    class Encoder:
        grid_size = (1, 1)

        @staticmethod
        def encode_latents(rgb):
            return rgb.flatten(2)

    class Direct:
        forecaster = Encoder()

        @staticmethod
        def direct_features(rgb, events, *, horizon_steps):
            assert events is None and horizon_steps == 4
            return rgb.flatten(3)

        @staticmethod
        def detector(features):
            return dict(pred_logits=features, pred_boxes=torch.full((len(features), 1, 4), 0.5))

    history = torch.arange(1, 5, dtype=torch.float32).reshape(1, 4, 1, 1, 1)
    batch = dict(history_rgb=history, future_rgb_target=3 * history,
                 targets=[[{"boxes": torch.empty(0, 4)}] for _ in range(4)],
                 meta=[dict(sample_id="cutoff", target_ids=["a", "b", "c", "d"])])
    predict(Direct(), [batch], "cpu", tmp_path, direct=True)
    for h, target_id in enumerate("abcd", 1):
        cache = json.loads((tmp_path / f"h{h}_predictions.json").read_text())
        assert cache["predictions"][0]["target_id"] == target_id
        assert cache["predictions"][0]["scores"] == pytest.approx([history[0, h - 1].sigmoid().item()])
        assert cache["region_totals"][0][0][0] == 2 * h


def test_cached_metrics_use_every_target_and_weight_by_patch_count(rgb_fixture, tmp_path):
    root, *_ = rgb_fixture
    path = tmp_path / "predictions.json"
    with rollout_dataset({"data": {"root": root}}, "train", future_rgb=False) as ds:
        info = inventory(ds)
        groups = info["groups"]
        assert groups["all"] == ["seq:39", "seq:40"]
        assert groups["nonuniform"] == groups["high_motion"] == ["seq:39"]
        assert info["no_common_track"] == 2 and info["overlap"] == 1
        # Two foreground errors of different magnitude, over one vs. three patches.
        predicted = torch.ones(2, 4, 1)
        truth = torch.ones_like(predicted)
        truth[0] += 1
        truth[1] += 3
        targets = [{"boxes": torch.tensor([[.125, .5, .25, 1.]])},
                   {"boxes": torch.tensor([[.375, .5, .75, 1.]])}]
        totals = _region_rows(predicted, truth, targets, (1, 4))
        rows = [
            dict(sample_id="seq:39", target_id="seq/000043", boxes=[[10, 20, 40, 60]], class_ids=[2], scores=[.9]),
            dict(sample_id="seq:40", target_id="seq/000044", boxes=[], class_ids=[], scores=[]),
        ]
        path.write_text(json.dumps(dict(predictions=rows, region_totals=totals)))
        reports = score_cached(ds, 4, groups, path)
        assert reports["all"]["metrics"]["AP"] == pytest.approx(51 / 101)
        assert reports["all"]["metadata"]["num_missing_prediction_records"] == 0
        assert reports["all"]["metrics"]["foreground_l1"] == pytest.approx(2.5)
        assert reports["high_motion"]["metrics"]["AP"] == pytest.approx(1)
        assert reports["nonuniform"]["metrics"]["foreground_l1"] == 1
        with pytest.raises(ValueError, match="target inventory"):
            score_cached(ds, 1, groups, path)
        path.write_text(json.dumps(dict(predictions=rows[:1], region_totals=None)))
        with pytest.raises(ValueError, match="Missing"):
            score_cached(ds, 4, groups, path)


def test_comparison_checks_inventory_and_detector_before_export(tmp_path):
    source = dict(model="m1", mode="autoregressive", split="val", top_fraction=.2, max_samples=None,
                  inventory={"sha256": "same"}, precision="bf16-mixed",
                  assets={"encoder_checkpoint": {"sha256": "enc"}, "detector_checkpoint": {"sha256": "det"}},
                  horizons={"4": {"all": dict(metadata={"num_samples": 10, "num_gt": 20},
                                               metrics={"AP": .3, "AR100": .4, "APs": None, "all_l1": .2})}})
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(source))
    source.pop("model")
    source["config_name"] = "new.yaml"
    source["assets"]["predictor_checkpoint"] = {"sha256": "b" * 64}
    b.write_text(json.dumps(source))
    first, second = rows([a, b])
    assert first["model"] == "m1" and second["model"] == "new.yaml@" + "b" * 12
    assert first["horizon_ms"] == 200 and second["AP"] == 30 and second["AR100"] == 40
    assert first["APs"] is None and first["all_l1"] == .2
    direct = tmp_path / "direct.json"
    direct.write_text(json.dumps(dict(source, mode="direct")))
    ar_row, direct_row = rows([b, direct])
    assert ar_row["model"] == direct_row["model"]
    assert (ar_row["mode"], direct_row["mode"]) == ("autoregressive", "direct")
    with pytest.raises(ValueError, match="Duplicate"):
        list(rows([direct, direct]))
    for field in (source["inventory"], source["assets"]["detector_checkpoint"]):
        original = field["sha256"]
        field["sha256"] = "other"
        b.write_text(json.dumps(source))
        with pytest.raises(ValueError, match="Inconsistent"):
            list(rows([a, b]))
        field["sha256"] = original
