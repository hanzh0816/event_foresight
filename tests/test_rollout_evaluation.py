"""Offline COCO regrouping, feature reductions and deployment configuration."""

import json

import pytest
import torch

from foresight.data.rollout import rollout_dataset
from foresight.evaluate_rollout import main, model_config
from foresight.evaluation.rollout import _region_rows, inventory, predict, score_cached
from scripts.summarize_rollout import rows
from test_data import rgb_fixture


def test_registry_selects_the_inference_architecture_and_joint_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("Work", str(tmp_path))
    registry = "configs/rollout_models.yaml"
    configs = {name: model_config(name, registry, predictor_checkpoint=(
        None if name == "future_reference" else f"{name}.ckpt"))[0]["model"] for name in
               ("b1", "m1", "m1_beta01", "rvt_m", "rvt_l", "ssl", "ssl_aux", "local_corr", "future_reference")}
    assert len({m["detector_checkpoint"] for m in configs.values()}) == 1
    assert len({m["predictor_checkpoint"] for m in configs.values()}) == len(configs)
    assert not configs["b1"]["event"]["enabled"]
    assert configs["future_reference"]["predictor_checkpoint"] is None
    for name in ("ssl", "ssl_aux", "local_corr"):
        assert configs[name]["event"] == configs["m1_beta01"]["event"]
        assert "event_decoder" not in configs[name]
        assert "pretrain" not in configs[name]["predictor_checkpoint"]
    assert configs["rvt_m"]["event"]["num_blocks"] == [1] * 4
    assert configs["rvt_l"]["event"]["num_blocks"] == [1, 1, 2, 2]
    config, name, filename = model_config("ssl", registry, predictor_checkpoint="other.ckpt",
                                          config_path="configs/evaluate_m1_beta01.yaml")
    assert config["model"]["predictor_checkpoint"] == str(tmp_path / "other.ckpt")
    assert filename == "evaluate_m1_beta01.yaml" and name == "261205-v3.1-M1-event_ssl_finetune"
    with pytest.raises(ValueError, match="--ckpt"):
        model_config("m1", registry)
    with pytest.raises(ValueError, match="omit --ckpt"):
        model_config("future_reference", registry, predictor_checkpoint="wrong.ckpt")
    with pytest.raises(ValueError, match="Unknown rollout"):
        model_config("b0", registry)
    with pytest.raises(SystemExit):
        main(["--model", "b1", "--ckpt", "b1.ckpt", "--output-dir", str(tmp_path)])


@pytest.mark.parametrize("model,split", [("m1_beta01", "both"), ("future_reference", "val")])
def test_one_method_exports_all_groups_once(tmp_path, monkeypatch, model, split):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from foresight.evaluation import rollout

    monkeypatch.setenv("Work", str(tmp_path))
    loads = []
    args = ["--model", model, "--workers", "0", "--max-samples", "2"]
    if model != "future_reference":
        args += ["--ckpt", "best.ckpt"]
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
    monkeypatch.setattr(rollout, "predict", lambda *args, **kwargs: None)

    def score(dataset, h, groups, path):
        return {key: dict(metadata=dict(split=dataset.split, subset=key, horizon_steps=h, prediction_ms=50*h,
                                        metrics_unit="0-1", num_missing_prediction_records=0, num_gt=2,
                                        num_samples=len(ids), num_targets=len(ids)),
                          metrics=dict(AP=h / 10, APs=None), per_class={"car": dict(AP=.1, AR=.2, num_gt=2)})
                for key, ids in groups.items()}

    monkeypatch.setattr(rollout, "score_cached", score)
    main(args)
    assert loads == [model == "future_reference"]
    root = tmp_path / "outputs" / "rollout" / model / split / "smoke-2"
    text = (root / "dashboard-import.json").read_text()
    assert str(tmp_path) not in text
    rows = json.loads(text)["results"]
    splits = ["val", "test"] if split == "both" else [split]
    assert len(rows) == 12 * len(splits)
    for name in splits:
        raw = json.loads(((root / name if split == "both" else root) / "metrics.json").read_text())
        for e in [r for r in rows if r["split"] == name]:
            r = e["rollout"]
            original = raw["horizons"][str(r["horizonMs"] // 50)][r["subset"]]
            assert e["task"] == "rollout" and e["metrics"] == original["metrics"]
            assert r["perClass"] == original["per_class"]
            assert r["maxSamples"] == 2
            assert (r["predictorSha256"] is None) == (model == "future_reference")
    with pytest.raises(SystemExit):
        main(args)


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
    source["model"] = "ssl"
    b.write_text(json.dumps(source))
    first, second = rows([a, b])
    assert first["horizon_ms"] == 200 and second["AP"] == 30 and second["AR100"] == 40
    assert first["APs"] is None and first["all_l1"] == .2
    for field in (source["inventory"], source["assets"]["detector_checkpoint"]):
        original = field["sha256"]
        field["sha256"] = "other"
        b.write_text(json.dumps(source))
        with pytest.raises(ValueError, match="Inconsistent"):
            list(rows([a, b]))
        field["sha256"] = original
