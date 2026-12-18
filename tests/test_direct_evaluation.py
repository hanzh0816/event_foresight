"""Independent fixed-cutoff forecasts and their per-horizon metrics."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from foresight.config import resolve_config_path
from foresight.data.definitions import DEFAULT_SPLITS
from foresight.evaluate_direct import main
from foresight.evaluation import direct
from foresight.export_dashboard import main as export_dashboard
from foresight.inference.pipeline import ForecastDetector
from foresight.timing import ForecastTiming
from test_data import rgb_fixture
from test_rollout_pipeline import TinyForecaster, cpu_threads


@pytest.mark.parametrize("args", [
    ["--config", "configs/direct_rgb.yaml"],
    ["--ckpt", "best.ckpt"],
    ["--config", "configs/direct_m1.yaml", "--ckpt", "best.ckpt", "--upper-bound"],
])
def test_direct_requires_a_config_and_predictor(args):
    with pytest.raises(SystemExit):
        main(args)


@pytest.mark.parametrize("devices", [1, 2])
def test_direct_evaluates_both_splits_once_per_batch(rgb_fixture, monkeypatch, devices):
    root = rgb_fixture[0]
    monkeypatch.setenv("Work", str(root))
    for split in ("val", "test"):
        monkeypatch.setitem(DEFAULT_SPLITS, split, ("seq",))
    (root / "test").symlink_to(root / "train", target_is_directory=True)
    cfg = root / "tiny.yaml"
    cfg.write_text(f"""extends: {resolve_config_path("configs/direct_rgb.yaml")}
data:
  root: {root}
  image_size: [28, 42]
runtime:
  precision: 32-true
model:
  encoder_checkpoint: {cfg}
""")
    loads, calls, ranks = [], [], []
    batch_size = 2 // devices

    class Model(nn.Module):
        forecaster = SimpleNamespace(grid_size=(1, 1), encode_latents=lambda x: torch.zeros(len(x), 1, 1))

        def direct_features(self, rgb, events, *, horizon_steps):
            assert events is None and rgb.shape == (batch_size, 4, 3, 28, 42)
            calls.append(horizon_steps)
            return torch.arange(1., 5.).reshape(1, 4, 1, 1).expand(batch_size, -1, -1, -1)

        def detector(self, features):
            # Only the first query finds the car at the annotated location.
            boxes = torch.tensor([25/640, 40/480, 30/640, 40/480]).repeat(len(features), 1, 1)
            if features[0].item() != 1:
                boxes[:, :, 0] = .5
            return dict(pred_logits=features.expand(-1, -1, 3), pred_boxes=boxes)

    def load(config):
        loads.append(config["model"]["predictor_checkpoint"])
        return Model()

    def setup(config, rank):
        ranks.append(rank)
        return "cpu"

    def reversed_workers(fn, args, nprocs):
        # Completion order must not change sample order in the merged files.
        for rank in reversed(range(nprocs)):
            fn(rank, *args)

    monkeypatch.setattr(torch.cuda, "device_count", lambda: devices)
    monkeypatch.setattr(torch.multiprocessing, "spawn", reversed_workers)
    monkeypatch.setattr(direct, "setup_cuda", setup)
    monkeypatch.setattr(direct, "load_pipeline", load)
    args = ["--config", str(cfg), "--ckpt", str(cfg), "--detector-checkpoint", str(cfg),
            "--workers", "0", "--batch-size", str(batch_size), "--max-samples", "2"]
    output = main(args)
    assert ranks == list(reversed(range(devices)))
    assert loads == [str(cfg)] * devices and calls == [4, 4] * devices
    assert output.parent == root / "outputs/direct_rgb/eval_direct/both"
    for split in ("val", "test"):
        folder = output / split
        metrics = json.loads((folder / "metrics.json").read_text())
        assert metrics["mode"] == "direct" and metrics["split"] == split
        for h in range(1, 5):
            cache = json.loads((folder / f"h{h}_predictions.json").read_text())
            assert [p["target_id"] for p in cache["predictions"]] == [f"seq/{i+h:06}" for i in (39, 40)]
            groups = metrics["horizons"][str(h)]
            assert set(groups) == {"all", "high_motion", "nonuniform"}
            for report in groups.values():
                assert report["metrics"]["all_l1"] == h
                assert report["metrics"]["AP"] == pytest.approx(1. if h == 1 else 0.)
    with pytest.raises(SystemExit):
        main([*args, "--output-dir", str(output)])

    def export(directory):
        return export_dashboard(["--input-dir", str(directory), "--experiment-name", "B1-Direct"])

    report = export(output)
    destination = output / "dashboard-import.json"
    assert report == json.loads(destination.read_text())
    assert report["experiment_name"] == "B1-Direct"
    assert str(root) not in destination.read_text()
    assert len(report["results"]) == 24
    for split in ("val", "test"):
        source = json.loads((output / split / "metrics.json").read_text())
        rows = [r for r in report["results"] if r["split"] == split]
        assert len(rows) == 12 and rows == export(output / split)["results"]
        for row in rows:
            info = row["rollout"]
            assert row["task"] == "rollout" and info["mode"] == "direct"
            assert row["config_name"] == row["checkpoint"] == cfg.name
            assert info["predictorSha256"] == source["assets"]["predictor_checkpoint"]["sha256"]
            assert info["inventorySha256"] == source["inventory"]["sha256"]
            original = source["horizons"][str(info["horizonMs"] // 50)][info["subset"]]
            assert row["metrics"] == original["metrics"] and info["perClass"] == original["per_class"]
    assert loads == [str(cfg)] * devices and calls == [4, 4] * devices

    # Invalid modes or missing predictor data must not overwrite an earlier export.
    path = output / "test/metrics.json"
    for mode in ("unknown", "future_reference"):
        path.write_text(json.dumps(dict(source, mode=mode)))
        with pytest.raises(SystemExit):
            export(output / "test")
        with pytest.raises(SystemExit):
            export(output)
    del source["assets"]["predictor_checkpoint"]
    path.write_text(json.dumps(source))
    with pytest.raises(SystemExit):
        export(output / "test")
    assert json.loads(destination.read_text()) == report


@pytest.mark.parametrize("with_events", [False, True])
@torch.inference_mode()
def test_direct_queries_share_one_history_and_match_single_targets(with_events, monkeypatch):
    torch.manual_seed(73)
    forecaster = TinyForecaster(with_events)
    timing = ForecastTiming.from_config({"data": {}})
    model = ForecastDetector(forecaster, nn.Identity(), timing=timing).eval()
    rgb = torch.randn(2, 4, 3, 28, 56)
    events = torch.randn(2, 4, 4, 32, 64) if with_events else None
    calls = []
    predict_at = forecaster.predictor.predict_at

    def record(history, **kwargs):
        queries = kwargs["query_times"]
        torch.testing.assert_close(kwargs["observation_times"], timing.context_times[-1:].expand_as(queries))
        torch.testing.assert_close(kwargs["context_times"], timing.context_times)
        torch.testing.assert_close(kwargs["event_times"], timing.event_times)
        calls.append(queries)
        return predict_at(history, **kwargs)

    monkeypatch.setattr(forecaster.predictor, "rollout", lambda *a, **kw: pytest.fail("Unexpected rollout"))
    monkeypatch.setattr(forecaster.predictor, "predict_at", record)
    direct = model.direct_features(rgb, events)
    assert direct.shape == (2, 4, 8, 24)
    assert len(calls) == 1 and forecaster.rgb_calls == 1 and forecaster.event_calls == int(with_events)
    times = timing.forecast_kwargs(4)["query_times"]
    torch.testing.assert_close(calls[0], times)
    for step in range(1, 5):
        point = model.direct_features(rgb, events, horizon_steps=step, last_only=True)[:, 0]
        torch.testing.assert_close(calls[-1], times[step - 1:step])
        torch.testing.assert_close(point, direct[:, step - 1])
    assert len(calls) == 5
