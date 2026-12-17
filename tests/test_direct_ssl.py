"""Check single- and multi-horizon Event SSL transfer on small CPU tensors."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from foresight.config import load_config
from foresight.models.checkpoints import TRAINING_FORMAT, load_predictor
from foresight.models.event_decoder import EventFutureDecoder
from foresight.training import PredictorTask
from foresight.training.losses import event_future_loss
from foresight.training.runner import resume_config
from test_direct_training import FourFrameForecaster
from test_rvt import tiny_encoder
from test_v31_training import cpu_threads, parameter_gradient_norm


def test_direct_ssl_configs_share_the_direct_recipe(tmp_path, monkeypatch):
    monkeypatch.setenv("Work", str(tmp_path))
    base, ssl, aux = [load_config(f"configs/direct_m1{suffix}.yaml")
                      for suffix in ("", "_ssl", "_ssl_aux")]
    path = str(tmp_path / "outputs/v31_event_ssl_pretrain/checkpoints/best.ckpt")
    assert ssl == dict(base, output_dir=str(tmp_path / "outputs/direct_m1_ssl"),
                       model=dict(base["model"], event_checkpoint=path))
    assert aux == dict(ssl, output_dir=str(tmp_path / "outputs/direct_m1_ssl_aux"),
                       model=dict(ssl["model"], event_decoder=dict(hidden_dim=128, target_size=[128, 256])),
                       optimization=dict(ssl["optimization"], event_future_weight=0.1, event_focal_gamma=2.0))
    multi = load_config("configs/direct_m1_ssl_multihorizon.yaml")
    multi_path = str(tmp_path / "outputs/event_ssl_multihorizon/checkpoints/best.ckpt")
    assert multi == dict(ssl, output_dir=str(tmp_path / "outputs/direct_m1_ssl_multihorizon"),
                         model=dict(ssl["model"], event_checkpoint=multi_path))


class SmallForecaster(FourFrameForecaster):
    image_size = (28, 56)
    grid_size = (2, 4)

    def __init__(self):
        super().__init__()
        self.event_encoder = tiny_encoder(feature_dim=self.feature_dim, in_channels=20)
        self.architecture["event_encoder"] = self.event_encoder.architecture


@pytest.fixture
def pretrained(tmp_path, monkeypatch, variant):
    monkeypatch.setenv("Work", str(tmp_path))
    torch.manual_seed(19)
    encoder = tiny_encoder(feature_dim=8, in_channels=20)
    decoder = EventFutureDecoder(feature_dim=8, grid_size=(2, 4), hidden_dim=8, target_size=(8, 16))
    target = dict(representation="raw-count-occupancy", layout="time-bin-polarity-height-width",
                  target_size=[8, 16], window_us=50000, bins=10)
    if variant == "ssl_multihorizon":
        # A four-window output head has incompatible weights with the single-window decoder.
        decoder.output = torch.nn.Conv2d(decoder.output.in_channels, 80, 1)
        decoder.architecture["horizon_steps"] = 4
        target.update(supervision="direct", horizon_ms=[50, 100, 150, 200])
    modules = torch.nn.ModuleDict(dict(event_encoder=encoder, event_decoder=decoder))
    # Match the original event_ssl Lightning task's top-level component names.
    events = dict(bins=10, input_size=[32, 64], window_us=50000, coordinates="left_distorted_event",
                  representation="polarity-major-count-log1p", activity_threshold=1)
    path = tmp_path / "ssl.ckpt"
    torch.save(dict(foresight_format=TRAINING_FORMAT, stage="event_ssl",
                    input_spec=dict(events=events, event_target=target),
                    event_encoder_architecture=encoder.architecture, event_decoder_architecture=decoder.architecture,
                    state_dict=modules.state_dict()), path)
    return path, encoder, decoder


@pytest.mark.parametrize("variant", ["ssl", "ssl_aux", "ssl_multihorizon"])
def test_transfer_train_resume_and_load_for_inference(tmp_path, pretrained, variant, monkeypatch):
    path, encoder, decoder = pretrained
    aux = variant == "ssl_aux"
    cfg = load_config(f"configs/direct_m1_{variant}.yaml")
    cfg["data"]["image_size"] = [28, 56]
    cfg["model"]["event"]["input_size"] = [32, 64]
    cfg["model"].update(detector_checkpoint=None, event_checkpoint=str(path))
    if aux:
        cfg["model"]["event_decoder"] = dict(hidden_dim=8, target_size=[8, 16])
    cfg["optimization"]["scheduler"] = "constant"
    model = SmallForecaster()
    predictor = deepcopy(model.predictor.state_dict())
    task = PredictorTask(cfg, forecaster=model)
    torch.testing.assert_close(model.event_encoder.state_dict(), encoder.state_dict())
    torch.testing.assert_close(model.predictor.state_dict(), predictor)
    batch = dict(history_rgb=torch.randn(2, 4, 3, 28, 56), history_events=torch.randn(2, 4, 20, 32, 64),
                 future_rgb_target=torch.randn(2, 4, 3, 28, 56))
    if aux:
        torch.testing.assert_close(task.event_decoder.state_dict(), decoder.state_dict())
        batch["future_event_target"] = torch.rand(2, 4, 10, 2, 8, 16) < 0.1
    else:
        assert task.event_decoder is None
    losses, prediction, _ = task.feature_outputs(batch)
    if aux:
        torch.testing.assert_close(losses["total"], losses["prediction"] + 0.1 * losses["event_future"])
        changed = dict(batch, future_event_target=~batch["future_event_target"])
        torch.testing.assert_close(task.feature_outputs(changed)[1], prediction)
        losses["event_future"].backward(retain_graph=True)
        assert parameter_gradient_norm(model.event_encoder) > 0
        assert parameter_gradient_norm(task.event_decoder) > 0
        assert all(p.grad is None for p in model.predictor.parameters())
        task.zero_grad(set_to_none=True)
    else:
        torch.testing.assert_close(losses["total"], losses["prediction"])
    optimizer = task.configure_optimizers()
    grouped = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert sorted(grouped) == sorted(id(p) for p in task.trainable_parameters())
    losses["total"].backward()
    assert parameter_gradient_norm(model.predictor) > 0
    assert parameter_gradient_norm(model.event_encoder) > 0
    optimizer.step()

    last = tmp_path / "last.ckpt"
    saved = {"state_dict": task.state_dict()}
    task.on_save_checkpoint(saved)
    if not aux:
        assert "event_decoder_architecture" not in saved
        assert not any(name.startswith("event_decoder.") for name in saved["state_dict"])
    torch.save(saved, last)
    path.unlink()  # Only the downstream checkpoint should be needed now.
    restored = PredictorTask(resume_config(cfg, last, "predictor"), forecaster=SmallForecaster())
    restored.on_load_checkpoint(saved)
    restored.load_state_dict(saved["state_dict"], strict=True)
    if aux:
        torch.testing.assert_close(restored.event_decoder.state_dict(), task.event_decoder.state_dict())
        with pytest.raises(ValueError, match="auxiliary"):
            resume_config(load_config("configs/direct_m1_ssl.yaml"), last, "predictor")
    inference = SmallForecaster()
    inference.encoder.load_state_dict(model.encoder.state_dict())
    load_predictor(inference.predictor, last, forecaster=inference)
    torch.testing.assert_close(inference.state_dict(), model.state_dict())

    restored._trainer = SimpleNamespace(global_rank=0, global_step=1, world_size=1)
    monkeypatch.setattr(restored, "_log_validation_report", lambda: None)
    with torch.no_grad():
        restored.eval()
        restored.on_validation_epoch_start()
        restored.validation_step(batch, 0)
        restored.on_validation_epoch_end()
    metrics = restored.last_report["metrics"]
    assert ("event_future_loss" in metrics) == aux
    assert metrics["total_loss"] == pytest.approx(metrics["prediction_loss"] + 0.1 * metrics.get("event_future_loss", 0))
    assert len(restored.last_report["horizons"]) == 4


def test_event_loss_balances_present_classes_per_frame():
    scores = torch.tensor([[[0., 1., 2.], [3., 4., 5.]]], requires_grad=True)
    labels = torch.tensor([[[True, False, False], [False, False, False]]])
    focal = F.binary_cross_entropy_with_logits(scores, labels.float(), reduction="none")
    focal = focal * torch.where(labels, torch.sigmoid(-scores), torch.sigmoid(scores)).square()
    mixed, empty = focal[0]
    expected = ((mixed[0] + mixed[1:].mean()) / 2 + empty.mean()) / 2
    loss = event_future_loss(scores, labels)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert scores.grad.isfinite().all()
