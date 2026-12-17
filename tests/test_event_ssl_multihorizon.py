"""Fixed-cutoff Event pretraining, legacy supervision and encoder transfer."""

import h5py
import numpy as np
import pytest
import torch

from foresight.config import load_config
from foresight.data import dataset_from_config
from foresight.models.checkpoints import load_event_initializer
from foresight.models.event_decoder import EventFutureDecoder
from foresight.training.event_ssl import EventSSLTask
from foresight.training.losses import event_future_loss
from foresight.training.runner import resume_config
from test_event_data import event_fixture


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("Work", str(tmp_path))
    cfg = load_config("configs/event_ssl_multihorizon.yaml")
    cfg["data"].update(root=str(tmp_path), horizontal_flip_prob=0.0)
    cfg["model"]["event"].update(input_size=[32, 64], channels=[8, 16, 24, 32],
                                 fpn_channels=16, partition_size=[2, 2])
    cfg["model"]["event_decoder"].update(hidden_dim=8, target_size=[8, 16])
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    yield cfg
    torch.set_num_threads(threads)


def test_fixed_cutoff_bins_and_no_future_leakage(event_fixture, config):
    _, path, times = event_fixture
    # The last valid cutoff is t40. Future timestamps can jitter, but target
    # boundaries must remain exactly 50 ms apart, anchored at the cutoff.
    times[41:] += 300
    np.savetxt(path / "images/timestamps.txt", times, fmt="%d")
    events = path / "events/left/events.h5"
    with h5py.File(events, "r+") as handle:
        handle["events/x"][370:410] = 44
        handle["events/y"][370:410] = 37
    with dataset_from_config(config, "train") as dataset:
        assert dataset.sample_ids == [f"seq:{end}" for end in range(4, 41)]
        before = dataset[-1]
    with h5py.File(events, "r+") as handle:
        # One event every 5 ms. Give each future window its own spatial cell.
        handle["events/x"][410:450] = np.repeat([4, 204, 364, 604], 10)
        handle["events/y"][410:450] = 37
    with dataset_from_config(config, "train") as dataset:
        sample = dataset[-1]
        dataset.horizontal_flip_prob = 1.0
        flipped = dataset[-1]
    meta = sample["meta"]
    assert meta["event_end_us"] == times[37:41].tolist()
    assert meta["future_event_start_us"] == [times[40] + i * 50000 for i in range(4)]
    assert meta["future_event_end_us"] == [times[40] + i * 50000 for i in range(1, 5)]
    assert sample["history_events"].any()
    for key in ("history_events", "event_activity"):
        assert torch.equal(before[key], sample[key])
    expected = torch.zeros(4, 10, 2, 8, 16, dtype=torch.bool)
    for step, column in enumerate((0, 5, 9, 15)):
        for index in range(10):
            expected[step, index, index % 2, 0, column] = True
    assert not torch.equal(before["future_event_target"], expected)
    assert torch.equal(sample["future_event_target"], expected)
    assert torch.equal(flipped["future_event_target"], expected.flip(-1))
    assert torch.equal(flipped["history_events"], sample["history_events"].flip(-1))


@pytest.mark.parametrize("gap", ["timestamps", "events"])
def test_exclude_incomplete_fourth_window(event_fixture, config, gap):
    _, path, times = event_fixture
    if gap == "timestamps":
        times[-1] += 1001
        np.savetxt(path / "images/timestamps.txt", times, fmt="%d")
    else:
        with h5py.File(path / "events/left/events.h5", "r+") as handle:
            handle["t_offset"][()] -= 100000
    with dataset_from_config(config, "train") as dataset:
        assert dataset.sample_ids[-1] == "seq:39"
    config.pop("event_ssl")
    with dataset_from_config(config, "train") as legacy:
        assert legacy.sample_ids[-1] == "seq:42"
        assert legacy[-1]["meta"]["future_event_start_us"] == times[39:43].tolist()


def test_decoder_uses_final_state_and_orders_channels(config):
    options = dict(feature_dim=8, grid_size=(2, 4), **config["model"]["event_decoder"])
    decoder = EventFutureDecoder(**options, horizon_steps=4)
    features = torch.randn(2, 4, 8, 8, requires_grad=True)
    logits = decoder(features)
    assert logits.shape == (2, 4, 10, 2, 8, 16)
    logits.square().mean().backward()
    assert not features.grad[:, :-1].any()
    assert features.grad[:, -1].any()
    with torch.no_grad():
        decoder.output.weight.zero_()
        decoder.output.bias.copy_(torch.arange(80))
        assert torch.equal(decoder(features)[0, ..., 0, 0].flatten(), torch.arange(80))
    legacy = EventFutureDecoder(**options)
    assert "horizon_steps" not in legacy.architecture
    assert legacy.output.out_channels == 20
    assert legacy(features).shape == logits.shape


def test_recurrent_gradients_and_encoder_transfer(config, tmp_path):
    task = EventSSLTask(config)
    history = torch.randn(1, 4, 20, 32, 64, requires_grad=True)
    target = torch.rand(1, 4, 10, 2, 8, 16) > 0.9
    target[:, 2] = False
    loss, _ = task.loss_outputs({"history_events": history, "future_event_target": target})
    loss.backward()
    assert torch.isfinite(loss)
    assert history.grad.flatten(2).abs().sum(-1).gt(0).all()
    assert task.event_decoder.output.weight.grad.reshape(4, -1).abs().sum(-1).gt(0).all()
    checkpoint = {"state_dict": task.state_dict()}
    task.on_save_checkpoint(checkpoint)
    assert checkpoint["event_decoder_architecture"]["horizon_steps"] == 4
    assert checkpoint["input_spec"]["event_target"]["horizon_ms"] == [50, 100, 150, 200]
    filename = tmp_path / "ssl.ckpt"
    torch.save(checkpoint, filename)
    config.pop("event_ssl")
    other = EventSSLTask(config)
    load_event_initializer(other.event_encoder, filename, config=config)
    torch.testing.assert_close(other.event_encoder.state_dict(), task.event_encoder.state_dict())
    with pytest.raises(ValueError, match="supervision"):
        resume_config(config, filename, "event_ssl")


def test_cross_horizon_validation_is_sample_weighted_and_selects_diagonal(config, monkeypatch):
    task = EventSSLTask(config)
    monkeypatch.setattr(task, "forward", lambda history: history)
    monkeypatch.setattr(task, "_log_validation_report", lambda: None)
    targets = torch.eye(4).bool().reshape(1, 4, 1, 2, 1, 2).repeat(3, 1, 1, 1, 1, 1)
    logits = targets.float() * 8 - 4
    logits[2] = logits[2, [1, 2, 0, 3]]
    task.on_validation_epoch_start()
    for index, part in enumerate((slice(0, 2), slice(2, 3))):
        task.validation_step({"history_events": logits[part], "future_event_target": targets[part]}, index)
    task.on_validation_epoch_end()
    report = task.last_report
    assert report["metadata"]["num_samples"] == 3
    cross = report["cross_horizon"]
    assert cross["iou"][0][1] == pytest.approx(1 / 3)
    assert cross["iou"][1][0] == 0
    assert report["metrics"]["event_iou_200ms"] == 1
    assert report["metrics"]["event_future_loss"] == pytest.approx(event_future_loss(logits, targets).item())
    for i in range(4):
        for j in range(4):
            expected = event_future_loss(logits[:, i:i + 1], targets[:, j:j + 1])
            assert cross["focal_loss"][i][j] == pytest.approx(expected.item())
