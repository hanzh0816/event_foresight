"""The rollout inventory is the intersection of four single-horizon inventories."""

import pickle

import h5py
import numpy as np
import pytest
import torch

from foresight.data import RGBDataset, RGBSequenceReader
from foresight.data.definitions import DEFAULT_SPLITS, WindowUnavailableError
from foresight.data.rollout import collate_rollout, direct_dataset, rollout_dataset
from foresight.evaluation.detection import FutureDetectionEvaluator
from foresight.evaluation.diagnostics import motion_subset
from test_data import rgb_fixture
from test_event_data import event_fixture


def _config(root, event=False):
    return {"data": {"root": root, "image_size": [28, 56], "horizontal_flip_prob": 1.0},
            "model": {"event": {"enabled": event, "input_size": [32, 64]}}}


@pytest.mark.parametrize("change,expected", [
    ("none", ["seq:39", "seq:40"]),
    ("missing_middle", []),
    ("invalid_first", ["seq:40"]),
    ("future_gap", ["seq:39"]),
    ("history_gap", []),
])
def test_inventory_scans_labels_once_and_matches_independent_horizons(rgb_fixture, monkeypatch, change, expected):
    root, path, times, tracks = rgb_fixture
    if change == "missing_middle":
        tracks = tracks[tracks["track_id"] != 42]
    if change == "invalid_first":
        tracks["x"][0] = 700
    if change.endswith("_gap"):
        first = 44 if change == "future_gap" else 20
        times[first:] += 1001
        tracks["t"] = times[40:]
        np.savetxt(path / "images/timestamps.txt", times, fmt="%d")
    np.save(path / "object_detections/left/tracks.npy", tracks)
    counts = {}
    for h in range(1, 5):
        with RGBDataset(root, prediction_frames=h) as single:
            counts[h] = len(single)

    seen = []
    original = RGBSequenceReader.read_target

    def record(self, index):
        seen.append(index)
        return original(self, index)

    monkeypatch.setattr(RGBSequenceReader, "read_target", record)
    with rollout_dataset(_config(root), "train") as dataset:
        assert dataset.native_counts == counts
        assert dataset.sample_ids == expected
        assert len(seen) == len(tracks)


def test_per_step_targets_are_aligned_with_the_same_observations(rgb_fixture, monkeypatch):
    root, path, times, tracks = rgb_fixture
    monkeypatch.setitem(DEFAULT_SPLITS, "val", ("seq",))
    tracks["class_id"] = np.arange(5)
    np.save(path / "object_detections/left/tracks.npy", tracks)
    ids = ["seq:40", "seq:39"]
    with rollout_dataset(_config(root), "val", sample_ids=ids) as dataset:
        assert dataset.sample_ids == ids
        assert motion_subset(dataset, "high_motion", 0.5) == ["seq:39"]
        batch = collate_rollout([dataset[0], dataset[1]])
        assert batch["history_rgb"].shape == batch["future_rgb_target"].shape == (2, 4, 3, 28, 56)
        assert "history_events" not in batch
        assert [meta["sample_id"] for meta in batch["meta"]] == ids
        assert batch["meta"][1]["target_timestamps_us"] == times[40:44].tolist()
        assert len(batch["targets"]) == 4
        for h in range(1, 5):
            assert [t["labels"].item() for t in batch["targets"][h-1]] == [h, h-1]
            view = dataset.for_horizon(h)
            assert view.windows is dataset.windows and view.timestamps is dataset.timestamps
            assert view.prediction_ms == 50 * h and dataset.prediction_frames == 4
            evaluator = FutureDetectionEvaluator(view)
            coco, _ = evaluator.to_coco()
            assert {image["target_id"] for image in coco["images"]} == {
                meta["target_ids"][h-1] for meta in batch["meta"]}
            with RGBDataset(root, split="val", image_size=(28, 56), sample_ids=ids,
                            prediction_frames=h, future_rgb=True) as single:
                reference = single[1]
                torch.testing.assert_close(batch["history_rgb"][1], reference["history_rgb"])
                torch.testing.assert_close(batch["future_rgb_target"][1, h-1], reference["future_rgb_target"])
        with pytest.raises(ValueError):
            dataset.for_horizon(5)


def test_manifest_and_no_future_image_reads(rgb_fixture, monkeypatch):
    root = rgb_fixture[0]
    seen = []
    original = RGBSequenceReader.read_image

    def record(self, index):
        seen.append(index)
        return original(self, index)

    monkeypatch.setattr(RGBSequenceReader, "read_image", record)
    with rollout_dataset(_config(root), "train", sample_ids=["seq:39"], future_rgb=False) as dataset:
        assert dataset.native_counts == {1: 5, 2: 4, 3: 3, 4: 2}
        assert dataset.full_inventory_size == 2 and len(dataset) == 1
        batch = collate_rollout([dataset[0]])
        assert seen == [36, 37, 38, 39]
        assert not batch["meta"][0]["horizontal_flipped"]
        assert "future_rgb_target" not in batch
    with pytest.raises(ValueError, match="not in the selected inventory"):
        rollout_dataset(_config(root), "train", sample_ids=["seq:41"])


def test_events_end_at_observation_cutoff_and_reopen_after_pickle(event_fixture):
    root, path, times = event_fixture
    config = _config(root, event=True)
    with rollout_dataset(config, "train") as dataset:
        sample = dataset[0]
        assert sample["meta"]["event_end_us"] == times[36:40].tolist()
        assert sample["meta"]["target_timestamps_us"] == times[40:44].tolist()
        assert not sample["meta"]["horizontal_flipped"]
        batch = collate_rollout([sample])
        assert batch["history_events"].shape == (1, 4, 20, 32, 64)
        with pickle.loads(pickle.dumps(dataset)) as worker:
            torch.testing.assert_close(worker[0]["history_events"], sample["history_events"])
    with h5py.File(path / "events/left/events.h5", "r+") as handle:
        handle["t_offset"][()] = int(times[39])
    with pytest.raises(WindowUnavailableError, match="RGB inventory is unchanged"):
        rollout_dataset(config, "train")


def test_direct_split_manifests_and_four_frame_targets(rgb_fixture, monkeypatch):
    root, _, times, _ = rgb_fixture
    monkeypatch.setitem(DEFAULT_SPLITS, "val", ("seq",))
    config = _config(root)
    config["data"].update(train_sample_ids=["seq:40"], val_sample_ids=["seq:40", "seq:39"])
    with direct_dataset(config, "val") as val, rollout_dataset(config, "val") as evaluation:
        assert evaluation.sample_ids == ["seq:39", "seq:40"]
        assert val.sample_ids == config["data"]["val_sample_ids"]
        assert val.source_indices == [1, 0]
        assert val.horizontal_flip_prob == 0
        batch = collate_rollout([val[0], val[1]])
        assert not any(meta["horizontal_flipped"] for meta in batch["meta"])
        assert batch["meta"][0]["target_timestamps_us"] == times[41:45].tolist()
        assert batch["future_rgb_target"].shape == (2, 4, 3, 28, 56)
        assert len(batch["targets"]) == 4
        torch.testing.assert_close(batch["future_rgb_target"][0], evaluation[1]["future_rgb_target"])
    del config["data"]["horizontal_flip_prob"]
    with direct_dataset(config, "train") as train:
        assert train.horizontal_flip_prob == 0.5
        assert train.sample_ids == ["seq:40"] and train.full_inventory_size == 2
    config["data"]["train_sample_ids"] = ["seq:41"]
    with pytest.raises(ValueError, match="not in the selected inventory"):
        direct_dataset(config, "train")


@pytest.mark.parametrize("bin_mean", [False, True])
def test_direct_train_flips_all_targets_and_observed_events_together(event_fixture, bin_mean):
    root, path, times = event_fixture
    # Hit a bilinear sampling point so the small test voxel grid retains the events.
    with h5py.File(path / "events/left/events.h5", "r+") as handle:
        handle["events/x"][:] = 44
        handle["events/y"][:] = 37
        # Make the polarity counts differ between consecutive 50 ms windows.
        handle["events/p"][::20] = 1
    config = _config(root, event=True)
    config["data"]["event_bin_mean"] = bin_mean
    with rollout_dataset(config, "train") as evaluation:
        plain = evaluation[0]
    with direct_dataset(config, "train") as train:
        flipped = train[0]
    assert flipped["meta"]["horizontal_flipped"] and not plain["meta"]["horizontal_flipped"]
    assert flipped["meta"]["event_end_us"] == times[36:40].tolist()
    assert flipped["meta"]["target_timestamps_us"] == times[40:44].tolist()
    assert plain["history_events"].any()
    bins = plain["history_events"].reshape(4, 2, 10, 32, 64)
    assert torch.equal(bins, bins[:, :, :1].expand_as(bins)) == bin_mean
    assert not torch.equal(bins[0], bins[1])
    for key in ("history_rgb", "future_rgb_target", "history_events"):
        torch.testing.assert_close(flipped[key], plain[key].flip(-1))
    assert torch.equal(flipped["event_activity"], plain["event_activity"].reshape(4, 2, 4).flip(-1).flatten(1))
    for target, expected in zip(flipped["target"], plain["target"], strict=True):
        torch.testing.assert_close(target["boxes"][:, 0], 1 - expected["boxes"][:, 0])
        torch.testing.assert_close(target["boxes"][:, 1:], expected["boxes"][:, 1:])
        assert torch.equal(target["labels"], expected["labels"])


def test_aux_uses_exact_next_windows_only_during_training_and_validation(event_fixture, monkeypatch):
    from foresight.data.event_reader import EventStream

    root, path, times = event_fixture
    # A real following frame may be slightly late. Its input window cannot
    # substitute for the preceding state's fixed-duration label.
    times[37] += 300
    np.savetxt(path / "images/timestamps.txt", times, fmt="%d")
    monkeypatch.setitem(DEFAULT_SPLITS, "val", ("seq",))
    config = _config(root, event=True)
    config["optimization"] = {"event_future_weight": 0.1}
    config["model"]["event_decoder"] = {"target_size": [8, 16]}
    read = EventStream.read_events
    calls = []

    def record(stream, start, stop):
        calls.append((start, stop))
        return read(stream, start, stop)

    monkeypatch.setattr(EventStream, "read_events", record)
    history = [(t - 50_000, t) for t in times[36:40]]
    labels = [(t, t + 50_000) for t in times[36:40]]
    with rollout_dataset(config, "val") as evaluation:
        ids = evaluation.sample_ids
        sample = evaluation[0]
        assert calls == history
        assert "future_event_target" not in sample
    calls.clear()
    with direct_dataset(config, "val") as val:
        assert val.sample_ids == ids
        plain = val[0]
        assert set(calls) == set(history + labels)
        assert len(calls) == len(set(calls))
        assert plain["meta"]["future_event_start_us"] == times[36:40].tolist()
        assert plain["meta"]["future_event_end_us"] == (times[36:40] + 50_000).tolist()
        torch.testing.assert_close(plain["history_events"], sample["history_events"])
        target = plain["future_event_target"]
        assert target.dtype == torch.bool and target.shape == (4, 10, 2, 8, 16)
        # Fixture events alternate polarities exactly every 5 ms at pixel (40,40).
        assert target.sum() == 40
        assert target[0, 0, 0, 0, 1] and target[1, 0, 1, 0, 1]
    with direct_dataset(config, "train") as train:
        batch = collate_rollout([train[0], train[1]])
        assert batch["future_event_target"].shape == (2, 4, 10, 2, 8, 16)
        torch.testing.assert_close(batch["future_event_target"][0], target.flip(-1))
    config["optimization"]["event_future_weight"] = 0
    with direct_dataset(config, "val") as baseline:
        assert "future_event_target" not in baseline[0]
