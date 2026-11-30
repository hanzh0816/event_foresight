"""5 Hz phase isolation, centered alignment and paired current-frame metrics."""

from io import BytesIO
import pickle

import h5py
import numpy as np
from PIL import Image
import pytest
import torch

from foresight.data.current_frame import (
    CurrentFrameDataset, collate_current_frame, current_frame_dataset_from_config,
)
from foresight.data.definitions import DEFAULT_SPLITS, MissingDataError
from foresight.data.event_reader import EventStream
from foresight.data.reader import RGBSequenceReader
from foresight.evaluation.detection import FutureDetectionEvaluator, Prediction


TRACK_DTYPE = np.dtype([
    ("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"),
    ("class_id", "u1"), ("class_confidence", "<f4"), ("track_id", "<u4"),
])


@pytest.fixture
def current_frame_fixture(tmp_path, monkeypatch):
    for split in ("train", "val", "test"):
        monkeypatch.setitem(DEFAULT_SPLITS, split, ("seq",))
    path = tmp_path / "train/seq"
    for folder in ("images/left/distorted", "object_detections/left", "events/left"):
        (path / folder).mkdir(parents=True)
    times = 50_000_000_000 + np.arange(17, dtype=np.int64) * 50_000
    np.savetxt(path / "images/timestamps.txt", times, fmt="%d")
    tracks = np.array([(time, 10, 20, 30, 40, 2, 1., i) for i, time in enumerate(times)
                       if i not in (4, 9)], dtype=TRACK_DTYPE)
    np.save(path / "object_detections/left/tracks.npy", tracks)
    for frame in range(len(times)):
        pixels = np.zeros((480, 640, 3), dtype=np.uint8)
        pixels[:, :320, 0] = 200
        pixels[:, :, 1] = frame
        image = BytesIO()
        Image.fromarray(pixels).save(image, format="PNG")
        (path / f"images/left/distorted/{frame:06d}.png").write_bytes(image.getvalue())
    # Stream starts exactly at RGB frame zero and ends exactly at frame 16:
    # both edge frames have incomplete centered windows and must be excluded.
    local = np.arange(0, 800001, 5000, dtype=np.int64)
    with h5py.File(path / "events/left/events.h5", "w") as handle:
        handle["events/t"] = local
        handle["events/x"] = np.full(len(local), 40, np.uint16)
        handle["events/y"] = np.full(len(local), 40, np.uint16)
        handle["events/p"] = (np.arange(len(local)) % 2).astype(np.uint8)
        handle["t_offset"] = times[0]
        handle["ms_to_idx"] = np.searchsorted(local, np.arange(802) * 1000)
    return tmp_path, path, times, tracks


def small_dataset(root, **kwargs):
    return CurrentFrameDataset(root, image_size=(28, 56), event_size=(32, 64), **kwargs)


def test_teacher_uses_original_phase_zero_without_forecasting_history_or_label_gate(current_frame_fixture):
    root, path, times, _ = current_frame_fixture
    (path / "object_detections/left/tracks.npy").unlink()
    with small_dataset(root) as dataset:
        assert dataset.windows == [("seq", index) for index in (4, 8, 12)]
        assert dataset.sample_ids == ["seq:4", "seq:8", "seq:12"]
        assert dataset.skipped_boundary_sample_ids == ["seq:0", "seq:16"]
        assert dataset.metadata["keyframe_stride"] == 4
        assert dataset.metadata["keyframe_phase"] == 0
        assert dataset.metadata["full_inventory_size"] == 3
        sample = dataset[0]
        assert "target" not in sample and "anchor_rgb" not in sample
        assert sample["current_rgb"].shape == (3, 28, 56)
        assert sample["centered_events"].shape == (20, 32, 64)
        assert sample["event_activity"].shape == (8,)
        assert sample["meta"]["target_index"] == 4
        assert sample["meta"]["target_timestamp_us"] == times[4]
        assert sample["meta"]["target_id"] == "seq/000004"
        assert sample["meta"]["phase"] == 0
        with pytest.raises(ValueError, match="ground truth"):
            list(dataset.ground_truth())


def test_detection_uses_labeled_subset_but_rgb_only_skips_all_voxel_reads(current_frame_fixture, monkeypatch):
    root = current_frame_fixture[0]
    calls = []
    original = RGBSequenceReader.read_image

    def record(self, index):
        calls.append(index)
        return original(self, index)

    def fail(*args, **kwargs):
        raise AssertionError("RGB-only detector must not read events")

    monkeypatch.setattr(RGBSequenceReader, "read_image", record)
    monkeypatch.setattr(EventStream, "read_events", fail)
    with small_dataset(root, include_events=False, require_labels=True) as dataset:
        assert dataset.sample_ids == ["seq:8", "seq:12"]
        sample = dataset[0]
        assert calls == [8]
        assert "centered_events" not in sample and "event_activity" not in sample
        assert sample["target"]["labels"].tolist() == [2]
        torch.testing.assert_close(sample["target"]["boxes"],
                                   torch.tensor([[25/640, 40/480, 30/640, 40/480]]))


def test_hidden_frames_are_not_decoded_by_teacher_training(current_frame_fixture, monkeypatch):
    root = current_frame_fixture[0]
    calls = []
    original = RGBSequenceReader.read_image

    def record(self, index):
        calls.append(index)
        return original(self, index)

    monkeypatch.setattr(RGBSequenceReader, "read_image", record)
    with small_dataset(root) as dataset:
        for index in range(len(dataset)):
            dataset[index]
    assert calls == [4, 8, 12]


def test_centered_events_include_post_target_half_but_exclude_right_endpoint(current_frame_fixture, monkeypatch):
    root, _, times, _ = current_frame_fixture
    intervals = []
    original = EventStream.read_events

    def record(self, start, end):
        events = original(self, start, end)
        intervals.append((start, end, events["t"].copy()))
        return events

    monkeypatch.setattr(EventStream, "read_events", record)
    with small_dataset(root) as dataset:
        sample = dataset[0]
    start, stop, observed = intervals[0]
    assert start == times[4] - 25000 and stop == times[4] + 25000
    assert observed.tolist() == list(range(start, stop, 5000))
    assert observed[-1] > times[4]
    assert sample["meta"]["event_start_us"] == start
    assert sample["meta"]["event_end_us"] == stop


def test_changes_outside_centered_window_do_not_affect_sample(current_frame_fixture):
    root, path, times, _ = current_frame_fixture
    with small_dataset(root) as dataset:
        before = dataset[0]
    with h5py.File(path / "events/left/events.h5", "r+") as handle:
        times_abs = handle["events/t"][:] + handle["t_offset"][()]
        outside = np.flatnonzero((times_abs < times[4] - 25000) | (times_abs >= times[4] + 25000))
        handle["events/x"][outside] = 600
        handle["events/p"][outside] = 1
    with small_dataset(root) as dataset:
        after = dataset[0]
    torch.testing.assert_close(before["centered_events"], after["centered_events"], rtol=0, atol=0)
    assert torch.equal(before["event_activity"], after["event_activity"])


def test_all_val_phases_and_selected_intermediates_share_rgb_event_inventory(current_frame_fixture):
    root = current_frame_fixture[0]
    with small_dataset(root, split="val", require_labels=True) as teacher, \
            small_dataset(root, split="val", require_labels=True, include_events=False) as detector:
        assert teacher.sample_ids == detector.sample_ids
        assert teacher.sample_ids == [f"seq:{index}" for index in range(1, 16) if index not in (4, 9)]
    with small_dataset(root, split="val", phases=(1, 2, 3)) as intermediate:
        assert all(frame % 4 in (1, 2, 3) for _, frame in intermediate.windows)
        assert intermediate[0]["meta"]["phase_offset_ms"] == 50


def test_optional_anchor_is_previous_global_keyframe_not_previous_inventory_entry(current_frame_fixture, monkeypatch):
    root, _, times, _ = current_frame_fixture
    calls = []
    original = RGBSequenceReader.read_image

    def record(self, index):
        calls.append(index)
        return original(self, index)

    monkeypatch.setattr(RGBSequenceReader, "read_image", record)
    with small_dataset(root, split="val", phases=(2,), include_anchor=True,
                       sample_ids=["seq:6"]) as dataset:
        sample = dataset[0]
        assert calls == [6, 4]
        assert sample["meta"]["anchor_index"] == 4
        assert sample["meta"]["anchor_timestamp_us"] == times[4]
        assert not torch.equal(sample["anchor_rgb"], sample["current_rgb"])
    calls.clear()
    with small_dataset(root, include_anchor=True) as dataset:
        sample = dataset[0]
        assert calls == [4]
        torch.testing.assert_close(sample["anchor_rgb"], sample["current_rgb"])


def test_flip_applies_to_current_anchor_events_activity_and_boxes(current_frame_fixture):
    root = current_frame_fixture[0]
    kwargs = dict(split="val", require_labels=True, include_anchor=True, sample_ids=["seq:6"])
    with small_dataset(root, **kwargs) as dataset:
        plain = dataset[0]
    with small_dataset(root, horizontal_flip_prob=1., **kwargs) as dataset:
        flipped = dataset[0]
    for key in ("current_rgb", "anchor_rgb", "centered_events"):
        torch.testing.assert_close(flipped[key], plain[key].flip(-1))
    assert torch.equal(flipped["event_activity"], plain["event_activity"].reshape(2, 4).flip(-1).flatten())
    torch.testing.assert_close(flipped["target"]["boxes"][:, 0], 1 - plain["target"]["boxes"][:, 0])
    torch.testing.assert_close(flipped["target"]["boxes"][:, 1:], plain["target"]["boxes"][:, 1:])
    assert torch.equal(flipped["target"]["labels"], plain["target"]["labels"])


def test_collate_optional_fields_and_worker_pickle_reopen(current_frame_fixture):
    root = current_frame_fixture[0]
    with small_dataset(root, require_labels=True) as dataset:
        samples = [dataset[0], dataset[1]]
        batch = collate_current_frame(samples)
        assert batch["current_rgb"].shape == (2, 3, 28, 56)
        assert batch["centered_events"].shape == (2, 20, 32, 64)
        assert batch["event_activity"].shape == (2, 8)
        assert len(batch["targets"]) == len(batch["meta"]) == 2
        restored = pickle.loads(pickle.dumps(dataset))
        assert not restored._readers and not restored._event_streams
        assert not restored._event_handles._handles
        torch.testing.assert_close(restored[0]["centered_events"], samples[0]["centered_events"])
        restored.close()
    with small_dataset(root) as dataset:
        unlabeled = dataset[0]
        assert "targets" not in collate_current_frame([unlabeled, unlabeled])
    with pytest.raises(ValueError, match="mix"):
        collate_current_frame([samples[0], unlabeled])


def test_forked_process_replaces_inherited_rgb_and_hdf5_handles(current_frame_fixture, monkeypatch):
    from foresight.data import current_frame

    with small_dataset(current_frame_fixture[0], require_labels=True) as dataset:
        expected = dataset[0]
        old_reader = dataset._readers["seq"]
        old_handle = next(iter(dataset._event_handles._handles.values()))
        parent_pid = dataset._reader_pid
        monkeypatch.setattr(current_frame.os, "getpid", lambda: parent_pid + 1)
        actual = dataset[0]
        assert dataset._readers["seq"] is not old_reader
        assert old_reader.tracks._mmap.closed
        assert not old_handle.id.valid
        assert dataset._event_handles._pid == parent_pid + 1
        torch.testing.assert_close(actual["centered_events"], expected["centered_events"])
        torch.testing.assert_close(actual["current_rgb"], expected["current_rgb"])


def test_existing_coco_evaluator_scores_exact_current_frame_targets(current_frame_fixture):
    root = current_frame_fixture[0]
    with small_dataset(root, split="val", require_labels=True) as dataset:
        evaluator = FutureDetectionEvaluator(dataset)
        for sample_id, target in dataset.ground_truth():
            evaluator.update(Prediction(sample_id, target.target_id, target.boxes,
                                        target.class_ids, np.ones(len(target.boxes))))
        coco, predictions = evaluator.to_coco()
        assert len(coco["images"]) == len(predictions) == len(dataset)
        assert coco["images"][0]["target_id"] == "seq/000001"
        report = evaluator.compute()
        assert report.metrics["AP"] == pytest.approx(1.)
        assert report.metadata["prediction_ms"] == report.metadata["history_ms"] == 0
        assert report.metadata["num_samples"] == len(dataset)


@pytest.mark.parametrize("difference", [50001, 1001, -10000])
def test_discontinuous_blocks_are_excluded_without_rephasing_later_frames(current_frame_fixture, difference):
    root, path, times, _ = current_frame_fixture
    times[7:] += difference
    np.savetxt(path / "images/timestamps.txt", times, fmt="%d")
    with small_dataset(root) as dataset:
        assert dataset.sample_ids == ["seq:8", "seq:12"]
        assert dataset.skipped_timing_sample_ids == ["seq:4"]
        assert dataset.metadata["timing_discontinuities"] == [
            {"sequence": "seq", "start_index": 6, "end_index": 7, "interval_us": 50000 + difference}]
    with small_dataset(root, split="val") as dataset:
        assert dataset.skipped_timing_sample_ids == [f"seq:{index}" for index in (4, 5, 6, 7)]
        assert ("seq", 8) in dataset.windows
        assert dataset[dataset.sample_ids.index("seq:10")]["meta"]["phase"] == 2


def test_discontinuity_entering_anchor_excludes_that_block_only(current_frame_fixture):
    root, path, times, _ = current_frame_fixture
    times[8:] += 800000
    np.savetxt(path / "images/timestamps.txt", times, fmt="%d")
    with small_dataset(root, split="val") as dataset:
        assert dataset.skipped_timing_sample_ids == [f"seq:{index}" for index in (8, 9, 10, 11)]
        assert ("seq", 4) in dataset.windows
        assert "seq:12" in dataset.skipped_boundary_sample_ids


@pytest.mark.parametrize("difference", [-50000, -50001])
def test_nonmonotonic_timestamps_fail_instead_of_being_filtered(current_frame_fixture, difference):
    root, path, times, _ = current_frame_fixture
    times[7:] += difference
    np.savetxt(path / "images/timestamps.txt", times, fmt="%d")
    with pytest.raises(MissingDataError, match="strictly increasing"):
        small_dataset(root)


def test_timestamp_tolerance_does_not_change_global_frame_phase(current_frame_fixture):
    root, path, times, _ = current_frame_fixture
    times[7:] += 1000
    np.savetxt(path / "images/timestamps.txt", times, fmt="%d")
    with small_dataset(root) as dataset:
        assert dataset.sample_ids == ["seq:4", "seq:8", "seq:12"]
    with small_dataset(root, split="val", sample_ids=["seq:7"]) as dataset:
        assert dataset[0]["meta"]["actual_phase_offset_ms"] == 151.0
        assert dataset[0]["meta"]["phase_offset_ms"] == 150


def test_selection_preserves_explicit_order_and_phase_identity(current_frame_fixture):
    root = current_frame_fixture[0]
    with small_dataset(root, sample_ids=["seq:12", "seq:4"]) as dataset:
        assert dataset.source_indices == [2, 0]
        assert dataset.sample_ids == ["seq:12", "seq:4"]
        assert dataset[0]["meta"]["target_index"] == 12
    for selection in (["seq:4", "seq:4"], ["seq:3"], "seq:4"):
        with pytest.raises(ValueError):
            small_dataset(root, sample_ids=selection)


def test_factory_uses_split_phases_and_ignores_forecasting_history_constraints(current_frame_fixture):
    config = {"data": {"root": str(current_frame_fixture[0]), "image_size": [28, 56],
                       "sample_history_frames": 40, "context_frames": 4,
                       "train_phases": [0], "val_phases": [0], "horizontal_flip_prob": 1.},
              "model": {"event": {"input_size": [32, 64]}}}
    with current_frame_dataset_from_config(config, "train") as dataset:
        assert dataset.sample_ids == ["seq:4", "seq:8", "seq:12"]
        assert dataset[0]["meta"]["horizontal_flipped"]
    with current_frame_dataset_from_config(config, "val") as dataset:
        assert dataset.phases == (0,)
        assert not dataset[0]["meta"]["horizontal_flipped"]
    with current_frame_dataset_from_config(config, "val", phases=(1, 2, 3),
                                           include_events=False, require_labels=True) as dataset:
        assert all(frame % 4 for _, frame in dataset.windows)
        assert "centered_events" not in dataset[0]


def test_test_split_reads_test_directory(current_frame_fixture):
    root, path, _, _ = current_frame_fixture
    (root / "test").mkdir()
    (root / "test/seq").symlink_to(path, target_is_directory=True)
    with small_dataset(root, split="test", require_labels=True) as dataset:
        with dataset.reader("seq") as reader:
            assert reader.path == path
        assert len(dataset) == 13


def test_missing_stream_or_wrong_rgb_coordinate_plane_fails_clearly(current_frame_fixture):
    root, path, _, _ = current_frame_fixture
    Image.new("RGB", (1440, 1080)).save(path / "images/left/distorted/000004.png")
    with small_dataset(root) as dataset:
        with pytest.raises(MissingDataError, match="remapped RGB"):
            dataset[0]
    (path / "events/left/events.h5").unlink()
    with pytest.raises(MissingDataError, match="centered-window inventory"):
        small_dataset(root, include_events=False)


@pytest.mark.parametrize("kwargs", [
    {"phases": [1]}, {"phases": [0, 1]}, {"phases": []}, {"phases": [0, 0]},
    {"phases": [4]}, {"phases": [True]}, {"phases": "0"}, {"phases": 0},
    {"include_events": 1}, {"require_labels": 1}, {"include_anchor": 1},
    {"event_bins": 5}, {"event_window_us": 100000}, {"tolerance_us": 25000},
    {"horizontal_flip_prob": True}, {"split": "unknown"}, {"sequences": ["other"]},
])
def test_invalid_protocol_fails_before_io(tmp_path, kwargs):
    with pytest.raises(ValueError):
        small_dataset(tmp_path, **kwargs)
