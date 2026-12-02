"""20 Hz supervision, centered alignment and paired current-frame metrics."""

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
from foresight.data.events import events_to_temporal_voxel, events_to_voxel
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


@pytest.mark.parametrize("split", ["train", "val"])
def test_teacher_uses_all_original_frames_without_forecasting_history_or_label_gate(current_frame_fixture, split):
    root, path, times, _ = current_frame_fixture
    (path / "object_detections/left/tracks.npy").unlink()
    with small_dataset(root, split=split) as dataset:
        assert dataset.windows == [("seq", index) for index in range(1, 16)]
        assert dataset.sample_ids == [f"seq:{index}" for index in range(1, 16)]
        assert dataset.skipped_boundary_sample_ids == ["seq:0", "seq:16"]
        assert dataset.metadata["keyframe_stride"] == 4
        assert dataset.metadata["keyframe_phase"] == 0
        assert dataset.metadata["full_inventory_size"] == 15
        assert dataset.metadata["phases"] == [0, 1, 2, 3]
        sample = dataset[0]
        assert "target" not in sample and "anchor_rgb" not in sample
        assert sample["current_rgb"].shape == (3, 28, 56)
        assert sample["centered_events"].shape == (20, 32, 64)
        assert sample["event_activity"].shape == (8,)
        assert sample["meta"]["target_index"] == 1
        assert sample["meta"]["target_timestamp_us"] == times[1]
        assert sample["meta"]["target_id"] == "seq/000001"
        assert sample["meta"]["phase"] == 1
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
        assert dataset.sample_ids == [f"seq:{index}" for index in range(1, 16) if index not in (4, 9)]
        sample = dataset[0]
        assert calls == [1]
        assert "centered_events" not in sample and "event_activity" not in sample
        assert sample["target"]["labels"].tolist() == [2]
        torch.testing.assert_close(sample["target"]["boxes"],
                                   torch.tensor([[25/640, 40/480, 30/640, 40/480]]))


def test_all_training_phases_decode_their_own_rgb_target(current_frame_fixture, monkeypatch):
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
    assert calls == list(range(1, 16))


def test_centered_events_include_post_target_half_but_exclude_right_endpoint(current_frame_fixture, monkeypatch):
    root, _, times, _ = current_frame_fixture
    intervals = []
    original = EventStream.read_events

    def record(self, start, end):
        events = original(self, start, end)
        intervals.append((start, end, events["t"].copy()))
        return events

    monkeypatch.setattr(EventStream, "read_events", record)
    with small_dataset(root, sample_ids=["seq:4"]) as dataset:
        sample = dataset[0]
    start, stop, observed = intervals[0]
    assert start == times[4] - 25000 and stop == times[4] + 25000
    assert observed.tolist() == list(range(start, stop, 5000))
    assert observed[-1] > times[4]
    assert sample["meta"]["event_start_us"] == start
    assert sample["meta"]["event_end_us"] == stop


def test_changes_outside_centered_window_do_not_affect_sample(current_frame_fixture):
    root, path, times, _ = current_frame_fixture
    with small_dataset(root, sample_ids=["seq:4"]) as dataset:
        before = dataset[0]
    with h5py.File(path / "events/left/events.h5", "r+") as handle:
        times_abs = handle["events/t"][:] + handle["t_offset"][()]
        outside = np.flatnonzero((times_abs < times[4] - 25000) | (times_abs >= times[4] + 25000))
        handle["events/x"][outside] = 600
        handle["events/p"][outside] = 1
    with small_dataset(root, sample_ids=["seq:4"]) as dataset:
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
    with small_dataset(root, include_anchor=True, sample_ids=["seq:4"]) as dataset:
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
        assert dataset.sample_ids == [f"seq:{index}" for index in range(1, 16)
                                      if index not in (4, 5, 6, 7)
                                      and times[index] + 25000 <= times[0] + 800000]
        assert dataset.skipped_timing_sample_ids == [f"seq:{index}" for index in (4, 5, 6, 7)]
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
        assert dataset.sample_ids == [f"seq:{index}" for index in range(1, 16)]
    with small_dataset(root, split="val", sample_ids=["seq:7"]) as dataset:
        assert dataset[0]["meta"]["actual_phase_offset_ms"] == 151.0
        assert dataset[0]["meta"]["phase_offset_ms"] == 150


def test_selection_preserves_explicit_order_and_phase_identity(current_frame_fixture):
    root = current_frame_fixture[0]
    with small_dataset(root, sample_ids=["seq:12", "seq:4"]) as dataset:
        assert dataset.source_indices == [11, 3]
        assert dataset.sample_ids == ["seq:12", "seq:4"]
        assert dataset[0]["meta"]["target_index"] == 12
    for selection in (["seq:4", "seq:4"], ["seq:0"], "seq:4"):
        with pytest.raises(ValueError):
            small_dataset(root, sample_ids=selection)


def test_factory_uses_split_phases_and_ignores_forecasting_history_constraints(current_frame_fixture):
    config = {"data": {"root": str(current_frame_fixture[0]), "image_size": [28, 56],
                       "sample_history_frames": 40, "context_frames": 4,
                       "train_phases": [0, 1, 2, 3], "val_phases": [0], "horizontal_flip_prob": 1.},
              "model": {"event": {"input_size": [32, 64]}}}
    with current_frame_dataset_from_config(config, "train") as dataset:
        assert dataset.sample_ids == [f"seq:{index}" for index in range(1, 16)]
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
        assert dataset.phases == (0, 1, 2, 3)


def test_missing_stream_or_wrong_rgb_coordinate_plane_fails_clearly(current_frame_fixture):
    root, path, _, _ = current_frame_fixture
    Image.new("RGB", (1440, 1080)).save(path / "images/left/distorted/000004.png")
    with small_dataset(root, sample_ids=["seq:4"]) as dataset:
        with pytest.raises(MissingDataError, match="remapped RGB"):
            dataset[0]
    (path / "events/left/events.h5").unlink()
    with pytest.raises(MissingDataError, match="centered-window inventory"):
        small_dataset(root, include_events=False)


@pytest.mark.parametrize("kwargs", [
    {"phases": []}, {"phases": [0, 0]},
    {"phases": [4]}, {"phases": [True]}, {"phases": "0"}, {"phases": 0},
    {"include_events": 1}, {"require_labels": 1}, {"include_anchor": 1},
    {"event_bins": 5}, {"event_window_us": 100000}, {"tolerance_us": 25000},
    {"horizontal_flip_prob": True}, {"split": "unknown"}, {"sequences": ["other"]},
])
def test_invalid_protocol_fails_before_io(tmp_path, kwargs):
    with pytest.raises(ValueError):
        small_dataset(tmp_path, **kwargs)


TEMPORAL_WINDOWS = [
    {"name": "local", "window_us": 50000, "bins": 25},
    {"name": "context", "window_us": 200000, "bins": 20},
]


def test_temporal_voxel_has_explicit_oldest_first_negative_positive_axes():
    start, stop = 1000000, 1050000
    events = {
        "t": np.array([start - 1, start, start, start, start + 2000, stop - 1, stop]),
        "x": np.array([0, 0, 1, 1, 2, 2, 0]),
        "y": np.array([0, 0, 0, 0, 1, 1, 0]),
        "p": np.array([0, 0, 1, 1, 0, 1, 1]),
    }
    result = events_to_temporal_voxel(events, start, stop, (2, 3), bins=25, sensor_size=(2, 3))
    expected = torch.zeros(25, 2, 2, 3)
    expected[0, 0, 0, 0] = np.log1p(1)
    expected[0, 1, 0, 1] = np.log1p(2)
    expected[1, 0, 1, 2] = np.log1p(1)
    expected[24, 1, 1, 2] = np.log1p(1)
    torch.testing.assert_close(result, expected)
    assert result.dtype == torch.float32
    # Resizing and logarithmic counts retain the original sensor coordinates.
    resized = events_to_temporal_voxel(events, start, stop, (4, 6), bins=25, sensor_size=(2, 3))
    legacy, _ = events_to_voxel(events, start, stop, (4, 6), bins=25, sensor_size=(2, 3))
    torch.testing.assert_close(resized, legacy.reshape(2, 25, 4, 6).permute(1, 0, 2, 3))


def test_temporal_branches_read_maximum_window_once_and_preserve_legacy(current_frame_fixture, monkeypatch):
    root, _, times, _ = current_frame_fixture
    calls = []
    original = EventStream.read_events

    def record(self, start, stop):
        calls.append((start, stop))
        return original(self, start, stop)

    with small_dataset(root, split="val", sample_ids=["seq:7"]) as dataset:
        legacy = dataset[0]
    monkeypatch.setattr(EventStream, "read_events", record)
    with small_dataset(root, split="val", sample_ids=["seq:7"],
                       temporal_event_windows=TEMPORAL_WINDOWS) as dataset:
        sample = dataset[0]
        assert dataset.metadata["inventory_event_window_us"] == 200000
        assert dataset.metadata["temporal_event_windows"] == TEMPORAL_WINDOWS
        assert dataset.metadata["temporal_event_polarities"] == ["negative", "positive"]
    assert calls == [(times[7] - 100000, times[7] + 100000)]
    assert "anchor_rgb" not in sample
    assert sample["temporal_events"]["local"].shape == (25, 2, 32, 64)
    assert sample["temporal_events"]["context"].shape == (20, 2, 32, 64)
    for key in ("current_rgb", "centered_events", "event_activity"):
        torch.testing.assert_close(sample[key], legacy[key], rtol=0, atol=0)
    assert sample["meta"]["phase"] == 3
    assert sample["meta"]["temporal_event_windows"] == {
        "local": {"start_us": times[7] - 25000, "end_us": times[7] + 25000,
                  "bins": 25, "bin_width_us": 2000},
        "context": {"start_us": times[7] - 100000, "end_us": times[7] + 100000,
                    "bins": 20, "bin_width_us": 10000}}


def test_temporal_inventory_uses_largest_window_including_rgb_only(current_frame_fixture, monkeypatch):
    root = current_frame_fixture[0]
    with small_dataset(root, split="val", temporal_event_windows=TEMPORAL_WINDOWS) as events:
        assert events.sample_ids == [f"seq:{index}" for index in range(2, 15)]
        assert events.skipped_boundary_sample_ids == ["seq:0", "seq:1", "seq:15", "seq:16"]
        event_ids = events.sample_ids.copy()
    def fail(*_):
        raise AssertionError("RGB-only inventory must not read event arrays")
    monkeypatch.setattr(EventStream, "read_events", fail)
    with small_dataset(root, split="val", include_events=False,
                       temporal_event_windows=TEMPORAL_WINDOWS) as rgb:
        assert rgb.sample_ids == event_ids
        assert "temporal_events" not in rgb[0]
        assert "temporal_event_windows" in rgb[0]["meta"]
        assert rgb.metadata["inventory_event_window_us"] == 200000
    with small_dataset(root, split="val", include_events=False, require_labels=True,
                       temporal_event_windows=TEMPORAL_WINDOWS) as labeled:
        assert labeled.sample_ids == [f"seq:{index}" for index in range(2, 15) if index not in (4, 9)]


def test_context_events_cannot_change_local_activity_or_local_features(current_frame_fixture):
    root, path, times, _ = current_frame_fixture
    # This fixture downsamples 480x640 to 32x64. Put isolated events next to
    # bilinear sample centers so both their old and changed positions survive.
    with h5py.File(path / "events/left/events.h5", "r+") as handle:
        handle["events/x"][:] = 44
        handle["events/y"][:] = 37
    with small_dataset(root, sample_ids=["seq:4"], temporal_event_windows=TEMPORAL_WINDOWS) as dataset:
        before = dataset[0]
    assert before["centered_events"].count_nonzero() > 0
    assert before["temporal_events"]["local"].count_nonzero() > 0
    assert before["temporal_events"]["context"].count_nonzero() > 0
    with h5py.File(path / "events/left/events.h5", "r+") as handle:
        timestamps = handle["events/t"][:] + handle["t_offset"][()]
        context_only = np.flatnonzero((timestamps >= times[4] - 100000) &
                                     (timestamps < times[4] - 25000))
        handle["events/x"][context_only] = 604
        handle["events/p"][context_only] = 1
    with small_dataset(root, sample_ids=["seq:4"], temporal_event_windows=TEMPORAL_WINDOWS) as dataset:
        after = dataset[0]
    assert after["temporal_events"]["context"].count_nonzero() > 0
    for key in ("centered_events", "event_activity"):
        torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
    torch.testing.assert_close(before["temporal_events"]["local"], after["temporal_events"]["local"],
                               rtol=0, atol=0)
    assert not torch.equal(before["temporal_events"]["context"], after["temporal_events"]["context"])


def test_temporal_teacher_reads_all_phase_rgb_targets(current_frame_fixture, monkeypatch):
    root, path, _, _ = current_frame_fixture
    (path / "object_detections/left/tracks.npy").unlink()
    decoded = []
    original = RGBSequenceReader.read_image

    def record(self, index):
        decoded.append(index)
        return original(self, index)

    monkeypatch.setattr(RGBSequenceReader, "read_image", record)
    with small_dataset(root, temporal_event_windows=TEMPORAL_WINDOWS) as dataset:
        for index in range(len(dataset)):
            sample = dataset[index]
            assert sample["meta"]["phase"] == sample["meta"]["target_index"] % 4
            assert "anchor_rgb" not in sample and "target" not in sample
    assert decoded == list(range(2, 15))


def test_temporal_branches_share_flip_and_collate_stack(current_frame_fixture):
    root = current_frame_fixture[0]
    kwargs = dict(temporal_event_windows=TEMPORAL_WINDOWS, require_labels=True,
                  split="val", sample_ids=["seq:6", "seq:7"])
    with small_dataset(root, **kwargs) as dataset:
        samples = [dataset[index] for index in range(2)]
    with small_dataset(root, horizontal_flip_prob=1., **kwargs) as dataset:
        flipped = dataset[0]
    for name in ("local", "context"):
        torch.testing.assert_close(flipped["temporal_events"][name],
                                   samples[0]["temporal_events"][name].flip(-1))
    batch = collate_current_frame(samples)
    assert batch["temporal_events"]["local"].shape == (2, 25, 2, 32, 64)
    assert batch["temporal_events"]["context"].shape == (2, 20, 2, 32, 64)
    assert batch["centered_events"].shape == (2, 20, 32, 64)
    assert batch["targets"][0] is samples[0]["target"]
    with small_dataset(root, split="val", sample_ids=["seq:6"]) as dataset:
        legacy = dataset[0]
    with pytest.raises(ValueError, match="temporal_events"):
        collate_current_frame([dict(samples[0], target=None), dict(legacy, target=None)])


def test_collate_rejects_temporal_specs_that_have_same_shape_but_different_duration(current_frame_fixture):
    root = current_frame_fixture[0]
    with small_dataset(root, temporal_event_windows=TEMPORAL_WINDOWS) as dataset:
        original = dataset[0]
    changed = [dict(spec) for spec in TEMPORAL_WINDOWS]
    changed[1]["window_us"] = 100000
    with small_dataset(root, temporal_event_windows=changed) as dataset:
        shorter = dataset[0]
    with pytest.raises(ValueError, match="lengths or bins"):
        collate_current_frame([original, shorter])
    shorter["temporal_events"]["renamed"] = shorter["temporal_events"].pop("context")
    with pytest.raises(ValueError, match="window names"):
        collate_current_frame([original, shorter])


def test_temporal_factory_preserves_window_spec_and_legacy_default(current_frame_fixture):
    config = {"data": {"root": str(current_frame_fixture[0]), "image_size": [28, 56],
                       "temporal_event_windows": TEMPORAL_WINDOWS, "horizontal_flip_prob": 0.},
              "model": {"event": {"input_size": [32, 64]}}}
    with current_frame_dataset_from_config(config, "val") as dataset:
        assert dataset.metadata["temporal_event_windows"] == TEMPORAL_WINDOWS
        assert dataset.sample_ids[0] == "seq:2"
    del config["data"]["temporal_event_windows"]
    with current_frame_dataset_from_config(config, "val") as dataset:
        assert "temporal_event_windows" not in dataset.metadata
        assert "temporal_events" not in dataset[0]
        assert dataset.sample_ids[0] == "seq:1"


@pytest.mark.parametrize("windows", [
    [], {}, True, "local", [{"name": "local", "window_us": 50000}],
    [{"name": "local", "window_us": 50000, "bins": 25, "extra": True}],
    [{"name": "", "window_us": 50000, "bins": 25}],
    [{"name": True, "window_us": 50000, "bins": 25}],
    [{"name": "not a name", "window_us": 50000, "bins": 25}],
    [TEMPORAL_WINDOWS[0], TEMPORAL_WINDOWS[0]],
    [{"name": "local", "window_us": True, "bins": 1}],
    [{"name": "local", "window_us": 50000., "bins": 25}],
    [{"name": "local", "window_us": 0, "bins": 1}],
    [{"name": "local", "window_us": 50001, "bins": 3}],
    [{"name": "local", "window_us": 50000, "bins": 3}],
    [{"name": "local", "window_us": 50000, "bins": True}],
    [{"name": "local", "window_us": 50000, "bins": 0}],
    [{"name": "local", "window_us": 50000, "bins": 25.}],
])
def test_invalid_temporal_windows_fail_before_io(tmp_path, windows):
    with pytest.raises(ValueError):
        small_dataset(tmp_path, temporal_event_windows=windows)
