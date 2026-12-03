"""Keep HDF5 chunk caches alive across reads without sharing live worker handles."""

from collections import Counter
from pathlib import Path
import pickle

import h5py
import numpy as np
import pytest

from foresight.data import event_reader
from foresight.data.current_frame import CurrentFrameDataset
from foresight.data.definitions import DEFAULT_SPLITS
from foresight.data.event_reader import EventStream, H5HandleCache
from foresight.data.events import EventRGBDataset


OFFSET_US = 50_000_000_000
FIELDS = ("t", "x", "y", "p")


def write_stream(path, local_times, *, index_buckets=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    local_times = np.asarray(local_times, dtype=np.int64)
    arrays = {
        "t": local_times,
        "x": (np.arange(len(local_times)) % 640).astype(np.uint16),
        "y": (np.arange(len(local_times)) % 480).astype(np.uint16),
        "p": (np.arange(len(local_times)) % 2).astype(np.uint8),
    }
    if index_buckets is None:
        index_buckets = int(local_times[-1]) // 1000 + 2
    with h5py.File(path, "w") as handle:
        for key, values in arrays.items():
            handle.create_dataset(f"events/{key}", data=values,
                                  chunks=(min(4, len(values)),), compression="gzip")
        handle["t_offset"] = OFFSET_US
        handle["ms_to_idx"] = np.searchsorted(local_times, np.arange(index_buckets) * 1000)
    with h5py.File(path, "r") as handle:
        expected = {key: handle[f"events/{key}"][:] for key in FIELDS}
        expected["t"] = expected["t"] + int(handle["t_offset"][()])
    return expected


def assert_events_equal(actual, expected, start_us, end_us):
    keep = (expected["t"] >= start_us) & (expected["t"] < end_us)
    for key in FIELDS:
        np.testing.assert_array_equal(actual[key], expected[key][keep])


@pytest.fixture
def event_file(tmp_path):
    path = tmp_path / "events.h5"
    expected = write_stream(path, [0, 100, 999, 1000, 1000, 1001, 1999, 2000,
                                   2000, 2100, 2999, 3000, 3000, 3500, 4500,
                                   4500, 4999])
    return path, expected


@pytest.mark.parametrize("dataset_type", [CurrentFrameDataset, EventRGBDataset])
def test_mixed_sequence_reads_reuse_files_and_event_datasets(tmp_path, monkeypatch, dataset_type):
    sequences = tuple(f"seq{index:02d}" for index in range(10))
    monkeypatch.setitem(DEFAULT_SPLITS, "train", sequences)
    times = OFFSET_US + np.array([50_000, 100_000, 150_000], dtype=np.int64)
    track_dtype = np.dtype([
        ("t", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"), ("h", "<f4"),
        ("class_id", "u1"), ("class_confidence", "<f4"), ("track_id", "<u4"),
    ])
    expected_by_sequence = {}
    paths = {}
    for sequence in sequences:
        directory = tmp_path / "train" / sequence
        (directory / "images").mkdir(parents=True)
        np.savetxt(directory / "images/timestamps.txt", times, fmt="%d")
        (directory / "object_detections/left").mkdir(parents=True)
        tracks = np.array([(time, 10, 20, 30, 40, 2, 1., index)
                           for index, time in enumerate(times)], dtype=track_dtype)
        np.save(directory / "object_detections/left/tracks.npy", tracks)
        paths[sequence] = directory / "events/left/events.h5"
        expected_by_sequence[sequence] = write_stream(
            paths[sequence], np.arange(0, 200_001, 1000))

    kwargs = {"sample_history_frames": 1, "context_frames": 1} if dataset_type is EventRGBDataset else {}
    with dataset_type(tmp_path, image_size=(28, 56), event_size=(32, 64), **kwargs) as dataset:
        # Inventory validation has finished and closed its temporary handles.
        opened = Counter()
        original_file = h5py.File

        def record_open(path, *args, **kwargs):
            opened[str(Path(path).resolve())] += 1
            return original_file(path, *args, **kwargs)

        monkeypatch.setattr(event_reader.h5py, "File", record_open)
        dataset_reads = set()
        original_get_dataset = dataset._event_handles.get_dataset

        def record_dataset(path, name):
            dataset_reads.add((str(Path(path).resolve()), name))
            return original_get_dataset(path, name)

        monkeypatch.setattr(dataset._event_handles, "get_dataset", record_dataset)
        first_datasets = {}
        for round_index in range(3):
            # A working set larger than the old eight-file LRU must stay open.
            order = sequences if round_index % 2 == 0 else tuple(reversed(sequences))
            start, stop = OFFSET_US + 50_000, OFFSET_US + 150_000
            for sequence in order:
                actual = dataset._stream(sequence).read_events(start, stop)
                assert_events_equal(actual, expected_by_sequence[sequence], start, stop)
                for field in FIELDS:
                    key = (str(paths[sequence].resolve()), f"events/{field}")
                    assert key in dataset_reads
                    cached = original_get_dataset(paths[sequence], f"events/{field}")
                    if round_index == 0:
                        first_datasets[key] = cached
                    else:
                        assert cached is first_datasets[key]
        assert opened == Counter({str(path.resolve()): 1 for path in paths.values()})
        assert all(value.id.valid for value in first_datasets.values())
    assert all(not value.id.valid for value in first_datasets.values())


@pytest.mark.parametrize("release", ["close_path", "close", "evict"])
def test_releasing_a_file_invalidates_datasets_and_reopens_them(event_file, tmp_path, release):
    path, expected = event_file
    other_path = tmp_path / "other.h5"
    write_stream(other_path, [0, 1000, 2000])
    cache = H5HandleCache(max_open=1)
    try:
        first_file = cache.get(path)
        first = cache.get_dataset(path, "events/t")
        assert cache.get_dataset(path, "events/t") is first
        assert cache.get(path) is first_file
        if release == "close_path":
            cache.close_path(path)
        elif release == "close":
            cache.close()
        else:
            cache.get_dataset(other_path, "events/t")
        assert not first_file.id.valid
        assert not first.id.valid
        reopened = cache.get_dataset(path, "events/t")
        assert reopened is not first and reopened.id.valid
        np.testing.assert_array_equal(reopened[:], expected["t"] - OFFSET_US)
    finally:
        cache.close()
    assert not cache._handles and not cache._datasets


def test_pickling_stream_drops_handles_and_reopens_valid_datasets(event_file):
    path, expected = event_file
    original = EventStream(path)
    restored = None
    try:
        start, stop = OFFSET_US + 1000, OFFSET_US + 4500
        assert_events_equal(original.read_events(start, stop), expected, start, stop)
        original_dataset = original._handles.get_dataset(path, "events/t")
        restored = pickle.loads(pickle.dumps(original))
        assert not restored._handles._handles and not restored._handles._datasets
        assert original_dataset.id.valid
        assert_events_equal(restored.read_events(start, stop), expected, start, stop)
        restored_dataset = restored._handles.get_dataset(path, "events/t")
        assert restored_dataset is not original_dataset and restored_dataset.id.valid
        restored.close()
        assert original_dataset.id.valid
    finally:
        original.close()
        if restored is not None:
            restored.close()


def test_pid_change_discards_inherited_hdf5_objects(event_file, monkeypatch):
    path, expected = event_file
    cache = H5HandleCache()
    stream = EventStream(path, cache)
    try:
        start, stop = OFFSET_US, OFFSET_US + 5000
        stream.read_events(start, stop)
        inherited_file = cache.get(path)
        inherited_dataset = cache.get_dataset(path, "events/t")
        next_pid = cache._pid + 1
        monkeypatch.setattr(event_reader.os, "getpid", lambda: next_pid)
        assert_events_equal(stream.read_events(start, stop), expected, start, stop)
        assert cache._pid == next_pid
        assert not inherited_file.id.valid and not inherited_dataset.id.valid
        reopened = cache.get_dataset(path, "events/t")
        assert reopened is not inherited_dataset and reopened.id.valid
    finally:
        cache.close()


@pytest.mark.parametrize("index_buckets", [None, 3])
def test_cached_reads_preserve_half_open_bounds_and_trailing_bucket_fallback(tmp_path, index_buckets):
    path = tmp_path / "events.h5"
    expected = write_stream(path, [100, 999, 1000, 1000, 1001, 1999, 2000,
                                   2000, 2100, 2999, 3000, 3000, 3500, 4500,
                                   4500, 4999], index_buckets=index_buckets)
    stream = EventStream(path)
    try:
        intervals = [(0, 100), (1000, 1001), (1001, 1002), (2000, 3000),
                     (3000, 4500), (4500, 4999), (4999, 5000), (0, 5000)]
        for start, stop in intervals * 2:
            start, stop = OFFSET_US + start, OFFSET_US + stop
            assert_events_equal(stream.read_events(start, stop), expected, start, stop)
        assert stream._handles.get_dataset(path, "events/t") is stream._handles.get_dataset(path, "events/t")
    finally:
        stream.close()
