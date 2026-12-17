"""Event-only next-window and fixed-cutoff forecasting on continuous DSEC clips."""

from pathlib import Path

import numpy as np
import torch

from .definitions import DEFAULT_SPLITS, MissingDataError, require_int
from .event_reader import EventStream, H5HandleCache
from .events import COORDINATE_FRAME, events_to_occupancy, load_event_windows
from .rgb import _size


class EventSSLDataset:
    """Read timestamp metadata and events without RGB images or detection labels.

    The original recipe supervises the next window at every history endpoint.
    Direct supervision uses disjoint future windows after the last endpoint.
    """

    def __init__(self, root, split="train", context_frames=4, stride=1, tolerance_us=1000,
                 sequences=None, sample_ids=None, horizontal_flip_prob=0.0, event_bins=10,
                 event_size=(512, 1024), event_window_us=50000, event_target_size=(128, 256),
                 grid_size=(32, 64), event_activity_threshold=1, horizon_steps=1):
        require_int(context_frames, "context_frames", 1)
        require_int(horizon_steps, "horizon_steps", 1)
        require_int(stride, "stride", 1)
        require_int(tolerance_us, "tolerance_us", 0)
        require_int(event_bins, "event_bins", 1)
        require_int(event_activity_threshold, "event_activity_threshold", 1)
        if event_window_us != 50000:
            raise ValueError("Event SSL uses 50 ms observed and future windows")
        if split not in DEFAULT_SPLITS:
            raise ValueError(f"Unknown DSEC split: {split!r}")
        if not 0 <= horizontal_flip_prob <= 1:
            raise ValueError("horizontal_flip_prob must be in [0, 1]")
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.context_frames = int(context_frames)
        self.horizon_steps = int(horizon_steps)
        self.stride = int(stride)
        self.tolerance_us = int(tolerance_us)
        self.horizontal_flip_prob = float(horizontal_flip_prob)
        self.event_bins = int(event_bins)
        self.event_size = _size(event_size)
        self.event_window_us = int(event_window_us)
        self.event_target_size = _size(event_target_size)
        self.grid_size = _size(grid_size)
        self.event_activity_threshold = int(event_activity_threshold)
        self.sequences = DEFAULT_SPLITS[split] if sequences is None else tuple(sequences)
        if len(set(self.sequences)) != len(self.sequences):
            raise ValueError("sequences must not contain duplicates")
        invalid = set(self.sequences) - set(DEFAULT_SPLITS[split])
        if invalid:
            raise ValueError(f"Sequences outside the fixed {split} split: {sorted(invalid)}")
        self.timestamps = {}
        self._event_handles = H5HandleCache(max_open=8)
        self._event_streams = {}
        inventory = self._build_windows()
        self.full_inventory_size = len(inventory)
        self.source_indices = list(range(len(inventory)))
        if sample_ids is not None:
            if isinstance(sample_ids, (str, bytes)):
                raise ValueError("sample_ids must be a sequence of unique IDs")
            ids = list(sample_ids)
            if any(not isinstance(item, str) for item in ids) or len(set(ids)) != len(ids):
                raise ValueError("sample_ids must be unique strings")
            lookup = {f"{name}:{end}": index for index, (name, end) in enumerate(inventory)}
            missing = [item for item in ids if item not in lookup]
            if missing:
                raise ValueError(f"Sample IDs not in the Event SSL inventory: {missing[:5]}")
            self.source_indices = [lookup[item] for item in ids]
        self.windows = [inventory[index] for index in self.source_indices]
        self.sample_ids = [f"{name}:{end}" for name, end in self.windows]

    def _sequence_path(self, name):
        directory = "test" if self.split == "test" else "train"
        return self.root / directory / name

    def _stream(self, name):
        if name not in self._event_streams:
            path = self._sequence_path(name) / "events/left/events.h5"
            if not path.is_file():
                raise MissingDataError(f"Missing DSEC events: {path}")
            self._event_streams[name] = EventStream(path, self._event_handles)
        return self._event_streams[name]

    def _build_windows(self):
        windows = []
        try:
            for name in self.sequences:
                filename = self._sequence_path(name) / "images/timestamps.txt"
                times = np.loadtxt(filename, dtype=np.int64, ndmin=1)
                self.timestamps[name] = times
                invalid = np.abs(np.diff(times) - self.event_window_us) > self.tolerance_us
                prefix = np.concatenate(([0], np.cumsum(invalid)))
                available_start, available_end = self._stream(name).available_time_range
                for end in range(self.context_frames, len(times) - self.horizon_steps, self.stride):
                    boundary = end - self.context_frames
                    if prefix[end + self.horizon_steps] != prefix[boundary]:
                        continue
                    first_start = int(times[boundary + 1]) - self.event_window_us
                    last_stop = int(times[end]) + self.horizon_steps * self.event_window_us
                    if first_start >= available_start and last_stop <= available_end:
                        windows.append((name, end))
        finally:
            self._event_handles.close()
        return windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        name, end = self.windows[index]
        times = self.timestamps[name][end - self.context_frames + 1:end + 1]
        stream = self._stream(name)
        direct = self.horizon_steps > 1
        sample = load_event_windows(
            stream, times, event_size=self.event_size, bins=self.event_bins,
            window_us=self.event_window_us, grid_size=self.grid_size,
            activity_threshold=self.event_activity_threshold,
            future_target_size=None if direct else self.event_target_size,
        )
        target_starts = times
        if direct:
            # One contiguous read. Forty 5 ms bins give exactly the four
            # half-open targets, independent of jitter in future timestamps.
            start = int(times[-1])
            stop = start + self.horizon_steps * self.event_window_us
            target_starts = start + np.arange(self.horizon_steps) * self.event_window_us
            occupancy = events_to_occupancy(
                stream.read_events(start, stop), start, stop, self.event_target_size,
                bins=self.horizon_steps * self.event_bins,
            )
            sample["future_event_target"] = occupancy.unflatten(0, (self.horizon_steps, self.event_bins))
        flipped = self.horizontal_flip_prob > 0 and torch.rand(()).item() < self.horizontal_flip_prob
        if flipped:
            sample["history_events"] = sample["history_events"].flip(-1)
            sample["future_event_target"] = sample["future_event_target"].flip(-1)
            sample["event_activity"] = sample["event_activity"].reshape(
                self.context_frames, *self.grid_size).flip(-1).flatten(1)
        sample["meta"] = {
            "sample_id": f"{name}:{end}", "input_cutoff_us": int(times[-1]),
            "event_start_us": (times - self.event_window_us).tolist(),
            "event_end_us": times.tolist(), "future_event_start_us": target_starts.tolist(),
            "future_event_end_us": (target_starts + self.event_window_us).tolist(),
            "horizontal_flipped": bool(flipped), "coordinate_frame": COORDINATE_FRAME,
        }
        return sample

    def close(self):
        self._event_handles.close()
        self._event_streams.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_event_streams"] = {}
        return state

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
