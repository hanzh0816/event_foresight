"""Current-frame data for the fixed-window, 5 Hz Event-to-DINO teacher.

The phase is the original sequence frame index modulo four, never an index in
a filtered/sliding inventory. Discontinuous four-frame blocks are excluded
without changing later phases. Centered windows are half open. The legacy
50 ms histogram and activity mask are retained when optional temporal branches
are enabled. Incomplete boundaries of the largest requested window are excluded
from both event and RGB-only datasets so their evaluation inventories agree.
"""

import os
from pathlib import Path

import numpy as np
import torch

from .definitions import DEFAULT_SPLITS, HEIGHT, WIDTH, MissingDataError, require_int
from .event_reader import EventStream, H5HandleCache
from .events import COORDINATE_FRAME, events_to_temporal_voxel, events_to_voxel
from .reader import RGBSequenceReader
from .rgb import _size, preprocess_rgb


class _CurrentFrameReader(RGBSequenceReader):
    """Reuse target parsing, but do not open annotations for feature alignment."""

    def __init__(self, path, read_labels):
        if read_labels:
            super().__init__(path)
            return
        self.path = Path(path).expanduser().resolve()
        self.name = self.path.name
        self.image_dir = self.path / "images/left/distorted"
        self.timestamps = np.loadtxt(self.path / "images/timestamps.txt", dtype=np.int64, ndmin=1)
        self.image_files = [self.image_dir / f"{i:06d}.png" for i in range(len(self.timestamps))]
        self.tracks = None

    def read_target(self, index):
        if self.tracks is None:
            raise ValueError("This teacher reader does not load detection labels")
        return super().read_target(index)


def _phases(value):
    if isinstance(value, (str, bytes)):
        raise ValueError("phases must be a nonempty sequence of unique integers in [0, 3]")
    try:
        phases = tuple(value)
    except TypeError as exc:
        raise ValueError("phases must be a nonempty sequence of unique integers in [0, 3]") from exc
    for phase in phases:
        require_int(phase, "phase", 0)
        if phase > 3:
            raise ValueError("phase must be in [0, 3]")
    if not phases or len(set(phases)) != len(phases):
        raise ValueError("phases must be nonempty and contain no duplicates")
    return tuple(int(phase) for phase in phases)


def validate_temporal_event_windows(value):
    """Normalize fixed centered branches without silently rounding bin times."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("temporal_event_windows must be a nonempty list of window mappings")
    windows, names = [], set()
    for spec in value:
        if not isinstance(spec, dict) or set(spec) != {"name", "window_us", "bins"}:
            raise ValueError("Each temporal event window must contain only name, window_us and bins")
        name, window_us, bins = spec["name"], spec["window_us"], spec["bins"]
        if not isinstance(name, str) or not name.isidentifier() or name in names:
            raise ValueError("Temporal event window names must be unique nonempty identifiers")
        require_int(window_us, "temporal event window_us", 2)
        require_int(bins, "temporal event bins", 1)
        if window_us % 2 or window_us % bins:
            raise ValueError("Temporal window_us must be even and divisible by bins")
        names.add(name)
        windows.append(dict(name=name, window_us=int(window_us), bins=int(bins)))
    return tuple(windows)


class CurrentFrameDataset:
    """One RGB target and optional fixed, independent centered event windows.

    Feature-alignment data need no annotations and retain unlabeled keyframes.
    Detection data retain only targets with nondegenerate boxes, exactly as in
    the shared COCO evaluator. Training is restricted to global phase zero.
    ``include_anchor`` loads the previous (or current) phase-zero RGB frame for
    the explicit inactive-patch fallback diagnostic; it is off by default.

    ``windows`` use the current frame index, with prediction_frames=0 and
    history_frames=1, allowing FutureDetectionEvaluator to score the same
    current-frame targets without changing its box/metric implementation.
    """

    keyframe_stride = 4
    keyframe_phase = 0
    frame_interval_us = 50000
    event_window_us = 50000
    history_frames = sample_history_frames = window_history_frames = context_frames = 1
    prediction_frames = prediction_ms = history_ms = 0

    def __init__(self, root, split="train", image_size=(448, 896), *,
                 include_events=True, require_labels=False, phases=None,
                 include_anchor=False, sequences=None, sample_ids=None,
                 tolerance_us=1000, horizontal_flip_prob=0.0,
                 event_bins=10, event_size=(512, 1024), event_window_us=50000,
                 event_activity_threshold=1, temporal_event_windows=None):
        if split not in DEFAULT_SPLITS:
            raise ValueError(f"Unknown DSEC split: {split!r}")
        for name, value in (("include_events", include_events), ("require_labels", require_labels),
                            ("include_anchor", include_anchor)):
            if type(value) is not bool:
                raise ValueError(f"{name} must be a boolean")
        require_int(tolerance_us, "tolerance_us", 0)
        if tolerance_us >= self.frame_interval_us // 2:
            raise ValueError("tolerance_us must be less than half the 50 ms frame interval")
        require_int(event_bins, "event_bins", 1)
        if event_bins != 10:
            raise ValueError("The centered-window teacher requires event_bins=10 per polarity")
        if type(event_window_us) is not int or event_window_us != self.event_window_us:
            raise ValueError("The centered-window teacher requires event_window_us=50000")
        require_int(event_activity_threshold, "event_activity_threshold", 1)
        self.temporal_event_windows = validate_temporal_event_windows(temporal_event_windows)
        self.inventory_event_window_us = max(
            [self.event_window_us] + [spec["window_us"] for spec in self.temporal_event_windows or ()])
        if (type(horizontal_flip_prob) not in (int, float)
                or not 0 <= horizontal_flip_prob <= 1):
            raise ValueError("horizontal_flip_prob must be in [0, 1]")
        self.phases = _phases((0,) if phases is None and split == "train" else
                              (0, 1, 2, 3) if phases is None else phases)
        if split == "train" and self.phases != (0,):
            raise ValueError("Teacher/current-frame detector training uses only global 5 Hz phase zero")
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.image_size = _size(image_size)
        if any(size % 14 for size in self.image_size):
            raise ValueError("image_size must be divisible by patch_size 14")
        self.grid_size = tuple(size // 14 for size in self.image_size)
        self.event_size = _size(event_size)
        self.event_bins = int(event_bins)
        self.event_activity_threshold = int(event_activity_threshold)
        self.tolerance_us = int(tolerance_us)
        self.include_events, self.require_labels = include_events, require_labels
        self.include_anchor = include_anchor
        self.horizontal_flip_prob = float(horizontal_flip_prob)
        self.selected_sequences = None if sequences is None else tuple(sequences)
        self.sequences = DEFAULT_SPLITS[split] if sequences is None else self.selected_sequences
        if len(set(self.sequences)) != len(self.sequences):
            raise ValueError("sequences must not contain duplicates")
        invalid = set(self.sequences) - set(DEFAULT_SPLITS[split])
        if invalid:
            raise ValueError(f"Sequences outside the fixed {split} split: {sorted(invalid)}")
        self.timestamps, self._readers, self._event_streams = {}, {}, {}
        self._reader_pid = os.getpid()
        self._event_handles = H5HandleCache(max_open=8)
        self.skipped_boundary_sample_ids = []
        self.skipped_timing_sample_ids = []
        self.timing_discontinuities = []
        inventory = self._build_windows()
        self.full_inventory_size = len(inventory)
        self.source_indices = list(range(len(inventory)))
        if sample_ids is not None:
            if isinstance(sample_ids, (str, bytes)):
                raise ValueError("sample_ids must be a sequence of unique IDs")
            ids = list(sample_ids)
            if any(not isinstance(value, str) for value in ids) or len(set(ids)) != len(ids):
                raise ValueError("sample_ids must be unique strings")
            lookup = {f"{name}:{frame}": index for index, (name, frame) in enumerate(inventory)}
            missing = [value for value in ids if value not in lookup]
            if missing:
                raise ValueError(f"Sample IDs not in the selected current-frame inventory: {missing[:5]}")
            self.source_indices = [lookup[value] for value in ids]
        self.windows = [inventory[index] for index in self.source_indices]
        self.sample_ids = [f"{name}:{frame}" for name, frame in self.windows]

    @property
    def metadata(self):
        metadata = dict(task="current_frame_detection" if self.require_labels else "event_to_dino_alignment",
                    split=self.split, keyframe_stride=self.keyframe_stride,
                    keyframe_phase=self.keyframe_phase, phases=list(self.phases),
                    frame_interval_us=self.frame_interval_us, event_window_us=self.event_window_us,
                    event_window="[target_timestamp_us-25000,target_timestamp_us+25000)",
                    coordinate_frame=COORDINATE_FRAME,
                    require_labels=self.require_labels, include_events=self.include_events,
                    include_anchor=self.include_anchor, num_samples=len(self),
                    full_inventory_size=self.full_inventory_size,
                    skipped_boundary_sample_ids=list(self.skipped_boundary_sample_ids),
                    skipped_timing_sample_ids=list(self.skipped_timing_sample_ids),
                    timing_discontinuities=list(self.timing_discontinuities))
        if self.temporal_event_windows is not None:
            metadata.update(
                temporal_event_windows=[dict(spec) for spec in self.temporal_event_windows],
                temporal_event_layout="time,polarity,height,width",
                temporal_event_polarities=["negative", "positive"],
                inventory_event_window_us=self.inventory_event_window_us)
        return metadata

    def reader(self, sequence):
        if sequence not in self.sequences:
            raise ValueError(f"Sequence is outside the selected inventory: {sequence}")
        directory = "test" if self.split == "test" else "train"
        return _CurrentFrameReader(self.root / directory / sequence, self.require_labels)

    def _reader(self, sequence):
        if self._reader_pid != os.getpid():
            for reader in self._readers.values():
                reader.close()
            self._readers = {}
            self._reader_pid = os.getpid()
        if sequence not in self._readers:
            self._readers[sequence] = self.reader(sequence)
        return self._readers[sequence]

    def _stream(self, sequence):
        if sequence not in self._event_streams:
            directory = "test" if self.split == "test" else "train"
            path = self.root / directory / sequence / "events/left/events.h5"
            if not path.is_file():
                raise MissingDataError(f"Missing DSEC events needed for centered-window inventory: {path}")
            self._event_streams[sequence] = EventStream(path, self._event_handles)
        return self._event_streams[sequence]

    def _build_windows(self):
        inventory = []
        try:
            for name in self.sequences:
                with self.reader(name) as reader:
                    times = reader.timestamps.copy()
                    if not len(times):
                        raise MissingDataError(f"{name}: empty RGB timestamp sequence")
                    differences = np.diff(times)
                    nonmonotonic = np.flatnonzero(differences <= 0)
                    if len(nonmonotonic):
                        frame = int(nonmonotonic[0])
                        raise MissingDataError(
                            f"{name}: RGB timestamps must be strictly increasing; "
                            f"frames {frame}/{frame + 1} are nonmonotonic")
                    bad = np.abs(differences - self.frame_interval_us) > self.tolerance_us
                    prefix = np.concatenate(([0], np.cumsum(bad)))
                    self.timing_discontinuities.extend(
                        dict(sequence=name, start_index=int(frame), end_index=int(frame + 1),
                             interval_us=int(differences[frame])) for frame in np.flatnonzero(bad))
                    self.timestamps[name] = times
                    available_start, available_end = self._stream(name).available_time_range
                    for frame, timestamp in enumerate(times):
                        if frame % self.keyframe_stride not in self.phases:
                            continue
                        # A block contains its keyframe plus three hidden phases.
                        # Check its internal intervals and the interval entering
                        # its anchor, but never renumber surviving source frames.
                        anchor = frame - frame % self.keyframe_stride
                        first_interval = max(anchor - 1, 0)
                        last_interval = min(anchor + self.keyframe_stride - 1, len(times) - 1)
                        if prefix[last_interval] != prefix[first_interval]:
                            self.skipped_timing_sample_ids.append(f"{name}:{frame}")
                            continue
                        timestamp = int(timestamp)
                        half_window = self.inventory_event_window_us // 2
                        if timestamp - half_window < available_start or timestamp + half_window > available_end:
                            self.skipped_boundary_sample_ids.append(f"{name}:{frame}")
                            continue
                        if self.require_labels and not len(reader.read_target(frame).boxes):
                            continue
                        inventory.append((name, frame))
        finally:
            self._event_handles.close()
        return inventory

    def _image(self, reader, frame):
        pixels = reader.read_image(frame).image
        if pixels.shape[:2] != (HEIGHT, WIDTH):
            raise MissingDataError(
                f"{reader.name}/{frame:06d}: centered Event-to-DINO requires dsec-det remapped RGB "
                f"in images/left/distorted at {HEIGHT}x{WIDTH}; got {pixels.shape[:2]}")
        return preprocess_rgb(pixels, self.image_size)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        name, frame = self.windows[index]
        reader = self._reader(name)
        timestamp = int(self.timestamps[name][frame])
        phase = frame % self.keyframe_stride
        anchor_index = frame - phase
        sample = {
            "current_rgb": self._image(reader, frame),
            "meta": dict(sample_id=f"{name}:{frame}", target_id=f"{name}/{frame:06d}",
                         target_index=frame, frame_index=frame, target_timestamp_us=timestamp,
                         phase=phase, phase_offset_ms=phase * 50,
                         actual_phase_offset_ms=float(timestamp - self.timestamps[name][anchor_index]) / 1000,
                         keyframe_stride=self.keyframe_stride, keyframe_phase=self.keyframe_phase,
                         event_start_us=timestamp - 25000, event_end_us=timestamp + 25000,
                         coordinate_frame=COORDINATE_FRAME, prediction_frames=0),
        }
        if self.temporal_event_windows is not None:
            sample["meta"]["temporal_event_windows"] = {
                spec["name"]: dict(
                    start_us=timestamp - spec["window_us"] // 2,
                    end_us=timestamp + spec["window_us"] // 2,
                    bins=spec["bins"], bin_width_us=spec["window_us"] // spec["bins"])
                for spec in self.temporal_event_windows}
        if self.require_labels:
            target = reader.read_target(frame)
            xyxy = torch.from_numpy(target.boxes.copy()) / torch.tensor([WIDTH, HEIGHT, WIDTH, HEIGHT])
            x0, y0, x1, y1 = xyxy.unbind(-1)
            sample["target"] = {
                "boxes": torch.stack(((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0), dim=-1),
                "labels": torch.from_numpy(target.class_ids.copy()),
            }
        if self.include_events:
            start, stop = timestamp - 25000, timestamp + 25000
            half_window = self.inventory_event_window_us // 2
            events = self._stream(name).read_events(timestamp - half_window, timestamp + half_window)
            sample["centered_events"], sample["event_activity"] = events_to_voxel(
                events, start, stop, self.event_size,
                bins=self.event_bins, grid_size=self.grid_size,
                activity_threshold=self.event_activity_threshold)
            if self.temporal_event_windows is not None:
                sample["temporal_events"] = {}
                for spec in self.temporal_event_windows:
                    half_window = spec["window_us"] // 2
                    sample["temporal_events"][spec["name"]] = events_to_temporal_voxel(
                        events, timestamp - half_window, timestamp + half_window,
                        self.event_size, bins=spec["bins"])
        if self.include_anchor:
            anchor = frame - phase
            sample["anchor_rgb"] = sample["current_rgb"] if anchor == frame else self._image(reader, anchor)
            sample["meta"].update(anchor_index=anchor, anchor_timestamp_us=int(self.timestamps[name][anchor]))
        flipped = self.horizontal_flip_prob > 0 and torch.rand(()).item() < self.horizontal_flip_prob
        sample["meta"]["horizontal_flipped"] = bool(flipped)
        if flipped:
            for key in ("current_rgb", "centered_events", "anchor_rgb"):
                if key in sample:
                    sample[key] = sample[key].flip(-1)
            if "event_activity" in sample:
                sample["event_activity"] = sample["event_activity"].reshape(*self.grid_size).flip(-1).flatten()
            if "temporal_events" in sample:
                sample["temporal_events"] = {
                    name: voxel.flip(-1) for name, voxel in sample["temporal_events"].items()}
            if "target" in sample:
                sample["target"]["boxes"][:, 0] = 1 - sample["target"]["boxes"][:, 0]
        return sample

    def ground_truth(self):
        """Yield original-coordinate, unaugmented (sample_id, DetectionTarget)."""
        if not self.require_labels:
            raise ValueError("Detection ground truth is unavailable in unlabeled teacher mode")
        for sample_id, (name, frame) in zip(self.sample_ids, self.windows):
            yield sample_id, self._reader(name).read_target(frame)

    def close(self):
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()
        self._event_handles.close()
        self._event_streams.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_readers"], state["_event_streams"] = {}, {}
        return state

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def collate_current_frame(samples):
    if not samples:
        raise ValueError("Cannot collate an empty current-frame batch")
    batch = {"meta": [sample["meta"] for sample in samples]}
    for key in ("current_rgb", "centered_events", "event_activity", "temporal_events", "anchor_rgb", "target"):
        present = [key in sample for sample in samples]
        if any(present) and not all(present):
            raise ValueError(f"Cannot mix samples with and without {key}")
        if all(present):
            values = [sample[key] for sample in samples]
            if key == "target":
                batch["targets"] = values
            elif key == "temporal_events":
                names = tuple(values[0])
                if any(set(value) != set(names) for value in values):
                    raise ValueError("Cannot mix temporal_events with different window names")
                specs = [sample["meta"].get("temporal_event_windows") for sample in samples]
                signature = lambda spec: None if spec is None else {
                    name: (item["end_us"] - item["start_us"], item["bins"])
                    for name, item in spec.items()}
                if any(signature(spec) != signature(specs[0]) for spec in specs[1:]):
                    raise ValueError("Cannot mix temporal_events with different window lengths or bins")
                batch[key] = {name: torch.stack([value[name] for value in values]) for name in names}
            else:
                batch[key] = torch.stack(values)
    return batch


def current_frame_dataset_from_config(config, split, *, include_events=True,
                                      require_labels=False, phases=None,
                                      include_anchor=False, **overrides):
    """Build current-frame data without applying the forecasting-history gate."""
    data = config["data"]
    event = config.get("model", {}).get("event", {})
    kwargs = dict(
        root=data["root"], split=split, image_size=data.get("image_size", (448, 896)),
        include_events=include_events, require_labels=require_labels,
        phases=data.get(f"{split}_phases") if phases is None else phases,
        include_anchor=include_anchor, sequences=data.get(f"{split}_sequences"),
        sample_ids=data.get(f"{split}_sample_ids"), tolerance_us=data.get("tolerance_us", 1000),
        event_bins=data.get("event_bins", 10), event_size=event.get("input_size", (512, 1024)),
        event_window_us=data.get("event_window_us", 50000),
        event_activity_threshold=data.get("event_activity_threshold", 1),
        temporal_event_windows=data.get("temporal_event_windows"),
        horizontal_flip_prob=data.get("horizontal_flip_prob", 0.5) if split == "train" else 0.0,
    )
    kwargs.update(overrides)
    return CurrentFrameDataset(**kwargs)
