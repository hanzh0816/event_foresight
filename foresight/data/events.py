"""Historical event representations in the DSEC detection image coordinate system."""

import numpy as np
import torch
from torch.nn import functional as F

from .definitions import HEIGHT, WIDTH, MissingDataError, WindowUnavailableError, require_int
from .event_reader import EventStream, H5HandleCache
from .rgb import RGBDataset, _size, preprocess_rgb


COORDINATE_FRAME = "left_distorted_event"


def _window_coordinates(events, start_us, end_us, bins, sensor_size):
    require_int(start_us, "start_us")
    require_int(end_us, "end_us")
    require_int(bins, "bins", 1)
    if end_us <= start_us:
        raise ValueError("Event windows require start_us < end_us")
    height, width = _size(sensor_size)
    arrays = {key: np.asarray(events[key]) for key in ("t", "x", "y", "p")}
    if any(value.ndim != 1 for value in arrays.values()):
        raise ValueError("Event arrays must be one-dimensional")
    if len({len(value) for value in arrays.values()}) != 1:
        raise ValueError("Event arrays must have equal lengths")
    if any(not np.issubdtype(value.dtype, np.integer) for value in arrays.values()):
        raise ValueError("DSEC timestamps, coordinates and polarities must be integers")
    keep = (arrays["t"] >= start_us) & (arrays["t"] < end_us)
    t, x, y, p = (arrays[key][keep].astype(np.int64, copy=False) for key in ("t", "x", "y", "p"))
    if np.any((p != 0) & (p != 1)):
        raise ValueError("DSEC polarity must be 0 (negative) or 1 (positive)")
    if np.any((x < 0) | (x >= width) | (y < 0) | (y >= height)):
        raise ValueError(f"Event coordinates must lie in the {width}x{height} raw sensor plane")
    temporal_bin = ((t - start_us) * bins) // (end_us - start_us)
    return temporal_bin, x, y, p


def events_to_voxel(events, start_us, end_us, event_size=(512, 1024), *, bins=10,
                    sensor_size=(HEIGHT, WIDTH), grid_size=(32, 64), activity_threshold=1):
    """Return log-count voxels [2*bins,H,W] and a raw-count patch activity mask.

    Channels are negative bins followed by positive bins, oldest to newest.
    The source plane is cam0: dsec-det's remapped/distorted RGB and tracks
    already share this plane with raw events. Applying rectify_map here would
    move only the events to camRect0 and break their image correspondence.
    Resize uses the same full sensor field of view as RGB preprocessing.
    """
    require_int(activity_threshold, "activity_threshold", 1)
    height, width = _size(sensor_size)
    out_height, out_width = _size(event_size)
    temporal_bin, x, y, p = _window_coordinates(events, start_us, end_us, bins, sensor_size)
    channels = p * bins + temporal_bin
    flat = (channels * height + y) * width + x
    counts = np.bincount(flat, minlength=2 * bins * height * width)
    counts = counts.reshape(2 * bins, height, width).astype(np.float32)
    np.log1p(counts, out=counts)
    voxel = torch.from_numpy(counts)
    if (out_height, out_width) != (height, width):
        voxel = F.interpolate(voxel.unsqueeze(0), size=(out_height, out_width),
                              mode="bilinear", align_corners=False).squeeze(0)
    activity = _event_activity(x, y, sensor_size, grid_size, activity_threshold)
    return voxel, activity


def _event_activity(x, y, sensor_size, grid_size, activity_threshold):
    """Count original events on the shared RGB patch grid before compression."""
    height, width = _size(sensor_size)
    grid_height, grid_width = _size(grid_size)
    patch_x = ((2 * x + 1) * grid_width) // (2 * width)
    patch_y = ((2 * y + 1) * grid_height) // (2 * height)
    patch_counts = np.bincount(patch_y * grid_width + patch_x,
                               minlength=grid_height * grid_width)
    return torch.from_numpy(patch_counts >= activity_threshold)


def events_to_packed(events, start_us, end_us, *, time_bin_us=1000,
                     sensor_size=(HEIGHT, WIDTH), grid_size=(32, 64), activity_threshold=1):
    """Return [N,5] int64 (x,y,time_bin,polarity,count) and patch activity.

    Time bins advance from the observed window's start. Repeated events at
    identical coordinates, time bin and polarity are coalesced with their full
    counts; no log compression, spatial resizing or event subsampling is used.
    """
    height, width = _size(sensor_size)
    bins = (end_us - start_us) // time_bin_us
    temporal_bin, x, y, p = _window_coordinates(events, start_us, end_us, bins, sensor_size)
    flat = ((temporal_bin * 2 + p) * height + y) * width + x
    occupied, counts = np.unique(flat, return_counts=True)
    packed = np.empty((len(occupied), 5), dtype=np.int64)
    packed[:, 0] = occupied % width
    occupied = occupied // width
    packed[:, 1] = occupied % height
    occupied = occupied // height
    packed[:, 2] = occupied // 2
    packed[:, 3] = occupied % 2
    packed[:, 4] = counts
    activity = _event_activity(x, y, sensor_size, grid_size, activity_threshold)
    return torch.from_numpy(packed), activity


def events_to_occupancy(events, start_us, end_us, target_size=(128, 256), *, bins=10,
                        sensor_size=(HEIGHT, WIDTH)):
    """Binary raw-event occupancy [bins,2,H,W], with negative polarity first.

    Spatial bins contain mapped raw pixel centers. No interpolation, count
    compression or normalization from the encoder input enters the target.
    """
    height, width = _size(sensor_size)
    out_height, out_width = _size(target_size)
    temporal_bin, x, y, p = _window_coordinates(events, start_us, end_us, bins, sensor_size)
    target_x = ((2 * x + 1) * out_width) // (2 * width)
    target_y = ((2 * y + 1) * out_height) // (2 * height)
    occupancy = np.zeros((bins, 2, out_height, out_width), dtype=np.bool_)
    occupancy[temporal_bin, p, target_y, target_x] = True
    return torch.from_numpy(occupancy)


def load_event_windows(stream, times, *, event_size, bins, window_us, grid_size,
                       activity_threshold, future_target_size=None, f3=None):
    """Encode observed windows and optionally label the following intervals.

    Cached raw slices serve both roles when endpoints match exactly. Future
    slices only enter occupancy labels, never the encoder's input or state.
    """
    raw_windows = {}

    def read(start, stop):
        if future_target_size is None:
            return stream.read_events(start, stop)
        key = (start, stop)
        if key not in raw_windows:
            raw_windows[key] = stream.read_events(start, stop)
        return raw_windows[key]

    windows, activities = [], []
    for timestamp in times:
        stop = int(timestamp)
        start = stop - window_us
        raw_events = read(start, stop)
        if f3:
            window, activity = events_to_packed(
                raw_events, start, stop, time_bin_us=f3["time_bin_us"],
                sensor_size=f3["sensor_size"], grid_size=grid_size,
                activity_threshold=activity_threshold,
            )
        else:
            window, activity = events_to_voxel(
                raw_events, start, stop, event_size, bins=bins, grid_size=grid_size,
                activity_threshold=activity_threshold,
            )
        windows.append(window)
        activities.append(activity)
    result = {"history_events": windows if f3 else torch.stack(windows),
              "event_activity": torch.stack(activities)}
    if future_target_size is not None:
        result["future_event_target"] = torch.stack([
            events_to_occupancy(read(int(time), int(time) + window_us),
                                int(time), int(time) + window_us, future_target_size, bins=bins)
            for time in times
        ])
    return result


def reverse_event_bins(voxels, bins=None):
    """Reverse within-window time for voxels or a packed batch, keeping polarity.

    Packed inputs require the configured window_us // time_bin_us as bins.
    Sparse observations need not contain the first or last temporal bin.
    """
    if isinstance(voxels, list):
        require_int(bins, "bins", 1)
        reversed_steps = []
        for step in voxels:
            events = step["events"].clone()
            events[:, 2] = bins - 1 - events[:, 2]
            reversed_steps.append({**step, "events": events})
        return reversed_steps
    if voxels.ndim < 3:
        raise ValueError("Event voxels must end in [2*bins,height,width]")
    channels, height, width = voxels.shape[-3:]
    if bins is None:
        bins = channels // 2
    require_int(bins, "bins", 1)
    if channels != 2 * bins:
        raise ValueError("Event channel count must equal 2*bins")
    return voxels.reshape(*voxels.shape[:-3], 2, bins, height, width).flip(-3).reshape_as(voxels)


class EventRGBDataset(RGBDataset):
    """Use exactly the RGB inventory, with one preceding 50 ms window per frame.

    Event coverage failures raise an error rather than change the sample set.
    All event endpoints are RGB timestamps; exposure timestamps do not shift
    the event window or the fixed 50 ms forecast grid.
    """

    def __init__(self, *args, event_bins=10, event_size=(512, 1024),
                 event_window_us=50000, event_activity_threshold=1, future_events=False,
                 event_target_size=(128, 256), f3=None, **kwargs):
        require_int(event_bins, "event_bins", 1)
        if event_bins not in (5, 10):
            raise ValueError("v3.1 supports 10 event bins or the 5-bin ablation")
        if type(event_window_us) is not int or event_window_us != 50000:
            raise ValueError("v3.1 requires event_window_us=50000")
        require_int(event_activity_threshold, "event_activity_threshold", 1)
        self.event_bins = int(event_bins)
        self.event_size = _size(event_size)
        self.event_window_us = event_window_us
        self.event_activity_threshold = int(event_activity_threshold)
        self.future_events = future_events
        self.event_target_size = _size(event_target_size)
        self.f3 = None
        if f3:
            sensor_size = _size(f3["sensor_size"])
            time_bin_us = f3["time_bin_us"]
            require_int(time_bin_us, "f3.time_bin_us", 1)
            if sensor_size != (HEIGHT, WIDTH):
                raise ValueError("F3 requires the native DSEC sensor_size=[480,640]")
            if f3["window_us"] != event_window_us or event_window_us % time_bin_us:
                raise ValueError("F3 window_us must match event_window_us and be divisible by time_bin_us")
            self.f3 = {"sensor_size": sensor_size, "time_bin_us": int(time_bin_us)}
        self._event_streams = {}
        super().__init__(*args, **kwargs)
        self._event_handles = H5HandleCache(max_open=max(1, len(self.sequences)))
        self._validate_event_coverage()

    def _stream(self, sequence):
        if sequence not in self.sequences:
            raise ValueError(f"Sequence is outside the selected inventory: {sequence}")
        if sequence not in self._event_streams:
            directory = "test" if self.split == "test" else "train"
            path = self.root / directory / sequence / "events/left/events.h5"
            if not path.is_file():
                raise MissingDataError(f"Missing DSEC events: {path}")
            self._event_streams[sequence] = EventStream(path, self._event_handles)
        return self._event_streams[sequence]

    def _validate_event_coverage(self):
        for name in self.sequences:
            ends = [end for sequence, end in self.windows if sequence == name]
            if not ends:
                continue
            stream = self._stream(name)
            available_start, available_end = stream.available_time_range
            times = self.timestamps[name]
            for end in ends:
                first = end - self.context_frames + 1
                start_us, end_us = int(times[first]) - self.event_window_us, int(times[end])
                if self.future_events:
                    end_us += self.event_window_us
                if start_us < available_start or end_us > available_end:
                    raise WindowUnavailableError(
                        f"{name}:{end}: requested event windows [{start_us}, {end_us}) "
                        f"exceed stream coverage [{available_start}, {available_end}); "
                        "RGB inventory is unchanged. Provide the complete recording."
                    )
        self._event_handles.close()

    def _image(self, reader, index):
        pixels = reader.read_image(index).image
        if pixels.shape[:2] != (HEIGHT, WIDTH):
            raise MissingDataError(
                f"{reader.name}/{index:06d}: Event-RGB requires dsec-det remapped RGB "
                f"in images/left/distorted at {HEIGHT}x{WIDTH}; got {pixels.shape[:2]}. "
                "Native camRect1 RGB must be calibrated/remapped before use."
            )
        return preprocess_rgb(pixels, self.image_size)

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        name, end = self.windows[index]
        times = self.timestamps[name][end - self.context_frames + 1:end + 1]
        sample.update(load_event_windows(
            self._stream(name), times, event_size=self.event_size, bins=self.event_bins,
            window_us=self.event_window_us, grid_size=self.grid_size,
            activity_threshold=self.event_activity_threshold,
            future_target_size=self.event_target_size if self.future_events else None,
            f3=self.f3,
        ))
        if sample["meta"]["horizontal_flipped"]:
            if self.f3:
                for window in sample["history_events"]:
                    window[:, 0] = WIDTH - 1 - window[:, 0]
            else:
                sample["history_events"] = sample["history_events"].flip(-1)
            sample["event_activity"] = sample["event_activity"].reshape(
                self.context_frames, *self.grid_size).flip(-1).flatten(1)
            if self.future_events:
                sample["future_event_target"] = sample["future_event_target"].flip(-1)
        sample["meta"].update(
            event_start_us=(times - self.event_window_us).tolist(),
            event_end_us=times.tolist(), coordinate_frame=COORDINATE_FRAME,
        )
        if self.future_events:
            sample["meta"].update(future_event_start_us=times.tolist(),
                                  future_event_end_us=(times + self.event_window_us).tolist())
        return sample

    def close(self):
        super().close()
        self._event_handles.close()
        self._event_streams.clear()

    def __getstate__(self):
        state = super().__getstate__()
        state["_event_streams"] = {}
        return state
