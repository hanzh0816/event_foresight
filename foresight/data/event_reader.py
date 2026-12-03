"""Process-local DSEC HDF5 slices in absolute microseconds."""

import os
from collections import OrderedDict
from pathlib import Path
import h5py
import hdf5plugin  # Registers DSEC compression filters.
import numpy as np
from .definitions import MissingDataError, WindowUnavailableError, require_int


class H5HandleCache:
    """Process-local files and datasets, including their decoded chunk caches.

    Dataset objects must stay alive alongside the file to reuse HDF5's raw
    chunk cache. Open handles are never pickled into a DataLoader worker.
    """

    def __init__(self, max_open=8):
        require_int(max_open, "max_open", 1)
        self.max_open = max_open
        self._pid = os.getpid()
        self._handles = OrderedDict()
        self._datasets = {}

    def get(self, path):
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        key = str(Path(path).resolve())
        handle = self._handles.pop(key, None)
        if handle is None or not handle.id.valid:
            self._datasets.pop(key, None)
            # Bound decoded data to 1 MiB per field, independent of the
            # installed HDF5 version's default. Whole streams stay on disk.
            handle = h5py.File(key, "r", rdcc_nbytes=1024 * 1024)
            self._datasets[key] = {}
        self._handles[key] = handle
        while len(self._handles) > self.max_open:
            old_key, old = self._handles.popitem(last=False)
            self._datasets.pop(old_key, None)
            old.close()
        return handle

    def get_dataset(self, path, name):
        handle = self.get(path)
        datasets = self._datasets[handle.filename]
        if name not in datasets:
            datasets[name] = handle[name]
        return datasets[name]

    def close_path(self, path):
        key = str(Path(path).resolve())
        self._datasets.pop(key, None)
        handle = self._handles.pop(key, None)
        if handle is not None:
            handle.close()

    def close(self):
        self._datasets.clear()
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __getstate__(self):
        return {
            "max_open": self.max_open,
            "_pid": os.getpid(),
            "_handles": OrderedDict(),
            "_datasets": {},
        }

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class EventStream:
    def __init__(self, filename, cache=None):
        self.event_path = Path(filename)
        self.name = self.event_path.parent.parent.parent.name
        self._handles = cache if cache is not None else H5HandleCache()
        self._event_meta = None

    def _field(self, name):
        return self._handles.get_dataset(self.event_path, f"events/{name}")

    @property
    def event_metadata(self):
        if self._event_meta is None:
            handle = self._handles.get(self.event_path)
            required = [f"events/{key}" for key in ("t", "x", "y", "p")] + ["t_offset", "ms_to_idx"]
            missing = [key for key in required if key not in handle]
            if missing:
                raise MissingDataError(f"{self.event_path}: missing HDF5 fields {missing}")
            times = self._field("t")
            count = len(times)
            if count == 0:
                raise MissingDataError(f"{self.event_path}: empty event stream has no timestamp coverage")
            if any(len(self._field(key)) != count for key in ("x", "y", "p")):
                raise MissingDataError(f"{self.event_path}: event fields have different lengths")
            if len(handle["ms_to_idx"]) == 0:
                raise MissingDataError(f"{self.event_path}: ms_to_idx must not be empty")
            self._event_meta = {
                "count": count,
                "offset_us": int(handle["t_offset"][()]),
                "first_local_us": int(times[0]),
                "last_local_us": int(times[-1]),
                "ms_to_idx": np.asarray(handle["ms_to_idx"], dtype=np.int64),
            }
        return self._event_meta

    @property
    def available_time_range(self):
        meta = self.event_metadata
        return meta["offset_us"], meta["offset_us"] + meta["last_local_us"] + 1

    def _validate_time(self, time_us):
        require_int(time_us, "event time")
        start, end = self.available_time_range
        if time_us < start or time_us > end:
            raise WindowUnavailableError(
                f"{self.name}: event time {time_us} is outside [{start}, {end}]"
            )

    def _lower_bound(self, absolute_us):
        """Exact first event >= a timestamp, using at most one millisecond bucket."""
        meta = self.event_metadata
        local = int(absolute_us) - meta["offset_us"]
        if local <= meta["first_local_us"]:
            return 0
        if local > meta["last_local_us"]:
            return meta["count"]
        bucket = local // 1000
        ms = meta["ms_to_idx"]
        if bucket >= len(ms):
            # Some valid recordings omit a trailing sentinel bucket. Use a
            # binary search over HDF5 instead of loading the complete time array.
            lo, hi = int(ms[-1]), meta["count"]
            times = self._field("t")
            while lo < hi:
                mid = (lo + hi) // 2
                if int(times[mid]) < local:
                    lo = mid + 1
                else:
                    hi = mid
            return lo
        lo = int(ms[bucket])
        hi = int(ms[bucket + 1]) if bucket + 1 < len(ms) else meta["count"]
        times = self._field("t")[lo:hi]
        return lo + int(np.searchsorted(times, local, side="left"))

    def event_indices(self, start_us, end_us):
        self._validate_time(start_us)
        self._validate_time(end_us)
        if start_us >= end_us:
            raise ValueError("Event windows require start_us < end_us")
        return self._lower_bound(start_us), self._lower_bound(end_us)

    def read_events_by_index(self, start, end):
        require_int(start, "start index", 0)
        require_int(end, "end index", 0)
        n = self.event_metadata["count"]
        if start > end or end > n:
            raise WindowUnavailableError(
                f"{self.name}: invalid event indices [{start}, {end}) for {n} events"
            )
        try:
            events = {
                key: self._field(key)[start:end] for key in ("x", "y", "p", "t")
            }
            events["t"] = (
                events["t"].astype(np.int64) + self.event_metadata["offset_us"]
            )
        except OSError as exc:
            raise OSError(
                f"Cannot decode {self.event_path}: {exc}; check hdf5plugin installation"
            ) from exc
        return events

    def read_events(self, start_us, end_us):
        return self.read_events_by_index(*self.event_indices(start_us, end_us))

    def close(self):
        self._handles.close_path(self.event_path)
