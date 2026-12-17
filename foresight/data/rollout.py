"""Four DSEC horizons at one shared cutoff for Direct training and rollout evaluation."""

from dataclasses import dataclass

import torch

from .definitions import require_int
from .events import EventRGBDataset
from .factory import _dataset_options
from .rgb import RGBDataset, _target_tensors, collate_rgb


HORIZONS = (1, 2, 3, 4)


@dataclass(frozen=True)
class _HorizonView:
    """Use the common inventory with one target index in FutureDetectionEvaluator."""

    dataset: RGBDataset
    prediction_frames: int

    @property
    def prediction_ms(self):
        return self.prediction_frames * 50

    def __getattr__(self, name):
        return getattr(self.dataset, name)


class _RolloutRGB(RGBDataset):
    def _build_windows(self):
        # Count native windows before intersecting or applying a sample manifest.
        self.native_counts = dict.fromkeys(HORIZONS, 0)
        windows = []
        for window, valid in self._valid_windows(HORIZONS):
            for h in valid:
                self.native_counts[h] += 1
            if len(valid) == len(HORIZONS):
                windows.append(window)
        return windows

    def for_horizon(self, h):
        require_int(h, "horizon", 1)
        if h not in HORIZONS:
            raise ValueError("horizon must be in [1, 4]")
        return _HorizonView(self, h)

    def __getitem__(self, index):
        sample, reader, end = self._history(index)
        targets = [reader.read_target(end + h) for h in HORIZONS]
        sample["target"] = [_target_tensors(target) for target in targets]
        sample["meta"].update(target_ids=[target.target_id for target in targets],
                              target_timestamps_us=[target.timestamp_us for target in targets])
        if self.future_rgb:
            sample["future_rgb_target"] = torch.stack([self._image(reader, end + h) for h in HORIZONS])
        return self._maybe_flip(sample)


class _RolloutEvents(EventRGBDataset, _RolloutRGB):
    """EventRGBDataset adds observed events to the four-target RGB sample via super()."""


def _four_step_dataset(config, split, *, future_rgb, **overrides):
    base, kwargs = _dataset_options(config, split, future_rgb)
    cls = _RolloutEvents if base is EventRGBDataset else _RolloutRGB
    kwargs.update(prediction_frames=HORIZONS[-1], **overrides)
    return cls(**kwargs)


def direct_dataset(config, split):
    """Only the auxiliary training recipe needs next-window Event labels."""
    options = {}
    if config.get("optimization", {}).get("event_future_weight", 0) > 0:
        options["event_target_size"] = config["model"]["event_decoder"]["target_size"]
    return _four_step_dataset(config, split, future_rgb=True, **options)


def rollout_dataset(config, split, *, sample_ids=None, future_rgb=True):
    """Disable augmentation for evaluation on every split, including train."""
    return _four_step_dataset(config, split, future_rgb=future_rgb, horizontal_flip_prob=0.0,
                              sample_ids=sample_ids)


def collate_rollout(samples):
    """Keep dense tensors batch-first and group variable-size box targets by step."""
    batch = collate_rgb(samples)
    batch["targets"] = [list(step) for step in zip(*batch["targets"], strict=True)]
    return batch
