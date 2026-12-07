"""Batch and transform ragged event clips without padding or dropping events."""

import torch


def collate_events(clips):
    """Stack voxel clips or pack raw clips as one dictionary per time step.

    Raw samples contain T tensors [N,5] with x, y, time bin, polarity and count.
    Each packed step preserves empty samples through its explicit batch_size.
    """
    if isinstance(clips[0], torch.Tensor):
        return torch.stack(clips)
    batch_size = len(clips)
    return [
        {
            "events": torch.cat(windows, dim=0),
            "batch_indices": torch.cat([
                window.new_full((len(window),), batch_index)
                for batch_index, window in enumerate(windows)
            ]),
            "batch_size": batch_size,
        }
        for windows in zip(*clips, strict=True)
    ]


def move_events(history, device):
    """Move a voxel batch or packed clip while keeping batch_size as an int."""
    if isinstance(history, torch.Tensor):
        return history.to(device, non_blocking=True)
    return [
        {**step, "events": step["events"].to(device, non_blocking=True),
         "batch_indices": step["batch_indices"].to(device, non_blocking=True)}
        for step in history
    ]


def zero_events(history):
    """Remove event observations, retaining every sample and time step."""
    if isinstance(history, torch.Tensor):
        return torch.zeros_like(history)
    return [
        {**step, "events": step["events"][:0], "batch_indices": step["batch_indices"][:0]}
        for step in history
    ]
