"""Storage shared by the training processes and the local dashboard."""

import os
from pathlib import Path

from filelock import FileLock

from .config import resolve_path

PROJECT = "event-foresight"


def shared_log_dir():
    override = os.environ.get("FORESIGHT_SWANLAB_DIR")
    if override:
        return resolve_path(override)
    # Older training branches resolve relative paths under the repository.
    return resolve_path(Path(os.environ.get("Work", "")) / "outputs/swanlog")


def registry_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    return FileLock(directory / ".registry.lock")
