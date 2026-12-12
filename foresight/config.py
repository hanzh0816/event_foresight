"""Small, explicit project configuration; paths never depend on shell cwd."""

from copy import deepcopy
import os
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
_ENV_VAR = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


def work_root():
    """Read the case-sensitive runtime root without an implicit machine default."""
    value = os.environ.get("Work")
    if value is None or not value.strip():
        raise ValueError("Set Work to the absolute path of your runtime root")
    path = Path(value).expanduser()
    if not path.is_absolute() or _ENV_VAR.search(str(path)):
        raise ValueError("Work must be an absolute path with no unexpanded environment variables")
    return path.resolve()


def resolve_path(value):
    path = Path(value).expanduser()
    if path.parts and path.parts[0] in ("$Work", "${Work}"):
        return work_root().joinpath(*path.parts[1:]).resolve()
    return (path if path.is_absolute() else ROOT / path).resolve()


def load_config(filename):
    path = resolve_path(filename)
    with path.open() as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    config = deepcopy(config)
    for section in ("data", "model", "optimization", "runtime"):
        if section not in config:
            config[section] = {}
        if not isinstance(config[section], dict):
            raise ValueError(f"{section} must be a mapping")
    data, model, runtime = config["data"], config["model"], config["runtime"]
    for key, value in dict(image_size=[448, 896], sample_history_frames=40,
                           context_frames=4, tolerance_us=1000,
                           frame_interval_s=0.05, batch_size=1, num_workers=4).items():
        data.setdefault(key, value)
    for key, value in dict(seed=42, precision="bf16-mixed", encoder_chunk_size=1,
                           cpu_threads=4, log_every=10).items():
        runtime.setdefault(key, value)
    size = data["image_size"]
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(x) is not int or x < 14 or x % 14 for x in size)):
        raise ValueError("image_size must contain two positive multiples of 14")
    if data["context_frames"] != 4:
        raise ValueError("The DSEC comparison protocol uses four historical RGB frames")
    if data["frame_interval_s"] != 0.05:
        raise ValueError("The unchanged DSEC protocol requires frame_interval_s=0.05")
    if not isinstance(model.get("predictor", {}), dict):
        raise ValueError("model.predictor must be a mapping")
    unknown_model_keys = model.keys() - {"encoder_checkpoint", "predictor_checkpoint", "predictor"}
    if unknown_model_keys:
        raise ValueError(f"Unsupported model configuration fields: {sorted(unknown_model_keys)}")
    if runtime["precision"] not in ("bf16-mixed", "32-true"):
        raise ValueError("precision must be bf16-mixed or 32-true")
    for container, keys in ((data, ("root",)),
                            (model, ("encoder_checkpoint", "predictor_checkpoint"))):
        for key in keys:
            if container.get(key):
                container[key] = str(resolve_path(container[key]))
    if not model.get("encoder_checkpoint"):
        raise ValueError("model.encoder_checkpoint is required")
    return config
