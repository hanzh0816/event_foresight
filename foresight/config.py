"""YAML configuration; source paths use the repository, runtime paths use $Work."""

from copy import deepcopy
import math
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
        raise ValueError("Set Work to an absolute runtime root, for example: export Work=/data3/hzh")
    path = Path(value).expanduser()
    if not path.is_absolute() or _ENV_VAR.search(str(path)):
        raise ValueError("Work must be an absolute path with no unexpanded environment variables")
    return path.resolve()


def _expand_path(value):
    def replace(match):
        name = match.group(1) or match.group(2)
        if name == "Work":
            return str(work_root())
        replacement = os.environ.get(name)
        if replacement is None or not replacement.strip():
            raise ValueError(f"Path environment variable {name!r} is unset or empty")
        return replacement

    expanded = _ENV_VAR.sub(replace, os.fspath(value))
    if _ENV_VAR.search(expanded):
        raise ValueError(f"Path contains unexpanded environment variables: {value}")
    return Path(expanded).expanduser()


def resolve_path(value):
    """Expand an asset/input/output path, resolving relative paths under $Work."""
    path = _expand_path(value)
    return (path if path.is_absolute() else work_root() / path).resolve()


def resolve_config_path(value):
    """Locate a source configuration independently of the runtime/data root."""
    path = _expand_path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def load_config(filename, _seen=None):
    path = resolve_config_path(filename)
    with path.open() as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    seen = set() if _seen is None else set(_seen)
    if path in seen:
        raise ValueError("Configuration inheritance cycle")
    seen.add(path)
    parent = config.pop("extends", None)
    if parent:
        base = load_config(path.parent / _expand_path(parent), seen)
        def merge(left, right):
            result = deepcopy(left)
            for key, value in right.items():
                result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
            return result
        config = merge(base, config)
    config = deepcopy(config)
    for section in ("data", "timing", "model", "optimization", "runtime", "evaluation", "inference", "resume_overrides"):
        if section not in config:
            config[section] = {}
        if not isinstance(config[section], dict):
            raise ValueError(f"{section} must be a mapping")
    data, model, runtime = config["data"], config["model"], config["runtime"]
    for key, value in dict(image_size=[448, 896], sample_history_frames=40,
                           context_frames=4, tolerance_us=1000,
                           frame_interval_s=0.05, batch_size=1, num_workers=4).items():
        data.setdefault(key, value)
    timing = config["timing"]
    if timing.keys() - {"context_times_s", "event_times_s", "forecast_interval_s"}:
        raise ValueError("timing only supports context_times_s, event_times_s and forecast_interval_s")
    for key in ("context_times_s", "event_times_s", "forecast_interval_s"):
        timing.setdefault(key, None)
    for key in ("context_times_s", "event_times_s"):
        if timing[key] is not None and not isinstance(timing[key], (list, tuple)):
            raise ValueError(f"timing.{key} must be a list or null")
    if timing["forecast_interval_s"] is not None and type(timing["forecast_interval_s"]) not in (int, float):
        raise ValueError("timing.forecast_interval_s must be a number or null")
    for key, value in dict(seed=42, precision="bf16-mixed", encoder_chunk_size=1,
                           cpu_threads=4, log_every=10,
                           limit_train_batches=1.0, limit_val_batches=1.0).items():
        runtime.setdefault(key, value)
    if "stage" in config and config["stage"] not in ("predictor", "detector", "event_ssl"):
        raise ValueError("stage must be predictor, detector or event_ssl")
    for key, minimum in (("batch_size", 1), ("num_workers", 0)):
        if type(data[key]) is not int or data[key] < minimum:
            raise ValueError(f"data.{key} must be an integer >= {minimum}")
    for key in ("limit_train_batches", "limit_val_batches"):
        value = runtime[key]
        if not ((type(value) is int and value >= 0)
                or (type(value) is float and 0 <= value <= 1)):
            raise ValueError(f"runtime.{key} must be a nonnegative batch count or a float in [0,1]")
    overrides = config["resume_overrides"]
    if overrides.keys() - {"epochs", "max_steps"}:
        raise ValueError("resume_overrides only supports epochs and max_steps")
    for section in (config["optimization"], overrides):
        for key in ("epochs", "max_steps", "accumulation_steps"):
            if key not in section:
                continue
            value = section[key]
            if type(value) is not int or not (value > 0 or (key in ("epochs", "max_steps") and value == -1)):
                raise ValueError(f"{key} must be positive" + (" or -1" if key in ("epochs", "max_steps") else ""))
    size = data["image_size"]
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(x) is not int or x < 14 or x % 14 for x in size)):
        raise ValueError("image_size must contain two positive multiples of 14")
    if type(data["context_frames"]) is not int or not 1 <= data["context_frames"] <= data["sample_history_frames"]:
        raise ValueError("context_frames must be within the inventory history")
    if data["frame_interval_s"] != 0.05:
        raise ValueError("The unchanged DSEC protocol requires frame_interval_s=0.05")
    if not isinstance(model.get("predictor", {}), dict):
        raise ValueError("model.predictor must be a mapping")
    unknown_model_keys = model.keys() - {"encoder_checkpoint", "predictor_checkpoint", "rgb_checkpoint", "detector_checkpoint", "event_checkpoint", "predictor", "event", "event_decoder"}
    if unknown_model_keys:
        raise ValueError(f"Unsupported model configuration fields: {sorted(unknown_model_keys)}")
    if runtime["precision"] not in ("bf16-mixed", "32-true"):
        raise ValueError("precision must be bf16-mixed or 32-true")
    for container, keys in ((data, ("root",)),
                            (model, ("encoder_checkpoint", "predictor_checkpoint", "rgb_checkpoint", "detector_checkpoint", "event_checkpoint")),
                            (config, ("output_dir",)),
                            (config["evaluation"], ("manifest", "output"))):
        for key in keys:
            if container.get(key):
                container[key] = str(resolve_path(container[key]))
    if model.get("predictor_checkpoint") and model.get("rgb_checkpoint"):
        raise ValueError("Choose predictor_checkpoint or rgb_checkpoint, not both")
    event = model.get("event", {})
    if not isinstance(event, dict):
        raise ValueError("model.event must be a mapping")
    if event.get("enabled", False):
        bins = data.setdefault("event_bins", 10)
        if type(bins) is not int or bins < 1:
            raise ValueError("event_bins must be a positive integer")
        f3 = event.get("f3")
        if f3 is not None:
            if not isinstance(f3, dict):
                raise ValueError("model.event.f3 must be a mapping")
            f3.setdefault("sensor_size", [480, 640])
            f3.setdefault("window_us", 50000)
            f3.setdefault("time_bin_us", 1000)
            f3.setdefault("output_channels", 32)
            if tuple(f3["sensor_size"]) != (480, 640):
                raise ValueError("DSEC F3 uses the native 480x640 Event plane")
            if f3["window_us"] != 50000 or data.get("event_window_us", 50000) != 50000:
                raise ValueError("DSEC F3 uses the same 50 ms windows as M1")
            resolution = f3["time_bin_us"]
            if type(resolution) is not int or resolution < 1 or 50000 % resolution:
                raise ValueError("f3.time_bin_us must be a positive integer divisor of 50000")
            input_channels = f3["output_channels"]
        else:
            input_channels = 2 * bins
        event.setdefault("in_channels", input_channels)
        event.setdefault("input_size", [512, 1024])
        if event["in_channels"] != input_channels:
            raise ValueError("RVT input channels must match F3 output_channels or 2 * event_bins")
        if tuple(event["input_size"]) != tuple((x // 14) * 16 for x in size):
            raise ValueError("Event input must align its stride-16 grid with the RGB patch grid")
        if model.get("rgb_checkpoint"):
            config["optimization"]["rgb_finetune"] = True
            model.setdefault("predictor", {})["gate_init"] = 0.0
    elif model.get("rgb_checkpoint"):
        raise ValueError("rgb_checkpoint initializes an Event-RGB model")
    ssl_stage = config.get("stage") == "event_ssl"
    if event.get("f3") is not None and (ssl_stage or model.get("event_checkpoint")):
        raise ValueError("F3 uses direct predictor training, without an Event SSL initializer")
    options = config["optimization"]
    event_weight = options.get("event_future_weight", 0.0)
    focal_gamma = options.get("event_focal_gamma", 2.0)
    for name, value in (("event_future_weight", event_weight), ("event_focal_gamma", focal_gamma)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"optimization.{name} must be finite and nonnegative")
    if (ssl_stage or event_weight > 0 or model.get("event_checkpoint")) and not event.get("enabled", False):
        raise ValueError("Event SSL and Event initialization require model.event.enabled=true")
    if model.get("event_checkpoint") and model.get("predictor_checkpoint"):
        raise ValueError("Choose a full predictor initializer or an Event SSL initializer")
    if model.get("event_checkpoint") and config.get("stage") != "predictor":
        raise ValueError("event_checkpoint initializes predictor training; use --resume for Event SSL")
    if ssl_stage:
        if any(model.get(key) for key in ("encoder_checkpoint", "predictor_checkpoint", "rgb_checkpoint", "detector_checkpoint")):
            raise ValueError("Event SSL uses no RGB encoder, predictor or detector checkpoint")
    if ssl_stage or event_weight > 0:
        decoder = model.setdefault("event_decoder", {})
        if not isinstance(decoder, dict) or decoder.keys() - {"hidden_dim", "target_size"}:
            raise ValueError("model.event_decoder supports hidden_dim and target_size")
        decoder.setdefault("hidden_dim", 128)
        decoder.setdefault("target_size", [128, 256])
        if type(decoder["hidden_dim"]) is not int or decoder["hidden_dim"] < 4:
            raise ValueError("event_decoder.hidden_dim must be an integer >= 4")
        if (not isinstance(decoder["target_size"], (list, tuple)) or len(decoder["target_size"]) != 2
                or any(type(x) is not int or x < 2 for x in decoder["target_size"])):
            raise ValueError("event_decoder.target_size must contain two integers >= 2")
        if data.get("event_window_us", 50000) != 50000:
            raise ValueError("Future Event supervision uses 50 ms windows")
    if not ssl_stage and not model.get("encoder_checkpoint"):
        raise ValueError("model.encoder_checkpoint is required")
    return config
