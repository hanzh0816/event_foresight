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
    if "stage" in config and config["stage"] not in ("predictor", "detector", "teacher"):
        raise ValueError("stage must be predictor, detector or teacher")
    if data.get("task") == "current_frame":
        if config.get("stage") not in ("teacher", "detector"):
            raise ValueError("Current-frame data is reserved for teacher and detector stages")
        if data.get("train_phases", [0]) != [0]:
            raise ValueError("The v3 experiment trains only fixed phase-0 5 Hz RGB keyframes")
        if config.get("stage") == "detector" and config["optimization"].get("accumulation_steps", 1) != 1:
            raise ValueError("Current-frame detector requires accumulation_steps=1 for box-normalized loss")
    elif config.get("stage") == "teacher":
        raise ValueError("Teacher training requires data.task: current_frame")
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
    unknown_model_keys = model.keys() - {"encoder_checkpoint", "predictor_checkpoint", "rgb_checkpoint", "detector_checkpoint", "predictor", "event", "teacher"}
    if unknown_model_keys:
        raise ValueError(f"Unsupported model configuration fields: {sorted(unknown_model_keys)}")
    teacher = model.get("teacher", {})
    if not isinstance(teacher, dict):
        raise ValueError("model.teacher must be a mapping")
    if teacher.keys() - {"type", "adapter_channels", "temporal_options"}:
        raise ValueError("model.teacher only supports type, adapter_channels and temporal_options")
    teacher_type = teacher.get("type", "rvt")
    if teacher_type not in ("rvt", "dinov2_adapter", "dinov2_temporal"):
        raise ValueError("model.teacher.type must be rvt, dinov2_adapter or dinov2_temporal")
    if teacher and config.get("stage") != "teacher":
        raise ValueError("model.teacher is reserved for teacher training")
    if "adapter_channels" in teacher:
        channels = teacher["adapter_channels"]
        if (teacher_type not in ("dinov2_adapter", "dinov2_temporal") or not isinstance(channels, (list, tuple))
                or len(channels) != 3 or any(type(value) is not int or value < 1 for value in channels)):
            raise ValueError("model.teacher.adapter_channels requires a DINOv2 teacher and three positive integers")
    if teacher_type == "dinov2_temporal":
        from .data.current_frame import validate_temporal_event_windows
        windows = validate_temporal_event_windows(data.get("temporal_event_windows"))
        if not windows or {window["name"] for window in windows} != {"local", "context"}:
            raise ValueError("Temporal teacher requires local and context temporal_event_windows")
        by_name = {window["name"]: window for window in windows}
        if by_name["context"]["window_us"] < by_name["local"]["window_us"]:
            raise ValueError("Temporal context window must cover the local window")
        data.setdefault("train_phases", [0])
        data.setdefault("val_phases", [0])
        if data["val_phases"] != [0]:
            raise ValueError("Temporal teacher validation selects checkpoints only on phase-0 5 Hz RGB")
        data["temporal_event_windows"] = list(windows)
        temporal = teacher.get("temporal_options", {})
        allowed = {"temporal_dim", "temporal_heads", "temporal_depth", "temporal_adapter_channels",
                   "deformable_heads", "deformable_points", "max_offset_patches",
                   "time_slice_chunk", "attention_site_chunk"}
        if not isinstance(temporal, dict) or temporal.keys() - allowed:
            raise ValueError("model.teacher.temporal_options has unsupported fields")
        for key in allowed - {"temporal_adapter_channels", "max_offset_patches"}:
            if key in temporal and (type(temporal[key]) is not int or temporal[key] < 1):
                raise ValueError(f"model.teacher.temporal_options.{key} must be a positive integer")
        if "temporal_adapter_channels" in temporal:
            channels = temporal["temporal_adapter_channels"]
            if (not isinstance(channels, (list, tuple)) or len(channels) != 3
                    or any(type(value) is not int or value < 1 for value in channels)):
                raise ValueError("temporal_adapter_channels must contain three positive integers")
        offset = temporal.get("max_offset_patches", 4.)
        if type(offset) not in (int, float) or not math.isfinite(offset) or offset <= 0:
            raise ValueError("max_offset_patches must be a finite positive number")
        dim = temporal.get("temporal_dim", 192)
        if any(dim % temporal.get(key, 4) for key in ("temporal_heads", "deformable_heads")):
            raise ValueError("temporal_dim must be divisible by temporal and deformable heads")
    elif "temporal_options" in teacher or data.get("temporal_event_windows") is not None:
        raise ValueError("Temporal options and windows require model.teacher.type: dinov2_temporal")
    options = config["optimization"]
    if teacher_type in ("dinov2_adapter", "dinov2_temporal"):
        if not isinstance(model.get("event", {}), dict):
            raise ValueError("model.event must be a mapping")
        if not model.get("event", {}).get("enabled", False):
            raise ValueError("DINOv2 event teacher requires model.event.enabled")
        for key in ("lr", "backbone_lr"):
            value = options.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"optimization.{key} must be a finite positive number")
        minimum = options.get("min_lr", 1e-6)
        if (type(minimum) not in (int, float) or not math.isfinite(minimum)
                or not 0 <= minimum <= min(options["lr"], options["backbone_lr"])):
            raise ValueError("optimization.min_lr must lie between zero and both teacher learning rates")
        warmup = options.get("warmup_fraction", 0.05)
        if type(warmup) not in (int, float) or not math.isfinite(warmup) or not 0 <= warmup <= 1:
            raise ValueError("optimization.warmup_fraction must be a finite number in [0,1]")
    elif "backbone_lr" in options:
        raise ValueError("optimization.backbone_lr requires model.teacher.type: dinov2_adapter or dinov2_temporal")
    if runtime["precision"] not in ("bf16-mixed", "32-true"):
        raise ValueError("precision must be bf16-mixed or 32-true")
    for container, keys in ((data, ("root",)),
                            (model, ("encoder_checkpoint", "predictor_checkpoint", "rgb_checkpoint", "detector_checkpoint")),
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
        event.setdefault("in_channels", 2 * bins)
        event.setdefault("input_size", [512, 1024])
        if event["in_channels"] != 2 * bins:
            raise ValueError("RVT input channels must equal 2 * event_bins")
        if tuple(event["input_size"]) != tuple((x // 14) * 16 for x in size):
            raise ValueError("Event input must align its stride-16 grid with the RGB patch grid")
        if model.get("rgb_checkpoint"):
            config["optimization"]["rgb_finetune"] = True
            model.setdefault("predictor", {})["gate_init"] = 0.0
    elif model.get("rgb_checkpoint"):
        raise ValueError("rgb_checkpoint initializes an Event-RGB model")
    if not model.get("encoder_checkpoint"):
        raise ValueError("model.encoder_checkpoint is required")
    return config
