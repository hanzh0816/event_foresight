"""Read complete DINO World checkpoints and verify their feature protocol."""

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

import torch

TRAINING_FORMAT = "event-foresight-v31-training-v2"


def read_checkpoint(filename):
    path = Path(filename).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(saved, Mapping) or not isinstance(saved.get("state_dict"), Mapping):
        raise ValueError("Checkpoint must contain a state_dict mapping")
    return saved


def input_spec(config, model):
    """Keep the DSEC inventory protocol separate from model architecture."""
    data = config["data"]
    if tuple(data["image_size"]) != tuple(model.image_size):
        raise ValueError("Dataset image_size differs from the loaded DINO World model")
    if data.get("task") == "current_frame":
        spec = {
            "task": "current_frame", "image_size": list(data["image_size"]),
            "feature_space": model.feature_space,
            "preprocessing": "pil-bilinear-imagenet-mean-std",
            "prediction_ms": 0, "context_frames": 1, "sample_history_frames": 1,
            "frame_interval_s": 0.05, "keyframe_stride": 4, "keyframe_phase": 0,
            "tolerance_us": data.get("tolerance_us", 1000),
            "events": {"window_us": 50000, "alignment": "centered-half-open",
                       "bins": data.get("event_bins", 10),
                       "input_size": list(config["model"].get("event", {}).get("input_size", [512, 1024])),
                       "representation": "polarity-major-count-log1p",
                       "coordinates": "left_distorted_event",
                       "activity_threshold": data.get("event_activity_threshold", 1)},
        }
        if data.get("temporal_event_windows"):
            spec["events"]["temporal"] = {
                "windows": deepcopy(data["temporal_event_windows"]),
                "layout": "time-polarity-height-width", "time_order": "oldest-to-newest",
                "polarity_order": ["negative", "positive"],
                "representation": "count-log1p", "alignment": "centered-half-open",
                "coordinates": "left_distorted_event",
                "input_size": list(spec["events"]["input_size"]),
                "resize": "bilinear-align-corners-false",
            }
        return spec
    if hasattr(model, "history_length") and data.get("context_frames", 4) != model.history_length:
        raise ValueError("Dataset context_frames differs from the DINO World model")
    spec = {
        "image_size": list(data["image_size"]),
        "context_frames": data.get("context_frames", 4),
        "sample_history_frames": data.get("sample_history_frames", 40),
        "tolerance_us": data.get("tolerance_us", 1000),
        "prediction_ms": 50,
        "frame_interval_s": data.get("frame_interval_s", 0.05),
        "timing": deepcopy(config.get("timing", {})),
        "preprocessing": "pil-bilinear-imagenet-mean-std",
        "feature_space": model.feature_space,
    }

    if config["model"].get("event", {}).get("enabled", False):
        spec["events"] = dict(bins=data.get("event_bins", 10), window_us=50000,
                              input_size=list(config["model"]["event"].get("input_size", [512, 1024])),
                              representation="polarity-major-count-log1p",
                              coordinates="left_distorted_event",
                              activity_threshold=data.get("event_activity_threshold", 1))
    return spec


def validate_forecaster(saved, forecaster):
    if saved.get("forecaster_architecture") != forecaster.architecture:
        raise ValueError("Checkpoint DINO World architecture differs")


def component_state(saved, prefix):
    state = {name.removeprefix(prefix): value for name, value in saved["state_dict"].items()
             if name.startswith(prefix)}
    if not state:
        raise ValueError(f"Checkpoint has no component {prefix}")
    return state


def load_predictor(predictor, filename, *, forecaster=None):
    saved = read_checkpoint(filename)
    if saved.get("foresight_format") != TRAINING_FORMAT or saved.get("stage") != "predictor":
        raise ValueError("Predictor override must be a DINO World checkpoint trained by this project")
    if forecaster is not None:
        validate_forecaster(saved, forecaster)
        validate_encoder(saved, forecaster)
    predictor.load_state_dict(component_state(saved, "forecaster.predictor."), strict=True)
    if forecaster is not None and getattr(forecaster, "event_encoder", None) is not None:
        forecaster.event_encoder.load_state_dict(component_state(saved, "forecaster.event_encoder."), strict=True)
    return saved


def validate_encoder(saved, forecaster):
    expected = forecaster.encoder.state_dict()
    # Both training stages save the same encoder component under their owner.
    prefix = "encoder." if saved["stage"] in ("detector", "teacher") else "forecaster.encoder."
    actual = component_state(saved, prefix)
    if expected.keys() != actual.keys() or any(
            not isinstance(actual[key], torch.Tensor) or expected[key].dtype != actual[key].dtype
            or not torch.equal(expected[key].detach().cpu(), actual[key]) for key in expected):
        raise ValueError("Checkpoint uses a different frozen encoder")


def load_rgb_initializer(forecaster, filename):
    """Load all shared RGB weights, leaving only the new event modules random."""
    saved = read_checkpoint(filename)
    if saved.get("foresight_format") != TRAINING_FORMAT or saved.get("stage") != "predictor":
        raise ValueError("rgb_checkpoint must be a v3.1 RGB predictor checkpoint")
    validate_encoder(saved, forecaster)
    if any(key.startswith("forecaster.event_encoder.") for key in saved["state_dict"]):
        raise ValueError("rgb_checkpoint must contain a pure RGB baseline")
    expected_arch = dict(forecaster.predictor.architecture)
    actual_arch = dict(saved["forecaster_architecture"]["predictor"])
    for arch in (expected_arch, actual_arch):
        for key in ("event_enabled", "event_layers", "gate_init"):
            arch.pop(key, None)
    if actual_arch != expected_arch:
        raise ValueError("RGB initializer and Event-RGB predictor architectures differ")
    rgb = component_state(saved, "forecaster.predictor.")
    current = forecaster.predictor.state_dict()
    unexpected = set(rgb) - set(current)
    missing = set(current) - set(rgb)
    # Only explicitly named event parameters may be absent from the RGB checkpoint.
    if unexpected or any("event_" not in key and "gamma" not in key for key in missing):
        raise ValueError("RGB initializer is missing shared predictor weights")
    forecaster.predictor.load_state_dict({**current, **rgb}, strict=True)
    with torch.no_grad():
        for name, parameter in forecaster.predictor.named_parameters():
            if "gamma" in name:
                parameter.zero_()
    return saved


def load_shared_detector(filename, forecaster):
    from .detection import FutureDetector
    saved = read_checkpoint(filename)
    if saved.get("foresight_format") != TRAINING_FORMAT or saved.get("stage") != "detector":
        raise ValueError("detector_checkpoint must be a v3.1 shared detection head")
    validate_encoder(saved, forecaster)
    spec = saved.get("input_spec", {})
    if (spec.get("feature_space") != forecaster.feature_space
            or tuple(spec.get("image_size", ())) != tuple(forecaster.image_size)
            or spec.get("preprocessing") != "pil-bilinear-imagenet-mean-std"):
        raise ValueError("Shared detector feature or preprocessing protocol differs")
    architecture = saved.get("detector_architecture", {})
    if (architecture.get("feature_dim") != forecaster.feature_dim
            or tuple(architecture.get("grid_size", ())) != tuple(forecaster.grid_size)
            or architecture.get("num_classes") != 8):
        raise ValueError("Shared detector feature space or grid differs")
    detector = FutureDetector(**architecture)
    detector.load_state_dict(component_state(saved, "detector."), strict=True)
    return detector.eval().requires_grad_(False)
