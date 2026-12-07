"""Run forecasting on historical images and matching voxel or packed events."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ..config import resolve_path
from ..data import CLASSES, HEIGHT, WIDTH, preprocess_rgb
from ..data.packed_events import collate_events, move_events
from .pipeline import load_pipeline, setup_cuda, inference_context


def read_images(paths, expected_count=4):
    if len(paths) != expected_count:
        raise ValueError(f"Exactly {expected_count} images, oldest to newest, are required")
    images = []
    for filename in paths:
        with Image.open(filename) as image:
            if image.size != (WIDTH, HEIGHT):
                raise ValueError(f"Expected native {WIDTH}x{HEIGHT} RGB: {filename}")
            images.append(np.array(image.convert("RGB"), copy=True))
    return images


def infer_images(config, image_paths, *, events_path=None, output):
    options = config.get("inference", {})
    horizon_steps = options.get("horizon_steps", 1)
    score_threshold = options.get("score_threshold", 0.0)
    if type(horizon_steps) is not int or horizon_steps not in (1, 2, 3, 4):
        raise ValueError("inference.horizon_steps must be 1, 2, 3 or 4")
    if (type(score_threshold) not in (int, float) or not math.isfinite(score_threshold)
            or not 0 <= score_threshold <= 1):
        raise ValueError("inference.score_threshold must lie in [0,1]")
    paths = [resolve_path(value) for value in image_paths]
    output = resolve_path(output)
    events_path = resolve_path(events_path) if events_path else None
    protected = paths + [Path(v).resolve() for v in config["model"].values() if isinstance(v, str)]
    if events_path is not None:
        protected.append(events_path)
    if output in protected:
        raise ValueError("Output must differ from input images and model assets")
    images = read_images(paths, config["data"]["context_frames"])
    device = setup_cuda(config)
    pipeline = load_pipeline(config).to(device)
    history = torch.stack([preprocess_rgb(image, config["data"]["image_size"]) for image in images])[None].to(device)
    events = None
    if events_path is not None:
        event_options = config["model"].get("event", {})
        if event_options.get("f3") is not None:
            clip = []
            with np.load(events_path, allow_pickle=False) as archive:
                for frame in range(len(images)):
                    raw = archive[f"window_{frame}"]
                    if raw.ndim != 2 or raw.shape[1] != 5 or not np.issubdtype(raw.dtype, np.integer):
                        raise ValueError("F3 .npz windows must be integer [N,5] x,y,time_bin,polarity,count")
                    bins = event_options["f3"]["window_us"] // event_options["f3"]["time_bin_us"]
                    if ((raw[:, :4] < 0).any() or (raw[:, 0] >= WIDTH).any()
                            or (raw[:, 1] >= HEIGHT).any() or (raw[:, 2] >= bins).any()
                            or (raw[:, 3] > 1).any() or (raw[:, 4] < 1).any()):
                        raise ValueError("F3 events must use native pixels, valid time bins/polarities and positive counts")
                    clip.append(torch.from_numpy(raw.astype(np.int64, copy=False)))
            events = move_events(collate_events([clip]), device)
        else:
            raw = np.load(events_path, allow_pickle=False)
            expected = (len(images), event_options.get("in_channels", 2 * config["data"].get("event_bins", 10)),
                        *event_options.get("input_size", (512, 1024)))
            if raw.shape != expected or not np.isfinite(raw).all() or (raw < 0).any():
                raise ValueError(f"Events must be finite, nonnegative log-count features with shape {expected}")
            events = torch.from_numpy(raw).float()[None].to(device)
    with torch.inference_mode(), inference_context(config):
        prediction = pipeline.predict(history, events, horizon_steps=horizon_steps)[0]
    detections = []
    for box, label, score in zip(prediction["boxes"].float().cpu().tolist(),
                                 prediction["labels"].cpu().tolist(),
                                 prediction["scores"].float().cpu().tolist()):
        if score >= score_threshold:
            detections.append(dict(box_xyxy=box, label=label, class_name=CLASSES[label], score=score))
    times = pipeline.timing.forecast_kwargs(horizon_steps)
    result = dict(history_images=list(map(str, paths)),
                  prediction_ms=1000 * horizon_steps * pipeline.timing.frame_interval_s,
                  context_times_s=times["context_times"].tolist(),
                  query_times_s=times["query_times"].tolist(),
                  event_times_s=times["event_times"].tolist() if events is not None else None,
                  original_image_size=[HEIGHT, WIDTH],
                  model_image_size=config["data"]["image_size"],
                  coordinate_format="xyxy in original image pixels", detections=detections)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved {len(detections)} detections to {output}")
    return result
