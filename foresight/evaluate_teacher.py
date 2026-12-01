"""Score independent centered-event features with a frozen current-frame head."""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from .config import load_config, resolve_path
from .data.current_frame import current_frame_dataset_from_config, collate_current_frame
from .evaluation import FutureDetectionEvaluator
from .models.checkpoints import (TRAINING_FORMAT, read_checkpoint, component_state,
                                 input_spec, load_shared_detector, validate_encoder)
from .models.encoder import DINOFeatureEncoder
from .models.teacher import EventDINOTeacher
from .models.detection.detector import postprocess


def load_models(config, teacher_checkpoint, detector_checkpoint, device):
    saved = read_checkpoint(teacher_checkpoint)
    if saved.get("foresight_format") != TRAINING_FORMAT or saved.get("stage") != "teacher":
        raise ValueError("Expected a full teacher training checkpoint")
    encoder = DINOFeatureEncoder(config["model"]["encoder_checkpoint"],
                                 image_size=config["data"]["image_size"],
                                 chunk_size=config["runtime"].get("encoder_chunk_size", 1))
    owner = SimpleNamespace(encoder=encoder, feature_space=encoder.feature_space,
                            image_size=encoder.image_size, feature_dim=encoder.feature_dim,
                            grid_size=encoder.grid_size)
    validate_encoder(saved, owner)
    teacher = EventDINOTeacher.from_architecture(saved["teacher_architecture"])
    teacher.load_state_dict(component_state(saved, "teacher."), strict=True)
    if teacher.image_size != encoder.image_size:
        raise ValueError("Teacher and frozen DINO image grids differ")
    spec = saved.get("input_spec", {})
    if spec.get("task") != "current_frame" or spec.get("events", {}).get("alignment") != "centered-half-open":
        raise ValueError("Teacher checkpoint does not use the centered-window protocol")
    if spec.get("keyframe_stride") != 4 or spec.get("keyframe_phase") != 0:
        raise ValueError("Teacher checkpoint does not use the fixed phase-zero 5 Hz protocol")
    event_spec = spec["events"]
    if (event_spec.get("coordinates") != "left_distorted_event"
            or event_spec.get("representation") != "polarity-major-count-log1p"
            or tuple(event_spec.get("input_size", ())) != teacher.event_encoder.input_size
            or teacher.event_encoder.in_channels != 2 * event_spec.get("bins", 0)):
        raise ValueError("Teacher checkpoint event geometry or representation differs")
    for key, actual in (("bins", config["data"].get("event_bins", 10)),
                        ("window_us", config["data"].get("event_window_us", 50000)),
                        ("activity_threshold", config["data"].get("event_activity_threshold", 1))):
        if spec["events"].get(key) != actual:
            raise ValueError(f"Teacher evaluation event {key} differs from training")
    temporal = event_spec.get("temporal")
    expected_temporal = input_spec(config, owner)["events"].get("temporal")
    if temporal != expected_temporal:
        raise ValueError("Teacher evaluation temporal event protocol differs from training")
    is_temporal = teacher.architecture["model"] == "temporal-dinov2-event-teacher-v3"
    if is_temporal != (temporal is not None):
        raise ValueError("Teacher temporal architecture and input protocol differ")
    if is_temporal:
        configured = config["model"].get("teacher", {})
        if configured.get("type") != "dinov2_temporal":
            raise ValueError("Temporal evaluation requires model.teacher.type: dinov2_temporal")
        if configured != saved.get("config", {}).get("model", {}).get("teacher"):
            raise ValueError("Teacher evaluation temporal model configuration differs from training")
        if saved.get("training_spec", {}).get("train_phases") != [0]:
            raise ValueError("Temporal teacher checkpoint must use phase-zero 5 Hz training")
        options = dict(configured.get("temporal_options", {}))
        for window in temporal["windows"]:
            options[f"{window['name']}_window_us"] = window["window_us"]
            options[f"{window['name']}_bins"] = window["bins"]
        actual = teacher.architecture["temporal_options"]
        if any(actual.get(key) != value for key, value in options.items()):
            raise ValueError("Teacher evaluation temporal model options differ from checkpoint")
    detector_saved = read_checkpoint(detector_checkpoint)
    detector_spec = detector_saved.get("input_spec", {})
    if (detector_spec.get("task") != "current_frame" or detector_spec.get("prediction_ms") != 0
            or detector_spec.get("keyframe_stride") != 4 or detector_spec.get("keyframe_phase") != 0
            or detector_saved.get("training_spec", {}).get("train_phases") != [0]):
        raise ValueError("Detector checkpoint must come from current-frame phase-zero 5 Hz training")
    detector = load_shared_detector(detector_checkpoint, owner)
    models = [model.to(device).eval().requires_grad_(False) for model in (encoder, teacher, detector)]
    return (*models, saved)


def prediction_records(outputs, metadata):
    return [{"sample_id": meta["sample_id"], "target_id": meta["target_id"],
             "boxes": prediction["boxes"].cpu().tolist(),
             "class_ids": prediction["labels"].cpu().tolist(),
             "scores": prediction["scores"].cpu().tolist()}
            for prediction, meta in zip(postprocess(outputs), metadata)]


def score_records(dataset, records, sample_ids):
    evaluator = FutureDetectionEvaluator(dataset, sample_ids=sample_ids)
    selected = set(sample_ids)
    evaluator.update([record for record in records if record["sample_id"] in selected])
    return evaluator.compute().to_dict()


@torch.inference_mode()
def evaluate(config, teacher_checkpoint, detector_checkpoint, *, split="val", output,
             batch_size=2, num_workers=4, max_samples=None, device="cuda"):
    """Paired raw-teacher, RGB oracle, persistence and static-anchor diagnostics.

    This is current-frame reconstruction with centered events, not forecasting.
    The hybrid alone uses an observed phase-zero RGB anchor. Raw teacher never
    consumes either the anchor or the target RGB features.
    """
    if split not in ("val", "test"):
        raise ValueError("Independent teacher evaluation requires val or test")
    if batch_size < 1 or num_workers < 0 or (max_samples is not None and max_samples < 1):
        raise ValueError("Invalid evaluation batch, workers or sample limit")
    torch.set_num_threads(config["runtime"].get("cpu_threads", 4))
    torch.set_float32_matmul_precision("high")
    encoder, teacher, detector, saved = load_models(config, teacher_checkpoint, detector_checkpoint, device)
    with current_frame_dataset_from_config(config, split, include_events=True, require_labels=True,
                                           phases=[0, 1, 2, 3], include_anchor=True) as dataset:
        selected_indices = list(range(len(dataset)))
        if max_samples is not None:
            selected_indices = selected_indices[:max_samples]
        if not selected_indices:
            raise ValueError("No current-frame detection targets available")
        samples = torch.utils.data.Subset(dataset, selected_indices)
        loader = DataLoader(samples, batch_size=batch_size, num_workers=num_workers,
                            collate_fn=collate_current_frame, pin_memory=str(device).startswith("cuda"),
                            **({"multiprocessing_context": "spawn", "prefetch_factor": 1} if num_workers else {}))
        records = {key: [] for key in ("dino_current", "teacher_raw", "anchor_persistence", "teacher_active_anchor")}
        phases = {phase: [] for phase in range(4)}
        feature_sums = torch.zeros(3, device=device, dtype=torch.float64)
        amp = str(device).startswith("cuda") and config["runtime"].get("precision") == "bf16-mixed"
        for batch_index, batch in enumerate(loader):
            for key in ("current_rgb", "anchor_rgb", "centered_events", "event_activity"):
                batch[key] = batch[key].to(device, non_blocking=True)
            temporal_events = batch.get("temporal_events")
            if temporal_events is not None:
                temporal_events = {key: value.to(device, non_blocking=True)
                                   for key, value in temporal_events.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext():
                target = encoder(batch["current_rgb"])
                anchor = encoder(batch["anchor_rgb"])
                predicted = (teacher(batch["centered_events"], temporal_events)
                             if temporal_events is not None else teacher(batch["centered_events"]))
                mask = batch["event_activity"].unsqueeze(-1)
                features = {"dino_current": target, "teacher_raw": predicted,
                            "anchor_persistence": anchor,
                            "teacher_active_anchor": torch.where(mask, predicted, anchor)}
                for name, feature in features.items():
                    records[name].extend(prediction_records(detector(feature), batch["meta"]))
            error = (predicted.float() - target.float()).abs().mean(-1)
            activity = batch["event_activity"].to(error.dtype)
            feature_sums[0].add_(error.mean(-1).sum().double())
            feature_sums[1].add_(((error * activity).sum(-1) / activity.sum(-1).clamp_min(1)).sum().double())
            feature_sums[2].add_(len(batch["meta"]))
            for meta in batch["meta"]:
                phases[meta["phase"]].append(meta["sample_id"])
            if batch_index % 50 == 0:
                print(f"teacher evaluation batches={batch_index + 1}/{len(loader)}", flush=True)
        ids = [dataset.sample_ids[index] for index in selected_indices]
        report = {"metadata": {**dataset.metadata, "num_samples": len(ids),
                               "task": "centered_event_current_frame_reconstruction",
                               "teacher_checkpoint": str(teacher_checkpoint),
                               "detector_checkpoint": str(detector_checkpoint),
                               "teacher_epoch": saved.get("epoch"),
                               "teacher_global_step": saved.get("global_step"),
                               "sample_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                               "limited": max_samples is not None}, "variants": {}}
        for name, predictions in records.items():
            report["variants"][name] = {
                "overall": score_records(dataset, predictions, ids),
                "phases": {str(phase * 50): score_records(dataset, predictions, phase_ids)
                           for phase, phase_ids in phases.items() if phase_ids},
            }
        totals = feature_sums.cpu().tolist()
        report["feature_metrics"] = {"all_l1": totals[0] / totals[2], "active_l1": totals[1] / totals[2]}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output)
    print(json.dumps({name: value["overall"]["metrics"] for name, value in report["variants"].items()}, indent=2), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default="configs/teacher.yaml")
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--detector-checkpoint", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args(argv)
    return evaluate(load_config(args.config), str(resolve_path(args.teacher_checkpoint)),
                    str(resolve_path(args.detector_checkpoint)), split=args.split,
                    output=resolve_path(args.output), batch_size=args.batch_size,
                    num_workers=args.num_workers, max_samples=args.max_samples)


if __name__ == "__main__":
    main()
