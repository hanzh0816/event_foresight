"""Evaluate one checkpoint and export a complete Rollout dashboard report."""

import argparse
import json
from pathlib import Path

import yaml

from .config import load_config, resolve_config_path, resolve_path
from .evaluation.rollout import evaluate_rollout


def model_config(name, registry, *, predictor_checkpoint=None, detector_checkpoint=None, config_path=None):
    entries = yaml.safe_load(resolve_config_path(registry).read_text())
    if name not in entries:
        raise ValueError(f"Unknown rollout model {name!r}. Choose from {', '.join(entries)}")
    entry = entries[name]
    reference = name == "future_reference"
    if reference and predictor_checkpoint:
        raise ValueError("future_reference uses real target frames; omit --ckpt")
    if not reference and not predictor_checkpoint:
        raise ValueError(f"Specify the trained predictor for {name} with --ckpt")
    path = config_path or entry["config"]
    config = load_config(path)
    model = config["model"]
    model["predictor_checkpoint"] = None if reference else str(resolve_path(predictor_checkpoint))
    if detector_checkpoint:
        model["detector_checkpoint"] = str(resolve_path(detector_checkpoint))
    return config, entry["experiment_name"], Path(path).name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True, help="One method key from the rollout registry")
    parser.add_argument("--registry", default="configs/rollout_models.yaml")
    parser.add_argument("--config", help="Override the method's inference YAML")
    parser.add_argument("--experiment-name", help="Override the dashboard experiment name")
    parser.add_argument("--split", choices=("both", "train", "val", "test"), default="both",
                        help="Default: both val and test")
    parser.add_argument("--output-dir", help="New directory for this evaluation (must not exist)")
    parser.add_argument("--ckpt", "--predictor-checkpoint", dest="predictor_checkpoint",
                        help="Trained joint checkpoint, required except for future_reference")
    parser.add_argument("--detector-checkpoint", help="Override the shared detector checkpoint")
    parser.add_argument("--max-samples", type=int, help="Smoke test on the first N common cutoffs per split")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--top-fraction", type=float, default=0.2)
    args = parser.parse_args(argv)
    try:
        config, name, config_name = model_config(
            args.model, args.registry, predictor_checkpoint=args.predictor_checkpoint,
            detector_checkpoint=args.detector_checkpoint, config_path=args.config)
    except ValueError as error:
        parser.error(str(error))
    if args.batch_size is not None:
        config["evaluation"]["batch_size"] = args.batch_size
    if args.workers is not None:
        config["data"]["num_workers"] = args.workers
    experiment = (args.experiment_name or name).strip()
    if not experiment:
        parser.error("Experiment name must not be blank")
    run = f"smoke-{args.max_samples}" if args.max_samples is not None else "full"
    output = resolve_path(args.output_dir or f"outputs/rollout/{args.model}/{args.split}/{run}")
    if output.exists():
        parser.error(f"Output already exists. Choose another --output-dir ({output})")
    print(f"Output: {output}", flush=True)
    splits = ("val", "test") if args.split == "both" else (args.split,)
    results = evaluate_rollout(config, args.model, splits, output, experiment_name=experiment,
                               config_name=config_name, max_samples=args.max_samples,
                               top_fraction=args.top_fraction)
    report = {"experiment_name": experiment, "results": results}
    # Only publish the transfer file once every requested split has succeeded.
    destination = output / "dashboard-import.json"
    temporary = output / "dashboard-import.json.tmp"
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(f"Dashboard: {destination} ({len(results)} results)", flush=True)
    return report


if __name__ == "__main__":
    main()
