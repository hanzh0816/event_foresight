"""Evaluate autoregressive or direct predictions, or the real-frame reference, on four DSEC horizons."""

import argparse
from datetime import datetime
from pathlib import Path

from .config import load_config, resolve_path
from .evaluation.rollout import evaluate_rollout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", help="Inference YAML (required for predictors)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ckpt", "--predictor-checkpoint", help="Trained predictor checkpoint")
    mode.add_argument("--upper-bound", action="store_true",
                      help="Detect real future frames with DINOv2 and the shared detector (default: evaluate_rgb.yaml)")
    parser.add_argument("--direct", action="store_true",
                        help="Query all four future times from the same observed history (default: autoregressive)")
    parser.add_argument("--split", choices=("both", "train", "val", "test"), default="both",
                        help="Default: both val and test")
    parser.add_argument("--output-dir", help="New directory for this evaluation (must not exist)")
    parser.add_argument("--detector-checkpoint", help="Override the shared detector checkpoint")
    parser.add_argument("--max-samples", type=int, help="Smoke test on the first N common cutoffs per split")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--top-fraction", type=float, default=0.2)
    args = parser.parse_args(argv)
    if args.direct and args.upper_bound:
        parser.error("--direct requires --ckpt and cannot be combined with --upper-bound")
    if not args.upper_bound and not args.config:
        parser.error("--config is required with --ckpt")
    config_path = args.config or "configs/evaluate_rgb.yaml"
    config = load_config(config_path)
    model = config["model"]
    model["predictor_checkpoint"] = None if args.upper_bound else str(resolve_path(args.ckpt))
    if args.detector_checkpoint:
        model["detector_checkpoint"] = str(resolve_path(args.detector_checkpoint))
    if args.batch_size is not None:
        config["evaluation"]["batch_size"] = args.batch_size
    if args.workers is not None:
        config["data"]["num_workers"] = args.workers

    label = "future_reference" if args.upper_bound else Path(config_path).stem
    if args.direct:
        label += "_direct"
    run = f"smoke-{args.max_samples}" if args.max_samples is not None else "full"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = resolve_path(args.output_dir or f"outputs/rollout/{label}/{args.split}/{run}-{stamp}")
    if output.exists():
        parser.error(f"Output already exists. Choose another --output-dir ({output})")
    print(f"Output: {output}", flush=True)
    splits = ("val", "test") if args.split == "both" else (args.split,)
    evaluate_rollout(config, splits, output, reference=args.upper_bound, direct=args.direct,
                     config_name=Path(config_path).name, max_samples=args.max_samples, top_fraction=args.top_fraction)
    print(f"Completed: {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
