"""Evaluate a Direct Forecasting checkpoint at +50, +100, +150 and +200 ms on DSEC."""

import argparse
from datetime import datetime
from pathlib import Path

from .config import load_config, resolve_path
from .evaluation.direct import evaluate_direct


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", required=True, help="Direct training YAML")
    parser.add_argument("--ckpt", required=True, help="Trained Direct predictor checkpoint")
    parser.add_argument("--split", choices=("both", "train", "val", "test"), default="both",
                        help="Default: both val and test")
    parser.add_argument("--output-dir", help="New directory for this evaluation (must not exist)")
    parser.add_argument("--detector-checkpoint", help="Override the shared detector checkpoint")
    parser.add_argument("--max-samples", type=int, help="Evaluate the first N common cutoffs per split")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--top-fraction", type=float, default=0.2)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    config["model"]["predictor_checkpoint"] = str(resolve_path(args.ckpt))
    if args.detector_checkpoint:
        config["model"]["detector_checkpoint"] = str(resolve_path(args.detector_checkpoint))
    if args.batch_size is not None:
        config["evaluation"]["batch_size"] = args.batch_size
    if args.workers is not None:
        config["data"]["num_workers"] = args.workers

    run = f"smoke-{args.max_samples}" if args.max_samples is not None else "full"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = resolve_path(args.output_dir or f"{config['output_dir']}/eval_direct/{args.split}/{run}-{stamp}")
    if output.exists():
        parser.error(f"Output already exists. Choose another --output-dir ({output})")
    print(f"Output: {output}", flush=True)
    splits = ("val", "test") if args.split == "both" else (args.split,)
    evaluate_direct(config, splits, output, config_name=Path(args.config).name,
                    max_samples=args.max_samples, top_fraction=args.top_fraction)
    print(f"Completed: {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
