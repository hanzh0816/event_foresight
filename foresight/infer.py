"""Predict future detections from historical RGB and optional event observations."""

import argparse

from .config import load_config
from .inference.images import infer_images


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--events", help="Voxel .npy [T,2*bins,H,W], or F3 .npz with window_0...window_T-1 [N,5] arrays")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    return infer_images(config, args.images, events_path=args.events, output=args.output)


if __name__ == "__main__":
    main()
