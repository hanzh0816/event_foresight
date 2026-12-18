"""Evaluate independent future queries from the same observed history."""

from ..inference.pipeline import load_pipeline, setup_cuda
from .horizons import evaluate_horizons


def _load_direct(config, rank):
    device = setup_cuda(config, rank)
    model = load_pipeline(config).to(device)
    return model, device, model.direct_features


def evaluate_direct(config, splits, output, *, config_name, max_samples=None, top_fraction=0.2):
    evaluate_horizons(config, splits, output, config_name=config_name, load=_load_direct, mode="direct",
                      max_samples=max_samples, top_fraction=top_fraction)
