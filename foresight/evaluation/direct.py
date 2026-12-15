"""Evaluate independent future queries from the same observed history."""

from ..inference.pipeline import load_pipeline, setup_cuda
from .horizons import evaluate_horizons


def evaluate_direct(config, splits, output, *, config_name, max_samples=None, top_fraction=0.2):
    device = setup_cuda(config)
    model = load_pipeline(config).to(device)
    evaluate_horizons(config, splits, output, config_name=config_name, model=model, device=device,
                      forecast=model.direct_features, mode="direct",
                      max_samples=max_samples, top_fraction=top_fraction)
