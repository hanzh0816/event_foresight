"""Autoregressive forecasts and the real-frame DSEC reference."""

from ..inference.pipeline import load_pipeline, setup_cuda
from .horizons import evaluate_horizons, inventory, score_cached

__all__ = ["evaluate_rollout", "inventory", "score_cached"]


def evaluate_rollout(config, splits, output, *, config_name, reference=False,
                     max_samples=None, top_fraction=0.2):
    device = setup_cuda(config)
    model = load_pipeline(config, persistence=reference).to(device)
    evaluate_horizons(config, splits, output, config_name=config_name, model=model, device=device,
                      forecast=None if reference else model.rollout_features,
                      mode="future_reference" if reference else "autoregressive",
                      max_samples=max_samples, top_fraction=top_fraction)
