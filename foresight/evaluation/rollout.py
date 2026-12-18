"""Autoregressive forecasts and the real-frame DSEC reference."""

from functools import partial

from ..inference.pipeline import load_pipeline, setup_cuda
from .horizons import evaluate_horizons, inventory, score_cached

__all__ = ["evaluate_rollout", "inventory", "score_cached"]


def _load_rollout(config, rank, *, reference):
    device = setup_cuda(config, rank)
    model = load_pipeline(config, persistence=reference).to(device)
    return model, device, None if reference else model.rollout_features


def evaluate_rollout(config, splits, output, *, config_name, reference=False,
                     max_samples=None, top_fraction=0.2):
    evaluate_horizons(config, splits, output, config_name=config_name,
                      load=partial(_load_rollout, reference=reference),
                      mode="future_reference" if reference else "autoregressive",
                      max_samples=max_samples, top_fraction=top_fraction)
