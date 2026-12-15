"""One pass over common DSEC cutoffs, followed by per-horizon COCO scoring."""

from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..data.rollout import HORIZONS, collate_rollout, rollout_dataset
from ..inference.pipeline import inference_context, load_pipeline, setup_cuda
from ..models.detection import postprocess
from .detection import FutureDetectionEvaluator
from .diagnostics import motion_scores, rank_motion
from .latent import latent_region_totals


def inventory(dataset, max_samples=None, top_fraction=0.2):
    """Select once from valid cutoffs, before reading any model outputs."""
    if not 0 < top_fraction <= 1 or (max_samples is not None and max_samples < 1):
        raise ValueError("Require 0 < top_fraction <= 1 and positive max_samples")
    scores = motion_scores(dataset, max_samples)
    if not scores:
        raise ValueError("No common DSEC cutoffs for all four horizons")
    groups = {"all": list(scores)}
    for kind in ("high_motion", "nonuniform"):
        groups[kind] = rank_motion(scores, kind, top_fraction)
    return dict(
        split=dataset.split, native_counts=dataset.native_counts, common_count=dataset.full_inventory_size,
        top_fraction=top_fraction, groups=groups, motion_scores_px_s=scores,
        no_common_track=sum(row["tracks"] == 0 for row in scores.values()),
        overlap=len(set(groups["high_motion"]) & set(groups["nonuniform"])),
        sequence_counts={key: dict(Counter(s.rsplit(":", 1)[0] for s in ids)) for key, ids in groups.items()},
    )


def _region_rows(predicted, truth, targets, grid):
    # Store sums and patch counts per image, not averages of per-frame averages.
    return torch.stack([
        torch.stack(list(latent_region_totals(p[None], t[None], [boxes], grid).values()))
        for p, t, boxes in zip(predicted, truth, targets, strict=True)
    ]).cpu().tolist()


@torch.inference_mode()
def predict(model, loader, device, output, *, reference=False, direct=False):
    """Keep four files in the existing predictions format without holding all boxes in RAM."""
    regions = {h: [] for h in HORIZONS}
    with ExitStack() as stack:
        files = {h: stack.enter_context((output / f"h{h}_predictions.json").open("x")) for h in HORIZONS}
        for stream in files.values():
            stream.write('{"predictions":[')
        count = 0
        for batch in loader:
            if not reference:
                events = batch.get("history_events")
                forecast = model.direct_features if direct else model.rollout_features
                predictions = forecast(
                    batch["history_rgb"].to(device, non_blocking=True),
                    events.to(device, non_blocking=True) if events is not None else None,
                    horizon_steps=len(HORIZONS))
            # The four target images are used only after forecasting.
            for h, stream in files.items():
                i = h - 1
                target = model.forecaster.encode_latents(batch["future_rgb_target"][:, i].to(device, non_blocking=True))
                features = target if reference else predictions[:, i]
                if not reference:
                    regions[h].extend(_region_rows(features, target, batch["targets"][i], model.forecaster.grid_size))
                detections = postprocess(model.detector(features))
                for j, (meta, pred) in enumerate(zip(batch["meta"], detections, strict=True)):
                    record = dict(sample_id=meta["sample_id"], target_id=meta["target_ids"][i],
                                  boxes=pred["boxes"].float().cpu().tolist(),
                                  class_ids=pred["labels"].cpu().tolist(),
                                  scores=pred["scores"].float().cpu().tolist())
                    if count or j:
                        stream.write(",\n")
                    stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")))
            count += len(batch["meta"])
            if count % 100 < len(batch["meta"]):
                print(f"Rollout {count}/{len(loader.dataset)}", flush=True)
        for h, stream in files.items():
            stream.write('],"region_totals":')
            json.dump(None if reference else regions[h], stream, allow_nan=False)
            stream.write("}\n")


def score_cached(dataset, h, groups, path):
    """Recompute each group's AP on its full set of frames, including empty detections."""
    with Path(path).open() as handle:
        cache = json.load(handle)
    records = cache["predictions"]
    if [p["sample_id"] for p in records] != groups["all"]:
        raise ValueError("Missing, duplicate or out-of-order rollout predictions")
    totals = cache["region_totals"]
    if totals is not None:
        totals = np.asarray(totals, dtype=np.float64)
        if totals.shape != (len(records), 3, 3):
            raise ValueError("Incomplete rollout feature statistics")
    reports = {}
    view = dataset.for_horizon(h)
    index = {sid: i for i, sid in enumerate(groups["all"])}
    for key, ids in groups.items():
        rows = [index[sid] for sid in ids]
        evaluator = FutureDetectionEvaluator(view, sample_ids=ids)
        evaluator.update([records[i] for i in rows])
        report = evaluator.compute().to_dict()
        report["metadata"].update(subset=key, horizon_steps=h)
        if totals is not None:
            for region, (l1, cosine, n) in zip(("all", "foreground", "background"), totals[rows].sum(0)):
                if n:
                    report["metrics"][f"{region}_l1"] = float(l1 / n)
                    report["metrics"][f"{region}_cosine"] = float(cosine / n)
        reports[key] = report
    return reports


def _asset(path):
    with Path(path).open("rb") as handle:
        return dict(path=str(path), sha256=hashlib.file_digest(handle, "sha256").hexdigest())


def evaluate_rollout(config, splits, output, *, config_name, reference=False, direct=False,
                     max_samples=None, top_fraction=0.2):
    """Load one model once for the requested splits and keep their scores separate."""
    if direct and reference:
        raise ValueError("Direct prediction cannot be combined with the real-frame reference")
    mode = "future_reference" if reference else "direct" if direct else "autoregressive"
    options = config["evaluation"]
    device = setup_cuda(config)
    model = load_pipeline(config, persistence=reference).to(device)
    assets = {key: _asset(config["model"][key]) for key in
              ("encoder_checkpoint", "detector_checkpoint", "predictor_checkpoint") if config["model"].get(key)}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for split in splits:
        folder = output / split if len(splits) > 1 else output
        if folder != output:
            folder.mkdir()
        with rollout_dataset(config, split) as dataset:
            manifest = inventory(dataset, max_samples, top_fraction)
            groups = manifest["groups"]
            samples = Subset(dataset, range(len(groups["all"])))
            loader = DataLoader(samples, batch_size=options["batch_size"], shuffle=False,
                                num_workers=config["data"]["num_workers"], pin_memory=True, collate_fn=collate_rollout)
            manifest_path = folder / "inventory.json"
            manifest_path.write_text(json.dumps(manifest, allow_nan=False, separators=(",", ":")) + "\n")
            print(f"{mode} {split}: {len(samples)}/{dataset.full_inventory_size} common windows", flush=True)
            with inference_context(config):
                predict(model, loader, device, folder, reference=reference, direct=direct)
            summary = dict(config_name=config_name, split=split, assets=assets,
                           inventory=_asset(manifest_path), mode=mode,
                           precision=config["runtime"]["precision"], batch_size=options["batch_size"],
                           top_fraction=top_fraction, max_samples=max_samples, horizons={})
            for h in HORIZONS:
                reports = score_cached(dataset, h, groups, folder / f"h{h}_predictions.json")
                summary["horizons"][str(h)] = reports
                print(f"+{h*50} ms AP (0-1)", {k: v["metrics"]["AP"] for k, v in reports.items()}, flush=True)
            (folder / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
