"""One pass over common DSEC cutoffs, followed by per-horizon COCO scoring."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from ..data.rollout import HORIZONS, collate_rollout, rollout_dataset
from ..inference.pipeline import inference_context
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
def cache_predictions(model, loader, device, output, *, forecast, shard=False):
    """Stream detections to disk. Only the real-frame reference has no forecast."""
    reference = forecast is None
    regions = {h: [] for h in HORIZONS}
    with ExitStack() as stack:
        suffix = "part" if shard else "json"
        files = {h: stack.enter_context((output / f"h{h}_predictions.{suffix}").open("x")) for h in HORIZONS}
        if not shard:
            for stream in files.values():
                stream.write('{"predictions":[')
        count = 0
        for batch in loader:
            if not reference:
                events = batch.get("history_events")
                predictions = forecast(
                    batch["history_rgb"].to(device, non_blocking=True),
                    events.to(device, non_blocking=True) if events is not None else None,
                    horizon_steps=len(HORIZONS))
            # Only the observed history is passed to the predictor.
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
                print(f"{device} evaluated {count}/{len(loader.dataset)}", flush=True)
        for h, stream in files.items():
            totals = None if reference else regions[h]
            if shard:
                (output / f"h{h}_regions.json").write_text(json.dumps(totals, allow_nan=False))
            else:
                _finish_cache(stream, totals)


def _finish_cache(stream, totals):
    stream.write('],"region_totals":')
    json.dump(totals, stream, allow_nan=False)
    stream.write("}\n")


def _merge_shards(folders, h, path, *, reference):
    """Concatenate contiguous, nonempty ranges in inventory order, without reparsing boxes."""
    totals = None if reference else []
    with path.open("x") as stream:
        stream.write('{"predictions":[')
        for rank, folder in enumerate(folders):
            if rank:
                stream.write(",\n")
            fragment = folder / f"h{h}_predictions.part"
            with fragment.open() as part:
                copyfileobj(part, stream)
            fragment.unlink()
            if not reference:
                regions = folder / f"h{h}_regions.json"
                totals.extend(json.loads(regions.read_text()))
                regions.unlink()
        _finish_cache(stream, totals)


def score_cached(dataset, h, groups, path):
    """Recompute each group's AP on its full set of frames, including empty detections."""
    with Path(path).open() as handle:
        cache = json.load(handle)
    records = cache["predictions"]
    if [p["sample_id"] for p in records] != groups["all"]:
        raise ValueError("Missing, duplicate or out-of-order predictions")
    totals = cache["region_totals"]
    if totals is not None:
        totals = np.asarray(totals, dtype=np.float64)
        if totals.shape != (len(records), 3, 3):
            raise ValueError("Incomplete feature statistics")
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


def _batch_shards(count, batch_size, devices):
    """Keep the original minibatches, including the single final partial batch."""
    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    batches = (count + batch_size - 1) // batch_size
    devices = min(devices, batches)
    size, extra = divmod(batches, devices)
    shards = []
    start = 0
    for rank in range(devices):
        stop = min(count, start + (size + (rank < extra)) * batch_size)
        shards.append(range(start, stop))
        start = stop
    return shards


@dataclass
class _Split:
    dataset: Dataset
    folder: Path
    groups: dict
    shards: list[range]
    destinations: list[Path]


def _predict_rank(rank, config, jobs, load):
    # A model is created on its own GPU once and reused across val and test.
    model, device, forecast = load(config, rank)
    workers = config["data"]["num_workers"]
    for job in jobs:
        if rank >= len(job.shards):
            continue
        indices = job.shards[rank]
        print(f"{device} {job.dataset.split}: samples [{indices.start}, {indices.stop})", flush=True)
        loader = DataLoader(
            Subset(job.dataset, indices), batch_size=config["evaluation"]["batch_size"],
            shuffle=False, num_workers=workers, pin_memory=torch.device(device).type == "cuda",
            prefetch_factor=config["data"].get("prefetch_factor", 1) if workers else None,
            collate_fn=collate_rollout,
        )
        with inference_context(config):
            cache_predictions(model, loader, device, job.destinations[rank],
                              forecast=forecast, shard=len(job.shards) > 1)


def evaluate_horizons(config, splits, output, *, config_name, load, mode,
                      max_samples=None, top_fraction=0.2):
    """Plan global groups once, run independent GPU workers, then score all cutoffs together."""
    devices = torch.cuda.device_count()
    if not devices:
        raise RuntimeError("CUDA is required; expose GPUs through CUDA_VISIBLE_DEVICES")
    batch_size = config["evaluation"]["batch_size"]
    assets = {key: _asset(config["model"][key]) for key in
              ("encoder_checkpoint", "detector_checkpoint", "predictor_checkpoint") if config["model"].get(key)}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        jobs = []
        for split in splits:
            folder = output / split if len(splits) > 1 else output
            if folder != output:
                folder.mkdir()
            dataset = stack.enter_context(rollout_dataset(config, split))
            manifest = inventory(dataset, max_samples, top_fraction)
            groups = manifest["groups"]
            count = len(groups["all"])
            shards = _batch_shards(count, batch_size, devices)
            destinations = [folder]
            if len(shards) > 1:
                destinations = [Path(stack.enter_context(TemporaryDirectory(dir=folder))) for _ in shards]
            jobs.append(_Split(dataset, folder, groups, shards, destinations))
            manifest_path = folder / "inventory.json"
            manifest_path.write_text(json.dumps(manifest, allow_nan=False, separators=(",", ":")) + "\n")
            print(f"{mode} {split}: {count}/{dataset.full_inventory_size} common windows, "
                  f"{len(shards)} GPU(s)", flush=True)

        workers = max(len(job.shards) for job in jobs)
        if workers == 1:
            _predict_rank(0, config, jobs, load)
        else:
            torch.multiprocessing.spawn(_predict_rank, args=(config, jobs, load), nprocs=workers)

        for job in jobs:
            folder = job.folder
            summary = dict(config_name=config_name, split=job.dataset.split, assets=assets,
                           inventory=_asset(folder / "inventory.json"), mode=mode,
                           precision=config["runtime"]["precision"], batch_size=batch_size,
                           top_fraction=top_fraction, max_samples=max_samples, horizons={})
            for h in HORIZONS:
                path = folder / f"h{h}_predictions.json"
                if len(job.shards) > 1:
                    _merge_shards(job.destinations, h, path, reference=mode == "future_reference")
                reports = score_cached(job.dataset, h, job.groups, path)
                summary["horizons"][str(h)] = reports
                print(f"+{h*50} ms AP (0-1)", {k: v["metrics"]["AP"] for k, v in reports.items()}, flush=True)
            (folder / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
