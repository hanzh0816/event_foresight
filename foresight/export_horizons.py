"""Convert completed four-horizon metrics to dashboard records without model or data access."""

import argparse
import json
import math
from pathlib import Path

from .config import resolve_path


def dashboard_rows(summary, modes):
    """Match the dashboard's rollout import fields without exporting server paths."""
    assets = summary["assets"]
    predictor = assets.get("predictor_checkpoint")
    mode = summary["mode"]
    if mode not in modes:
        hint = " Use foresight.export_direct for Direct predictions." if mode == "direct" else ""
        raise ValueError(f"Expected {' or '.join(modes)} metrics, got {mode!r}.{hint}")
    if (mode == "future_reference") == bool(predictor):
        raise ValueError("Prediction mode does not match predictor checkpoint")
    if summary["split"] not in ("train", "val", "test"):
        raise ValueError("Expected train, val or test metrics")
    total = summary["horizons"]["1"]["all"]["metadata"]["num_samples"]
    if not 0 < summary["top_fraction"] <= 1 or (summary["max_samples"] is not None and total > summary["max_samples"]):
        raise ValueError("Invalid group fraction or sample count")
    for h in (1, 2, 3, 4):
        for subset in ("all", "high_motion", "nonuniform"):
            report = summary["horizons"][str(h)][subset]
            meta = report["metadata"]
            expected = total if subset == "all" else math.ceil(total * summary["top_fraction"])
            if (meta["split"] != summary["split"] or meta["subset"] != subset
                    or meta["horizon_steps"] != h or meta["prediction_ms"] != h * 50
                    or meta["metrics_unit"] != "0-1" or meta["num_missing_prediction_records"]
                    or meta["num_samples"] != expected or meta["num_targets"] != expected
                    or not expected or not meta["num_gt"] or report["metrics"]["AP"] is None):
                raise ValueError(f"Incomplete evaluation: {summary['split']} h{h} {subset}")
            yield dict(
                task="rollout", split=summary["split"], num_samples=expected,
                config_name=Path(summary["config_name"]).name,
                checkpoint=Path(predictor["path"]).name if predictor else None,
                metrics=report["metrics"],
                rollout=dict(
                    horizonMs=h * 50, subset=subset, mode=mode,
                    topFraction=summary["top_fraction"], maxSamples=summary["max_samples"],
                    precision=summary["precision"], numGT=meta["num_gt"], perClass=report["per_class"],
                    inventorySha256=summary["inventory"]["sha256"],
                    encoderSha256=assets["encoder_checkpoint"]["sha256"],
                    detectorSha256=assets["detector_checkpoint"]["sha256"],
                    predictorSha256=predictor["sha256"] if predictor else None,
                ),
            )


def read_results(directory, modes):
    """Single-split runs have a root metrics.json. Paired runs require both splits."""
    single = directory / "metrics.json"
    if single.is_file():
        return list(dashboard_rows(json.loads(single.read_text(encoding="utf-8")), modes))

    results = []
    for split in ("val", "test"):
        path = directory / split / "metrics.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary["split"] != split:
            raise ValueError(f"Unexpected split in {path}")
        settings = {key: summary[key] for key in
                    ("config_name", "mode", "assets", "precision", "top_fraction", "max_samples")}
        if split == "val":
            val_settings = settings
        elif settings != val_settings:
            raise ValueError("Different weights or evaluation settings in val and test")
        results.extend(dashboard_rows(summary, modes))
    return results


def export_dashboard(argv, *, description, modes):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--input-dir", required=True, help="Output directory of one completed evaluation")
    parser.add_argument("--experiment-name", required=True, help="Experiment name on the dashboard")
    args = parser.parse_args(argv)
    name = args.experiment_name.strip()
    if not name:
        parser.error("Experiment name must not be blank")
    directory = resolve_path(args.input_dir)
    try:
        results = read_results(directory, modes)
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(f"Incomplete or invalid evaluation in {directory}: {error}")
    report = {"experiment_name": name, "results": results}
    destination = directory / "dashboard-import.json"
    temporary = directory / "dashboard-import.json.tmp"
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(f"Dashboard: {destination} ({len(results)} results)", flush=True)
    return report
