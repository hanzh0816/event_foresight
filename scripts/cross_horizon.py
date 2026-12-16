"""Score cached forecast boxes against all four DSEC horizons. Print Markdown to stdout."""

import argparse
import hashlib
import json
import math
import sys

from foresight.config import resolve_path
from foresight.data.rollout import HORIZONS, rollout_dataset
from foresight.evaluation import FutureDetectionEvaluator


def read_run(root, split):
    folder = root if (root / "metrics.json").is_file() else root / split
    summary = json.loads((folder / "metrics.json").read_text())
    manifest = (folder / "inventory.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != summary["inventory"]["sha256"]:
        raise ValueError(f"Inventory does not match metrics in {folder}")
    inventory = json.loads(manifest)
    if summary["split"] != split or inventory["split"] != split:
        raise ValueError(f"Expected {split} results in {folder}")
    return folder, summary, inventory["groups"]


def score_row(dataset, path, predicted_step, all_ids):
    # Only keep one prediction horizon in memory. Never reuse its latent errors.
    with path.open() as handle:
        records = json.load(handle)["predictions"]
    by_id = {record["sample_id"]: record for record in records}
    if len(by_id) != len(records) or by_id.keys() != set(all_ids):
        raise ValueError(f"Missing, duplicate or unexpected observation IDs in {path}")
    for sid, (seq, end) in zip(dataset.sample_ids, dataset.windows, strict=True):
        if by_id[sid]["target_id"] != f"{seq}/{end + predicted_step:06d}":
            raise ValueError(f"Wrong source target for {sid} in {path}")

    row = []
    for gt_step in HORIZONS:
        evaluator = FutureDetectionEvaluator(dataset.for_horizon(gt_step))
        # Same observation and predictions. Change only the target ID of the in-memory copy.
        evaluator.update(dict(by_id[sid], target_id=f"{seq}/{end + gt_step:06d}")
                         for sid, (seq, end) in zip(dataset.sample_ids, dataset.windows, strict=True))
        row.append(evaluator.compute().metrics)
    return row


def score_run(dataset, folder, summary, groups, subset):
    matrices = {"AP": [], "AP75": []}
    for step in HORIZONS:
        print(f"{summary['config_name']} {dataset.split}/{subset} prediction +{step * 50} ms",
              file=sys.stderr, flush=True)
        row = score_row(dataset, folder / f"h{step}_predictions.json", step, groups["all"])
        original = summary["horizons"][str(step)][subset]
        if original["metadata"]["num_samples"] != len(dataset):
            raise ValueError(f"Sample count mismatch in {folder} h{step}")
        for key, matrix in matrices.items():
            values = [cell[key] for cell in row]
            expected = original["metrics"][key]
            if not math.isclose(values[step - 1], expected, abs_tol=1e-6):
                raise ValueError(f"{folder} h{step} {key} diagonal {values[step-1]} != {expected}")
            matrix.append(values)
    return matrices


def markdown(summary, matrices):
    predictor = summary["assets"].get("predictor_checkpoint")
    sha = predictor["sha256"][:12] if predictor else "—"
    limit = summary["max_samples"]
    label = "" if limit is None else f" · 限量评测 max_samples={limit}"
    lines = [f"## {summary['config_name']} · {summary['mode']} · predictor {sha}{label}"]
    for metric, matrix in matrices.items():
        lines.extend(["", f"### {metric}（0–100）", "",
                      "| 预测 / GT | +50 ms | +100 ms | +150 ms | +200 ms |",
                      "|---|---:|---:|---:|---:|"])
        for step, row in zip(HORIZONS, matrix, strict=True):
            scores = " | ".join(f"{100 * value:.3f}" for value in row)
            lines.append(f"| +{step * 50} ms | {scores} |")
        gaps = [col[j] - max(col[:j] + col[j+1:]) for j, col in enumerate(zip(*matrix))]
        lines.extend(["", "各列对角线减去该列其余最高分（点）　" +
                      " / ".join(f"{100 * gap:+.3f}" for gap in gaps)])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input-dir", nargs="+", required=True, help="Completed runs or split directories")
    parser.add_argument("--split", choices=("val", "test", "train"), default="val")
    parser.add_argument("--subset", choices=("all", "high_motion", "nonuniform"), default="all")
    parser.add_argument("--data-root", default="$Work/DSEC")
    args = parser.parse_args(argv)
    runs = [read_run(resolve_path(path), args.split) for path in args.input_dir]
    protocols = {(s["inventory"]["sha256"], s["assets"]["detector_checkpoint"]["sha256"],
                  s["assets"]["encoder_checkpoint"]["sha256"], s["precision"]) for _, s, _ in runs}
    if len(protocols) != 1:
        parser.error("Compare runs with the same inventory, detector, encoder and precision")
    inventory, detector, encoder, precision = protocols.pop()
    ids = runs[0][2][args.subset]
    # The annotation reader needs neither RGB decoding nor Event HDF5 files.
    config = {"data": {"root": resolve_path(args.data_root)}}
    with rollout_dataset(config, args.split, sample_ids=ids, future_rgb=False) as dataset:
        reports = []
        for folder, summary, groups in runs:
            matrices = score_run(dataset, folder, summary, groups, args.subset)
            reports.append(markdown(summary, matrices))
    print(f"# {args.split} · {args.subset} · {len(ids)} 个起点 · {precision}\n")
    print(f"清单 {inventory[:12]} · 检测头 {detector[:12]} · 编码器 {encoder[:12]} · 对角线已复核\n")
    print("\n\n".join(reports))


if __name__ == "__main__":
    main()
