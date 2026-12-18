"""Run one M1-Direct SSL ablation with the standard training and evaluation CLIs."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from foresight.config import ROOT, load_config


def launch(module, *args):
    subprocess.run([sys.executable, "-m", f"foresight.{module}", *args], cwd=ROOT, check=True)


def summarize(folder, validation):
    """Turn the existing export and the selected validation record into a short report."""
    data = json.loads((folder / "dashboard-import.json").read_text())
    meta, losses = validation["metadata"], validation["metrics"]
    lines = [f"# {data['experiment_name']}", "",
             f"Epoch {meta['epoch']} · global_step {meta['global_step']} · "
             f"val AP {100 * losses['AP']:.3f} · prediction loss {losses['prediction_loss']:.6f} · "
             f"total loss {losses['total_loss']:.6f}"]
    if "event_key_alpha" in meta:
        lines.append("Event key α (layer order) = " + ", ".join(f"{x:.6g}" for x in meta["event_key_alpha"]))
    if "change_weight" in meta:
        lines.append(f"Change loss {losses['change_loss']:.6f} · weight {meta['change_weight']}")
    for split in ("val", "test"):
        info = next(r["rollout"] for r in data["results"] if r["split"] == split)
        lines.append(f"{split} inventory {info['inventorySha256'][:12]} · encoder {info['encoderSha256'][:12]} · "
                     f"detector {info['detectorSha256'][:12]} · predictor {info['predictorSha256'][:12]}")
    lines += ["", "AP and AR in points. Means use all four horizons except AP150–200.", "",
              "| Split | Subset | N | +50 ms | +100 ms | +150 ms | +200 ms | Mean AP | AP150–200 | AP50 | AP75 | AR100 | AP_S | FG L1 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for split in ("val", "test"):
        for subset in ("all", "high_motion", "nonuniform"):
            rows = sorted((r for r in data["results"] if r["split"] == split and r["rollout"]["subset"] == subset),
                          key=lambda r: r["rollout"]["horizonMs"])
            ap = [100 * r["metrics"]["AP"] for r in rows]
            values = [*ap, mean(ap), mean(ap[-2:])]
            for key in ("AP50", "AP75", "AR100", "APs", "foreground_l1"):
                scores = [r["metrics"].get(key) for r in rows]
                values.append(None if None in scores else mean(scores) * (1 if key == "foreground_l1" else 100))
            cells = [split, subset, str(rows[0]["num_samples"])]
            cells += ["NA" if x is None else f"{x:.3f}" for x in values[:-1]]
            cells.append("NA" if values[-1] is None else f"{values[-1]:.6f}")
            lines.append("| " + " | ".join(cells) + " |")
    if any("| NA |" in line for line in lines):
        lines.append("\nNA means at least one horizon lacks this metric.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("guided_keys", "change"))
    parser.add_argument("action", choices=("smoke", "train", "resume", "evaluate", "run"))
    parser.add_argument("--accumulation-steps", type=int, help="Override gradient accumulation for new training")
    args = parser.parse_args(argv)
    model = f"direct_m1_ssl_{args.variant}"
    config = ROOT / "configs" / f"{model}.yaml"
    root = Path(load_config(config)["output_dir"])
    if args.accumulation_steps is not None and args.action in ("evaluate", "resume"):
        parser.error("Evaluation and resume use the saved model. Omit --accumulation-steps.")
    smoke = args.action == "smoke"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if smoke:
        root = root.parent / f"smoke-{model}-{stamp}"
    if args.action in ("train", "run", "smoke"):
        # A temporary child YAML leaves the tracked recipe and full-run paths intact.
        with TemporaryDirectory() as tmp:
            train_config = config
            overrides = {}
            if args.accumulation_steps is not None:
                overrides["accumulation_steps"] = args.accumulation_steps
            recipe = {"extends": str(config), "optimization": overrides}
            if smoke:
                overrides["max_steps"] = 2
                recipe["runtime"] = {"limit_val_batches": 2, "log_every": 1}
                recipe["data"] = {"num_workers": 2}
            if overrides:
                train_config = Path(tmp) / config.name
                train_config.write_text(yaml.safe_dump(recipe))
            launch("train", "--config", train_config, "--output-dir", root)
    if args.action == "resume":
        launch("train", "--config", config, "--resume", root / "checkpoints/last.ckpt")
    if args.action in ("train", "resume"):
        return
    if smoke:
        launch("evaluate_direct", "--config", config, "--ckpt", root / "checkpoints/last.ckpt",
               "--split", "val", "--max-samples", "16", "--workers", "0", "--output-dir", root / "eval")
        print(f"Smoke results: {root}")
        return
    folder = root / "eval_direct" / "both" / f"full-{stamp}"
    best = root / "checkpoints/best.ckpt"
    launch("evaluate_direct", "--config", config, "--ckpt", best, "--output-dir", folder)
    name = f"261218-v3.1-M1-direct-ssl-{args.variant.replace('_', '-')}"
    launch("export_dashboard", "--input-dir", folder, "--experiment-name", name)

    from foresight.models.checkpoints import read_checkpoint
    saved = read_checkpoint(best)
    step, spec = saved["global_step"], saved["training_spec"]
    with (root / "validation_history.jsonl").open() as history:
        matches = [r for r in map(json.loads, history) if r["metadata"]["global_step"] == step]
    if not matches:
        raise ValueError(f"No validation record for best.ckpt step {step}. Dashboard export is in {folder}")
    report = summarize(folder, matches[-1])
    report += (f"\nGPUs {spec['world_size']} · per GPU {spec['batch_size_per_gpu']} · "
               f"accumulation {spec['accumulation_steps']} · seed {saved['config']['runtime']['seed']}\n")
    (folder / "p1.md").write_text(report, encoding="utf-8")
    print(report, f"Report: {folder / 'p1.md'}")


if __name__ == "__main__":
    main()
