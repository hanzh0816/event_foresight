"""Combine comparable rollout metrics as CSV. AP and AR are in points (0 to 100)."""

import argparse
import csv
import json
from pathlib import Path
import sys


def rows(paths):
    protocol = {}
    seen = set()
    for path in paths:
        run = json.loads(path.read_text())
        split = run["split"]
        model = run.get("model")  # Legacy metrics included a registry key.
        if not model:
            predictor = run["assets"].get("predictor_checkpoint")
            model = f"{run['config_name']}@{predictor['sha256'][:12]}" if predictor else run["mode"]
        key = (model, split, run["mode"])
        if key in seen:
            raise ValueError(f"Duplicate result for {model} {split} {run['mode']}")
        seen.add(key)
        signature = (run["inventory"]["sha256"], run["assets"]["encoder_checkpoint"]["sha256"],
                     run["assets"]["detector_checkpoint"]["sha256"], run["precision"])
        if protocol.setdefault(split, signature) != signature:
            raise ValueError(f"Inconsistent samples, groups, encoder, detector or precision for {split}: {path}")
        for step, groups in run["horizons"].items():
            for group, report in groups.items():
                meta = report["metadata"]
                result = dict(model=model, split=split, mode=run["mode"], horizon_ms=int(step) * 50,
                              subset=group, top_fraction=run["top_fraction"], max_samples=run["max_samples"],
                              num_samples=meta["num_samples"], num_gt=meta["num_gt"])
                for key, value in report["metrics"].items():
                    result[key] = value * 100 if value is not None and key.startswith(("AP", "AR")) else value
                yield result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    records = list(rows(parser.parse_args(argv).reports))
    columns = list(dict.fromkeys(k for row in records for k in row))
    writer = csv.DictWriter(sys.stdout, fieldnames=columns)
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    main()
