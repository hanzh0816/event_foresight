"""Recompute four-window Event SSL validation when no saved matrix is available."""

import argparse

from lightning.pytorch import Trainer
import torch

from foresight.config import resolve_path
from foresight.training import CHECKPOINT_FORMAT, EventSSLTask
from foresight.training.monitoring import write_validation_report


def load_task(path, data_root):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = saved["config"]
    if (saved.get("foresight_format") != CHECKPOINT_FORMAT or saved.get("stage") != "event_ssl"
            or config.get("stage") != "event_ssl" or config.get("event_ssl", {}).get("horizon_steps") != 4):
        raise ValueError("Expected a four-window Event SSL training checkpoint")
    # Suppress the training task's automatic write with validation-only step 0.
    config["output_dir"] = None
    config["data"].update(root=str(data_root), val_sequences=None, val_sample_ids=None, val_stride=1)
    config["runtime"]["limit_val_batches"] = 1.0
    task = EventSSLTask(config)
    if (saved.get("input_spec") != task.input_spec
            or saved.get("event_encoder_architecture") != task.event_encoder.architecture
            or saved.get("event_decoder_architecture") != task.event_decoder.architecture):
        raise ValueError("Checkpoint input protocol or Event SSL architecture mismatch")
    task.load_state_dict(saved["state_dict"], strict=True)
    return task, saved["epoch"], saved["global_step"]


def validate(path, data_root, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    task, epoch, step = load_task(path, data_root)
    runtime = task.config["runtime"]
    torch.set_num_threads(runtime.get("cpu_threads", 4))
    torch.set_float32_matmul_precision("high")
    output.mkdir(parents=True, exist_ok=False)
    trainer = Trainer(accelerator="gpu", devices=1, precision=runtime["precision"],
                      logger=False, enable_checkpointing=False, default_root_dir=str(output),
                      use_distributed_sampler=False, limit_val_batches=1.0)
    trainer.validate(task, verbose=False)
    report = task.last_report
    if report["metadata"]["num_samples"] != len(task.datasets["val"]):
        raise RuntimeError("Incomplete Event SSL validation")
    report["metadata"].update(recomputed=True, source_checkpoint=path.name,
                              precision=runtime["precision"], split="val", full_val=True)
    write_validation_report(output, report, epoch=epoch, global_step=step)
    print(f"Completed: {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data-root", default="$Work/DSEC")
    parser.add_argument("--ckpt", default="$Work/outputs/event_ssl_multihorizon/checkpoints/best.ckpt")
    parser.add_argument("--output-dir", required=True, help="New directory for the validation records")
    args = parser.parse_args(argv)
    validate(resolve_path(args.ckpt), resolve_path(args.data_root), resolve_path(args.output_dir))


if __name__ == "__main__":
    main()
