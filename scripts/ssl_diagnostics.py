"""Summarize Event SSL training budgets and cached four-window validation."""

import argparse
import json
import math
import pickle

import yaml

from foresight.config import resolve_path


HORIZONS = [50, 100, 150, 200]


def checkpoint(path, notes):
    if not path.is_file():
        return None
    try:
        import torch
        saved = torch.load(path, weights_only=True, map_location="meta", mmap=True)
    except (ImportError, OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as exc:
        notes.append(f"{path.name} 无法安全读取元数据（{type(exc).__name__}）")
        return None
    if saved.get("stage") != "event_ssl":
        raise ValueError(f"Expected Event SSL training output in {path}")
    return saved


def budget(folder, data_root=None, steps=None):
    """Only last.ckpt records the final saved step. best.ckpt may be earlier."""
    notes = []
    config, spec, step = {}, {}, None
    for name in ("last.ckpt", "best.ckpt"):
        saved = checkpoint(folder / "checkpoints" / name, notes)
        if saved is None:
            continue
        spec = saved.get("training_spec", {})
        config = saved.get("config", {})
        if name == "last.ckpt":
            step = saved.get("global_step")
        break
    if not config:
        for name in ("config_resume.yaml", "config_train.yaml"):
            if (folder / name).is_file():
                config = yaml.safe_load((folder / name).read_text())
                break
    if not folder.is_dir():
        notes.append("未找到预训练目录，请指定实际目录")
    if step is None:
        notes.append("缺少可用的 last.ckpt 总步数")
    data = config.get("data", {})
    batch = spec.get("batch_size_per_gpu", data.get("batch_size"))
    accumulation = spec.get("accumulation_steps", config.get("optimization", {}).get("accumulation_steps"))
    world = spec.get("world_size")
    effective = batch * accumulation * world if batch and accumulation and world else None
    if not effective:
        notes.append("缺少每卡批量、累积步数或实际进程数，无法确定有效批量")
    ids = spec.get("train_sample_ids", data.get("train_sample_ids"))
    samples = len(ids) if ids is not None else None
    if config.get("stage") == "event_ssl" and steps and config.get("event_ssl", {}).get("horizon_steps", 1) != steps:
        raise ValueError(f"Expected {steps}-window Event SSL configuration in {folder}")
    if ids is None and data_root and config.get("stage") == "event_ssl":
        from foresight.data import dataset_from_config
        from foresight.data.definitions import DataError
        data["root"] = str(data_root)
        try:
            with dataset_from_config(config, "train") as dataset:
                samples = len(dataset)
            notes.append("起点数按保存的训练配置与当前 DSEC 重建，不计分布式补齐或重复轮次")
        except (ImportError, OSError, DataError) as exc:
            notes.append(f"无法重建训练起点数（{exc}）")
    elif ids is None:
        notes.append("缺少训练起点清单或用于重建的配置和数据")
    return dict(batch_size_per_gpu=batch, world_size=world, accumulation_steps=accumulation,
                effective_batch=effective, global_step=step, train_samples=samples,
                seed=config.get("runtime", {}).get("seed"), notes=notes)


def validation(folder):
    path = folder / "validation_history.jsonl"
    latest = folder / "metrics_val.json"
    records = []
    if path.is_file():
        with path.open() as stream:
            records = [json.loads(line) for line in stream if line.strip()]
    source = path.name
    if not records and latest.is_file():
        records = [json.loads(latest.read_text())]
        source = latest.name
    if not records:
        return None
    valid = [row for row in records if math.isfinite(row["metrics"]["event_future_loss"])]
    if not valid:
        raise ValueError(f"No finite Event SSL validation losses in {folder}")
    row = min(valid, key=lambda r: r["metrics"]["event_future_loss"])
    meta, metrics = row["metadata"], row["metrics"]
    result = dict(source=source, records=len(records), epoch=meta.get("epoch"),
                  global_step=meta.get("global_step"), val_samples=meta.get("num_samples"),
                  event_future_loss=metrics["event_future_loss"])
    if source == latest.name:
        best = checkpoint(folder / "checkpoints/best.ckpt", [])
        result["matches_best"] = bool(best and all(meta.get(k) is not None and meta[k] == best.get(k)
                                                  for k in ("epoch", "global_step")))
    if meta.get("recomputed"):
        result.update(recomputed=True, source_checkpoint=meta["source_checkpoint"],
                      full_val=meta["full_val"], precision=meta["precision"])
    cross = row.get("cross_horizon")
    if not cross:
        return result
    if cross["prediction_ms"] != HORIZONS or cross["target_ms"] != HORIZONS:
        raise ValueError("Expected 50, 100, 150 and 200 ms in both cross-horizon axes")
    result["cross_horizon"] = cross
    result["diagonal_advantage"] = {}
    for metric in ("focal_loss", "iou"):
        if len(cross[metric]) != 4 or any(len(r) != 4 for r in cross[metric]):
            raise ValueError(f"Expected a 4x4 {metric} matrix")
        # Choose the best other prediction for each fixed target window.
        direction = -1 if metric == "focal_loss" else 1
        gaps = []
        for j, column in enumerate(zip(*cross[metric], strict=True)):
            others = column[:j] + column[j + 1:]
            gaps.append(direction * column[j] - max(direction * x for x in others))
        result["diagonal_advantage"][metric] = gaps
    result["per_horizon"] = [
        dict(horizon_ms=h, **{key: metrics.get(f"event_{key}_{h}ms")
                              for key in ("precision", "recall", "activity")})
        for h in HORIZONS
    ]
    return result


def markdown(report):
    def value(x):
        if x is None:
            return "NA"
        return f"{x:.7f}" if isinstance(x, float) else str(x)

    def cells(values):
        return " | ".join(map(value, values))

    lines = ["# Event SSL 预训练", "",
             "| 方法 | 每卡批量 | 进程数 | 累积步数 | 有效批量 | 最后保存步数 | 训练起点数 | 种子 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    notes = []
    for label, key in (("单窗", "single"), ("四窗", "multi")):
        entry = report[key]
        fields = ("batch_size_per_gpu", "world_size", "accumulation_steps",
                  "effective_batch", "global_step", "train_samples", "seed")
        lines.append(f"| {label} | {cells(entry[k] for k in fields)} |")
        if entry["notes"]:
            notes.append(f"- {label}。{'。'.join(entry['notes'])}。")
    lines.extend(["", "有效批量按每卡批量、进程数和累积步数相乘，末批可能较小。", *notes, "", "## 四窗验证", ""])
    row = report["validation"]
    if not row:
        return "\n".join([*lines, "NA，未找到验证历史或最近一次验证报告。"])
    if row.get("recomputed"):
        selection = (f"由 {row['source_checkpoint']} 重算（{row['precision']}，"
                     f"{'全量' if row['full_val'] else '部分'} val），轮次与步数取自原权重")
    elif row.get("matches_best"):
        selection = "最近一次验证的 epoch 与 global_step 均与 best.ckpt 一致"
    elif row["source"] == "metrics_val.json":
        selection = "仅有最近一次验证，无法确认最佳轮"
    else:
        selection = f"现有 {row['records']} 条验证记录中平均 focal loss 最低的轮次"
    lines.append(f"{selection}。epoch（从 0 开始）为 {value(row['epoch'])}，"
                 f"global_step 为 {value(row['global_step'])}，验证起点数为 {value(row['val_samples'])}，"
                 f"平均 focal loss 为 {value(row['event_future_loss'])}。")
    if "cross_horizon" not in row:
        return "\n".join([*lines, "", "NA，该验证记录未保存交叉矩阵。"])
    for metric, title in (("focal_loss", "Focal loss（越低越好）"), ("iou", "IoU（越高越好）")):
        lines.extend(["", f"### {title}", "", "| 预测 / GT | 50 ms | 100 ms | 150 ms | 200 ms |",
                      "|---|---:|---:|---:|---:|"])
        for h, scores in zip(HORIZONS, row["cross_horizon"][metric], strict=True):
            lines.append(f"| {h} ms | {cells(scores)} |")
        lines.append(f"| 对角线优势 | {cells(row['diagonal_advantage'][metric])} |")
    lines.extend(["", "每列固定真实窗口。正值表示对应预测优于最强的其他预测。IoU 和下表均用 0–1 刻度。",
                  "", "| 未来窗口 | Precision | Recall | Activity |", "|---|---:|---:|---:|"])
    for scores in row["per_horizon"]:
        h = scores["horizon_ms"]
        lines.append(f"| [{h - 50}, {h}) ms | {cells(scores[k] for k in ('precision', 'recall', 'activity'))} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--single-dir", default="$Work/outputs/v31_event_ssl_pretrain")
    parser.add_argument("--multi-dir", default="$Work/outputs/event_ssl_multihorizon")
    parser.add_argument("--data-root", help="Reconstruct missing train counts from DSEC metadata")
    parser.add_argument("--validation-dir", help="Read recomputed four-window validation separately from training")
    parser.add_argument("--output-dir", help="Also write ssl.md and ssl.json here")
    args = parser.parse_args(argv)
    multi = resolve_path(args.multi_dir)
    source = resolve_path(args.validation_dir) if args.validation_dir else multi
    root = resolve_path(args.data_root) if args.data_root else None
    report = dict(single=budget(resolve_path(args.single_dir), root, 1),
                  multi=budget(multi, root, 4), validation=validation(source))
    message = markdown(report)
    if args.output_dir:
        output = resolve_path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "ssl.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        (output / "ssl.md").write_text(message + "\n")
    print(message)


if __name__ == "__main__":
    main()
