# Direct Forecasting

两套训练配置都从随机初始化的 predictor 开始，使用冻结 DINOv2 和同一冻结检测头。检测头参与验证选点。M1-Direct 额外联合训练 RVT-S、FPN 和每层 Event cross-attention。两者不互相依赖。

| 训练 | 数据 | 配置 | 输出目录（相对 `$Work`） |
|---|---|---|---|
| B1-Direct | RGB | `configs/direct_rgb.yaml` | `outputs/direct_rgb` |
| M1-Direct | RGB 和历史 Event | `configs/direct_m1.yaml` | `outputs/direct_m1` |

## 启动

先按 [README](../README.md) 安装依赖并设置 `Work`。默认读取 `$Work/DSEC`、`$Work/models/dino_world/dinov2_vitb14_reg4_pretrain.pth` 和 `$Work/outputs/v31_detector/checkpoints/best.ckpt`。两次运行使用相同的可见 GPU 数，分别启动。

```bash
python -m foresight.train --config configs/direct_rgb.yaml
python -m foresight.train --config configs/direct_m1.yaml
```

默认 40 epochs、BF16、AdamW、5% warmup、cosine，predictor 学习率 1e-4，Event encoder 学习率 2e-4。使用全部可见 GPU。8 卡 × 每卡 2 个起点 × 累积 4 次为全局 batch 64。改为 4 卡时，将两份配方共用的 `optimization.accumulation_steps` 改为 8 即可保持相同 batch。

每个划分取四个未来目标都有效的共同起点。训练、验证、测试分别为 46,425、7,722、9,520 个起点。训练以 0.5 概率对全部历史 RGB、目标 RGB、框和 Event 同步水平翻转。验证和独立评测关闭翻转。

## 模型与训练目标

`supervision: direct` 固定观测截止时刻为末帧，输入四张历史 RGB 和可选的四段历史 Event。四个目标 query 分别位于 +50、+100、+150、+200 ms，只读取历史 K/V，空间注意力在各自目标帧内计算。所有目标 RGB 只供冻结 DINO 生成监督，未来 Event 不读取。训练按样本、四个时距、patch 和通道平均 SmoothL1，默认 β=0.1。没有对齐或检测损失。

训练保持 `stage: predictor`。省略 `supervision` 仍训练原有的四个移位下一帧目标。两种监督不能混用 `--resume`。新训练显式设置 `optimization.smooth_l1_beta` 可覆盖默认值。

验证时逐时距合并所有 rank 的预测后计算 COCO AP。四个 AP 的算术平均为 `val_AP`，以其最大值保存 `best.ckpt`。若显式将检测头设为 null，则按四时距特征损失最低值保存。另存 `best_foreground.ckpt` 与 `last.ckpt`。`metrics_val.json` 和 `validation_history.jsonl` 的 `horizons` 按步号 1–4 保存各自的特征、检测和逐类指标，检测分数为 0–1。日志示例为 `val_horizon/150ms/AP`。

恢复示例沿用保存的训练配方、优化器和同一 GPU 数。正式配方按轮数训练，`max_steps: -1`。Delta 短测中若同时限制步数和轮数，恰在轮末触发步数上限后只增大步数上限，Lightning 曾在下一轮未执行更新就结束。此时用 `resume_overrides: {max_steps: -1}` 恢复按轮数训练，确认剩余轮数足够，并核对 `global_step` 是否增加。

```bash
python -m foresight.train --config configs/direct_m1.yaml \
  --resume "$Work/outputs/direct_m1/checkpoints/last.ckpt"
```

## 独立评测

选择与权重匹配的模型。下例评测 M1，换成 `model=direct_rgb` 即可评测 B1。每个输出目录必须是新目录。默认依次评测 val 和 test。加 `--split val` 可只跑验证集。

```bash
model=direct_m1
root="$Work/outputs/$model"
python -m foresight.evaluate_rollout --config "configs/$model.yaml" \
  --ckpt "$root/checkpoints/best.ckpt" --direct --output-dir "$root/eval_direct"
python -m foresight.evaluate_rollout --config "configs/$model.yaml" \
  --ckpt "$root/checkpoints/best.ckpt" --output-dir "$root/eval_ar"
python scripts/summarize_rollout.py "$root/eval_direct/val/metrics.json" \
  "$root/eval_ar/val/metrics.json" > "$root/comparison_val.csv"
```

独立评测通过 `--direct` 明确指定直接查询，省略时执行原有 50 ms 自回归。两者复用相同起点及高动态、非匀速分组，并在 `metrics.json` 分别标记 `direct` 与 `autoregressive`。CSV 中 AP/AR 以百分制展示。工作台当前仅支持自回归和真实帧参照，导出命令会拒绝将 Direct 写成 AR 成绩。

推理时 `model.direct_features(rgb, events)` 返回四个并行目标 [B,4,2048,768]。仅查询 +150 ms 可调用 `model.features(rgb, events, horizon_steps=3, direct=True)`。RGB-only 的 events 取 None。
