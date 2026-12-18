# Direct Forecasting

各配置都从随机初始化的 predictor 开始，使用冻结 DINOv2 和同一冻结检测头。检测头参与验证选点。M1-Direct 额外联合训练 RVT-S、FPN 和每层 Event cross-attention。

| 训练 | 数据 | 配置 | 输出目录（相对 `$Work`） |
|---|---|---|---|
| B1-Direct | RGB | `configs/direct_rgb.yaml` | `outputs/direct_rgb` |
| M1-Direct | RGB 和历史 Event | `configs/direct_m1.yaml` | `outputs/direct_m1` |
| M1-Direct 时间分箱消融 | RGB 和窗内均分的历史 Event | `configs/direct_m1_bin_mean.yaml` | `outputs/direct_m1_bin_mean` |
| M1-Direct SSL | RGB 和历史 Event，加载预训练 Event 编码器 | `configs/direct_m1_ssl.yaml` | `outputs/direct_m1_ssl` |
| M1-Direct SSL+aux | 同上，另用下一窗口的事件占用标签 | `configs/direct_m1_ssl_aux.yaml` | `outputs/direct_m1_ssl_aux` |
| M1-Direct Multi-horizon Event SSL | RGB 和历史 Event，加载四窗口预训练的 Event 编码器 | `configs/direct_m1_ssl_multihorizon.yaml` | `outputs/direct_m1_ssl_multihorizon` |
| [M1-Direct SSL 引导 RGB 注意力](direct-p1.md) | 单窗 SSL，在 RGB 匹配中加入 Event Key | `configs/direct_m1_ssl_guided_keys.yaml` | `outputs/direct_m1_ssl_guided_keys` |
| [M1-Direct SSL 特征差分监督](direct-p1.md) | 单窗 SSL，约束相邻未来时刻的 DINO 特征变化 | `configs/direct_m1_ssl_change.yaml` | `outputs/direct_m1_ssl_change` |

## 启动

先按 [README](../README.md) 安装依赖并设置 `Work`。默认读取 `$Work/DSEC`、`$Work/models/dino_world/dinov2_vitb14_reg4_pretrain.pth` 和 `$Work/outputs/v31_detector/checkpoints/best.ckpt`。两次运行使用相同的可见 GPU 数，分别启动。

```bash
python -m foresight.train --config configs/direct_rgb.yaml
python -m foresight.train --config configs/direct_m1.yaml
```

默认 40 epochs、BF16、AdamW、5% warmup、cosine，predictor 学习率 1e-4，Event encoder 学习率 2e-4。训练使用全部可见 GPU。各配置共用 `direct_rgb.yaml` 中的批量设置。

训练和训练内验证每卡每批读取 8 个观测起点，每个 DataLoader 使用 16 个 worker。默认 `optimization.accumulation_steps: 1`，8 卡每次更新使用 64 个起点，共监督 256 个未来时刻。若使用 4 卡，将累积步数设为 2 即可保持全局 batch 64。独立评测使用 `evaluation.batch_size`，默认为 1。

每个划分取四个未来目标都有效的共同起点。训练、验证、测试分别为 46,425、7,722、9,520 个起点。训练以 0.5 概率对全部历史 RGB、目标 RGB、框和 Event 同步水平翻转。验证和独立评测关闭翻转。

## 模型与训练目标

`supervision: direct` 固定观测截止时刻为末帧，输入四张历史 RGB 和可选的四段历史 Event。四个目标 query 分别位于 +50、+100、+150、+200 ms，只读取历史 K/V，空间注意力在各自目标帧内计算。所有目标 RGB 只供冻结 DINO 生成监督。仅 SSL+aux 的训练和训练内验证读取后续 Event 作为标签。RGB 预测损失按样本、四个时距、patch 和通道平均 SmoothL1，默认 β=0.1。没有对齐或检测损失。

训练保持 `stage: predictor`。省略 `supervision` 仍训练原有的四个移位下一帧目标。两种监督不能混用 `--resume`。新训练显式设置 `optimization.smooth_l1_beta` 可覆盖默认值。

验证时逐时距合并所有 rank 的预测后计算 COCO AP。四个 AP 的算术平均为 `val_AP`，以其最大值保存 `best.ckpt`。若显式将检测头设为 null，则按四时距特征损失最低值保存。另存 `best_foreground.ckpt` 与 `last.ckpt`。`metrics_val.json` 和 `validation_history.jsonl` 的 `horizons` 按步号 1–4 保存各自的特征、检测和逐类指标，检测分数为 0–1。日志示例为 `val_horizon/150ms/AP`。

恢复示例沿用保存的训练配方、优化器和同一 GPU 数。正式配方按轮数训练，`max_steps: -1`。Delta 短测中若同时限制步数和轮数，恰在轮末触发步数上限后只增大步数上限，Lightning 曾在下一轮未执行更新就结束。此时用 `resume_overrides: {max_steps: -1}` 恢复按轮数训练，确认剩余轮数足够，并核对 `global_step` 是否增加。

```bash
python -m foresight.train --config configs/direct_m1.yaml \
  --resume "$Work/outputs/direct_m1/checkpoints/last.ckpt"
```

## 独立评测

Direct 模型只做固定观测截止时刻的直接预测。评测沿用训练 YAML。下例评测 M1-Direct，换成 `model=direct_rgb` 即可评测 B1-Direct。

```bash
model=direct_m1
root="$Work/outputs/$model"
python -m foresight.evaluate_direct --config "configs/$model.yaml" \
  --ckpt "$root/checkpoints/best.ckpt"
```

独立评测自动使用本机全部可见 GPU，无需 `torchrun`。可用 `CUDA_VISIBLE_DEVICES=0,1` 限定两张卡。`--batch-size` 和 `--workers` 按卡设置，`--max-samples` 对每个划分的全部 GPU 合计生效。程序汇总所有卡的预测后统一计分。参照[单卡与多卡对照](rollout-evaluation.md#multi-gpu)检查结果时，使用 `foresight.evaluate_direct` 和上面的 Direct 配置及权重。

默认依次评测 val 和 test，结果保存在 `$root/eval_direct/both/full-<时间戳>/` 下的 `val/` 和 `test/`。指定 `--output-dir` 时请使用新目录。单独评测可选 `--split val`、`--split test` 或 `--split train`，结果直接写入本次输出目录。检查流程可加 `--max-samples 8 --batch-size 2 --workers 0`。

每个划分沿用四档共同起点与相同的运动分组。每个起点只编码一次历史，四个查询之间不回填预测结果。每个时距分别计算全集、高动态和非匀速 Top 20% 的检测与特征指标。每个划分保存 `inventory.json`、四份预测缓存和 `metrics.json`，其中 `mode` 为 `direct`。AP 和 AR 取值为 0–1。

在 Python 中用 `load_pipeline(config)` 加载配置中指定的预测器和检测头。`model.direct_features(rgb, events)` 返回四个时距的特征，形状为 `[B,4,2048,768]`。仅查询 +150 ms 可调用 `model.direct_features(rgb, events, horizon_steps=3, last_only=True)[:, 0]`。RGB-only 的 `events` 取 `None`。

保留四份预测缓存即可做[四时距交叉评测](cross-horizon.md)，检查固定 GT 时预测时距对 AP、AP75 的影响。

## M1-Direct 时间分箱消融

该实验检验每个 50 ms 窗口内的 5 ms 分箱信息能带来多少收益。`direct_m1_bin_mean.yaml` 继承 `direct_m1.yaml`，只改变 `data.event_bin_mean` 和输出目录。每个窗口、像素和极性独立处理，将 10 个时间 bin 的原始计数均值写回这 10 个通道，再做 `log1p` 和原有的空间缩放。压缩前的总计数、极性、四个窗口的先后顺序和活动掩码保持不变。RVT-S 仍接收 20 通道输入。

训练、验证和独立评测都使用同一份消融配置。从头训练，保持与完整 M1-Direct 相同的随机种子、GPU 数、全局 batch、训练轮数和权重选择规则。

```bash
python -m foresight.train --config configs/direct_m1_bin_mean.yaml
python -m foresight.evaluate_direct --config configs/direct_m1_bin_mean.yaml \
  --ckpt "$Work/outputs/direct_m1_bin_mean/checkpoints/best.ckpt"
```

建议实验名为 `261216-v3.1-M1-direct-bin-mean`，导出时通过 `--experiment-name` 指定。比较每个时距的「完整 M1-Direct − 消融模型」AP 和 AP75，重点看 +150/+200 ms。均分还会改变输入稀疏度和对数压缩后的幅值，分差不能单独归因于事件的先后顺序。

<a id="event-ssl"></a>

## M1-Direct 的 Event SSL 初始化与辅助监督

两组实验都继承有序分箱的 `direct_m1.yaml`，共用 `$Work/outputs/v31_event_ssl_pretrain/checkpoints/best.ckpt`。这是 `codex/event-future-ssl` 上 `configs/event_ssl_pretrain.yaml` 训练的第一阶段权重，checkpoint 中的 `stage` 应为 `event_ssl`。若文件位置不同，只需修改 `direct_m1_ssl.yaml` 中的 `model.event_checkpoint`。新训练不传 `--resume`。

- **SSL** 加载并微调 RVT-S、FPN 和输出投影。预测器和融合层随机初始化，只优化四时距平均 RGB 预测损失。
- **SSL+aux** 额外加载同一 checkpoint 中的 Event Decoder。它逐帧读取预测器已使用的 RVT 特征，预测每个历史时间戳 `t_i` 后 `[t_i, t_i + 50 ms)` 内的事件占用。标签由原始事件生成，形状为 `[B,4,10,2,128,256]`，两个极性依次为负、正。最晚的标签止于观测截止时刻后 50 ms。预测器始终只接收历史输入。

辅助损失在每个样本和历史时刻内分别对正负样本求 focal loss 均值，取实际存在的类别均值，再对样本和时间求平均。默认 γ=2，总损失为 `prediction_loss + 0.1 × event_future_loss`。辅助梯度更新 Event 编码器及 Decoder，Decoder 与预测器共用 1e-4 的学习率。训练内验证单独报告 `val_event_future_loss`，仍以四时距平均 `val_AP` 选点。

在内网环境中运行以下测试。测试使用小型模型和合成数据，正式训练时才读取真实的预训练权重。

```bash
python -m pytest -q tests/test_direct_ssl.py tests/test_direct_training.py \
  tests/test_rollout_data.py tests/test_direct_evaluation.py
```

两组实验分别执行以下训练和评测命令。续训时给对应的训练命令追加 `--resume "$Work/outputs/<模型目录>/checkpoints/last.ckpt"`。续训从完整 checkpoint 恢复，不再读取预训练文件。独立评测只加载训练好的预测模型和共享检测头，不构造辅助 Decoder 或未来 Event 标签。

```bash
python -m foresight.train --config configs/direct_m1_ssl.yaml
python -m foresight.evaluate_direct --config configs/direct_m1_ssl.yaml \
  --ckpt "$Work/outputs/direct_m1_ssl/checkpoints/best.ckpt"

python -m foresight.train --config configs/direct_m1_ssl_aux.yaml
python -m foresight.evaluate_direct --config configs/direct_m1_ssl_aux.yaml \
  --ckpt "$Work/outputs/direct_m1_ssl_aux/checkpoints/best.ckpt"
```

建议导出实验名分别用 `261217-v3.1-M1-direct-ssl` 和 `261217-v3.1-M1-direct-ssl-aux`。比较 SSL 与 M1-Direct，衡量包含额外预训练预算的整体收益。比较 SSL+aux 与 SSL，检验相同初始化下继续监督下一窗口事件占用的效果。

## M1-Direct 的多时距 Event 预训练与迁移

两个阶段共用同一个 `Work` 目录。在 `codex/event-future-ssl` 分支运行预训练，使用最后一个历史状态预测观测截止后连续四个 50 ms 窗口的事件占用。

```bash
python -m foresight.train --config configs/event_ssl_multihorizon.yaml
```

预训练完成后，在 `codex/direct-event-ssl` 分支运行微调和评测。配置继承 `direct_m1_ssl.yaml`，将初始化权重改为 `$Work/outputs/event_ssl_multihorizon/checkpoints/best.ckpt`，并单独保存微调产物。首次微调不传 `--resume`。

```bash
python -m foresight.train --config configs/direct_m1_ssl_multihorizon.yaml
python -m foresight.evaluate_direct --config configs/direct_m1_ssl_multihorizon.yaml \
  --ckpt "$Work/outputs/direct_m1_ssl_multihorizon/checkpoints/best.ckpt"
```

微调仅迁移 RVT-S、FPN 和输出投影，丢弃预训练的 80 通道 Decoder。预测器和融合层从随机初始化开始，读取全部四个历史状态，只优化四时距平均 RGB 特征损失（SmoothL1 β=0.1）。建议导出实验名为 `261217-v3.1-M1-direct-ssl-multihorizon`，与单窗口预训练的 M1-Direct SSL 比较 +150、+200 ms 的 AP 和四时距平均 AP。

## 从已有评测导出到工作台

将 `RUN_DIR` 设为 `evaluate_direct` 输出的 `Completed` 目录。默认评测目录包含 `val/metrics.json` 和 `test/metrics.json`，单划分目录直接包含 `metrics.json`。导出只读取这些指标，无需加载模型或重新推理。

```bash
RUN_DIR="$Work/outputs/direct_m1/eval_direct/both/full-<时间戳>"
python -m foresight.export_dashboard --input-dir "$RUN_DIR" \
  --experiment-name 261215-v3.1-M1-direct
```

B1-Direct 使用 `direct_rgb` 目录和实验名 `261215-v3.1-B1-direct`。已有实验沿用工作台原名。每个模型单独导出，生成的 `$RUN_DIR/dashboard-import.json` 包含 24 条结果，单划分为 12 条。再次导出会替换同名文件。

工作台以 `task=rollout` 归类多时距评测，用 `rollout.mode=direct` 标识直接预测。导入预览应显示「直接预测」。[内网 Agent 导出提示词](https://event-rgb-experiments.hanzhonghui0816.chatgpt.site/help#export-prompt)
