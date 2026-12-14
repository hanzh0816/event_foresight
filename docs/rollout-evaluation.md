# DSEC 四步评测与单方法导出

每次指定一个方法和一份联合训练权重。默认只加载一次模型，依次评测 val、test。每个划分包含 4 个时距 × 3 个子集。两个划分都完成后生成一份可直接导入实验工作台的 `dashboard-import.json`，共 24 条记录。

## 在内网运行

从评测分支的仓库根目录运行，激活已安装项目和 Event 依赖的环境。沿用 [README](../README.md) 的 `$Work`，其中包含 `DSEC/`、`models/dino_world/dinov2_vitb14_reg4_pretrain.pth` 和 `outputs/`。检测头默认取 `$Work/outputs/v31_detector/checkpoints/best.ckpt`。各方法沿用单步评测时的同一份正式检测头和 DINOv2 权重。

以 M1 β=0.1 为例，换成服务器实际根目录和本次评测的 checkpoint。

```bash
export Work=/absolute/path/to/work
CUDA_VISIBLE_DEVICES=0 python -m foresight.evaluate_rollout \
  --model m1_beta01 \
  --ckpt "$Work/outputs/v31_m1_beta01/checkpoints/best.ckpt"
```

- `--model` 选取[模型表](../configs/rollout_models.yaml)中的推理配置和实验名。预测模型必须传 `--ckpt`（同 `--predictor-checkpoint`），不会回退到配置中其他实验的权重。SSL 需用第二阶段联合训练权重。
- 推理配置不同时用 `--config configs/evaluate_m1_beta01.yaml` 覆盖默认值。配置路径相对仓库，权重和输出的相对路径从 `$Work` 解析。可用 `--detector-checkpoint` 指定共享检测头。沿用相同结构评测另一个实验时，用 `--experiment-name` 指定工作台原实验名。
- 默认 `--split both`。单独指定 `--split val`、`test` 或 `train` 会导出该划分的 12 条记录。用 `--max-samples 16` 检查流程时，每个划分仅取前 16 个起点并重新分组。正式评测去掉该参数。按资源调整 `--batch-size`、`--workers`。
- 同一方法再次评测其他权重时，用 `--output-dir` 指定一个新的输出目录，已有结果不会被覆盖。

### 方法与默认推理配置

| 方法 | `--model` | 推理配置（相对 configs/） |
|---|---|---|
| M1 β=0.1 | `m1_beta01` | `evaluate_m1_beta01.yaml` |
| B1 | `b1` | `evaluate_rgb.yaml` |
| 早期 M1 | `m1` | `evaluate_m1.yaml` |
| SSL、SSL＋aux | `ssl`、`ssl_aux` | `evaluate_m1.yaml` |
| 局部空间对应监督 | `local_corr` | `evaluate_m1_beta01.yaml` |
| RVT-M、RVT-L | `rvt_m`、`rvt_l` | `evaluate_m1_rvt_m.yaml`、`evaluate_m1_rvt_l.yaml` |
| 真实帧检测上界 | `future_reference` | `evaluate_rgb.yaml`，不传预测器权重 |

每个预测模型从同一观测截止点连续预测 4 步，每步 50 ms。上一步预测的 latent 进入下一步 RGB 上下文，历史 Event 特征及其时间戳保持不变。B1 只读 RGB。共享检测头分别读取四步预测。目标 RGB 仅在预测完成后用于计分。

### 单独评测真实帧上界

```bash
CUDA_VISIBLE_DEVICES=0 python -m foresight.evaluate_rollout --model future_reference
```

每个起点分别取 +50、+100、+150、+200 ms 的真实 RGB，经冻结 DINOv2 和共享检测头直接检测。四次检测相互独立，不经过预测器。与预测模型共用观测起点、运动分组和检测头。该参照可以看见真实目标帧，单独报告检测指标，不参与因果预测排名。

## 样本和指标

`rollout_dataset(config, split)` 支持 train、val、test。它在一次扫描中检查 40 帧历史到第 4 个未来帧的相邻时间间隔均为 50±1 ms，4 个目标帧都须有裁剪后有效的 GT 框。模型只取最后 4 帧历史，所有划分均关闭数据增强。已有单步训练与评测保留各自的清单。共同起点上 +50 ms 的 AP 应与相同起点的单步结果比较。

同一划分内用最后三帧观测中共同出现的轨迹计算两个分数。高动态取最大的末段框中心速度模长，非匀速取最大的相邻两段速度向量差的模长，均为 px/s。没有三帧共同轨迹的起点得零分。两组独立选取前 20%（向上取整，同分按样本 ID），允许重叠。可用 `--top-fraction` 调整。计分时保留所选未来帧内所有目标，分别重算 COCO AP。前景和背景误差按 patch 数加权。

## 结果目录

默认目录为 `$Work/outputs/rollout/<model>/both/full/`。单独指定一个划分时，`both` 换为该划分名，原始文件与导入文件同级。小样本评测使用 `smoke-<N>` 代替 `full`。

```text
full/
├── dashboard-import.json
├── val/
│   ├── metrics.json
│   ├── inventory.json
│   └── h1_predictions.json … h4_predictions.json
└── test/
    └── 同上
```

`dashboard-import.json` 仅在全部指定划分计分成功后生成，命令最后一行打印它的路径和记录数。每行保留该划分、时距和子集的所有检测、特征、逐类指标，样本数、GT 数、精度、权重及清单哈希。导出仅含配置及权重文件名，省去服务器绝对路径。四步均值由工作台按子集计算。val 和 test 各自独立统计，不混合求均值。

- 检测指标为 AP、AP50、AP75、APs、APm、APl、AR1、AR10、AR100，逐类保留 AP、AR 和 num_gt。AP/AR 使用 0–1 原始值。
- 特征指标为全图、前景和背景各自的 L1 与 cosine。缺测保留原始 null 或缺省。真实帧上界不含预测器哈希和特征误差。
- 各划分的 `metrics.json` 保留完整元数据和原始指标，可独立复核或单独导入。`inventory.json` 保存样本清单和分组统计。四份预测缓存保存逐帧框、分数、类别与区域统计，可用 `score_cached` 重新计分。

## 给内网 Agent 的导出提示词

> 只读取指定方法本次输出目录中的 dashboard-import.json，直接交付这一份文件。核对 experiment_name、checkpoint 和 config_name 与本次评测匹配。默认 val、test 各有 12 条 results，分别覆盖 4 个 horizonMs（50、100、150、200）和 3 个 subset（all、high_motion、nonuniform）。正式结果的 rollout.maxSamples 应为 null。若仅指定一个划分，则应有 12 条。不要重算、拼接、改单位或附带权重、预测框及内网路径。交付时标明方法、划分和记录数。若文件缺失或记录不全，报告异常并保留原始结果。

在工作台「导入导出」选择这一份 JSON，使用文件中的任务，预览后应用。进入「实验记录」选择 Rollout 查看各划分。
