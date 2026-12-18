# DSEC 四步评测与单方法导出

一次评测一个预测器或真实帧检测上界。默认依次评测 val、test。评测只保存原始结果。交付时再指定实验名称，导出一份包含两个划分、4 个时距 × 3 个子集的 `dashboard-import.json`，共 24 条记录。

## 在内网运行

从评测分支的仓库根目录运行，激活已安装项目和 Event 依赖的环境。沿用 [README](../README.md) 的 `$Work`，其中包含 `DSEC/`、`models/dino_world/dinov2_vitb14_reg4_pretrain.pth` 和 `outputs/`。共享检测头默认取 `$Work/outputs/v31_detector/checkpoints/best.ckpt`，可以用 `--detector-checkpoint` 覆盖。各方法沿用单步评测时的同一份正式检测头和 DINOv2 权重。

### 预测模型

以 M1 β=0.1 为例，换成服务器实际根目录和本次评测的 checkpoint。

```bash
export Work=/absolute/path/to/work
CUDA_VISIBLE_DEVICES=0 python -m foresight.evaluate_rollout \
  --config configs/evaluate_m1_beta01.yaml \
  --ckpt "$Work/outputs/v31_m1_beta01/checkpoints/best.ckpt"
```

- `--config` 指向推理 YAML，`--ckpt` 指定预测器权重并覆盖 YAML 中的默认权重。两项均必填。配置路径相对仓库，权重和输出的相对路径从 `$Work` 解析。
- 同一推理结构可复用配置，只需更换权重。已有代码支持的结构均可直接传入新 YAML，无需注册模型。SSL 和 SSL＋aux 需用第二阶段联合训练权重。
- 默认 `--split both`。单独指定 `--split val`、`test` 或 `train` 只评测该划分。用 `--max-samples 16` 检查流程时，每个划分仅取前 16 个起点并重新分组。正式评测去掉该参数。按资源调整 `--batch-size`、`--workers`。
- 命令最后一行 `Completed` 给出本次结果目录。也可用 `--output-dir` 指定一个新目录，已有评测目录不会被覆盖。

| 方法 | 推理配置（相对 configs/） |
|---|---|
| B1 | `evaluate_rgb.yaml` |
| 早期 M1、SSL、SSL＋aux | `evaluate_m1.yaml` |
| M1 β=0.1、局部空间对应监督 | `evaluate_m1_beta01.yaml` |
| RVT-M、RVT-L | `evaluate_m1_rvt_m.yaml`、`evaluate_m1_rvt_l.yaml` |

每个预测模型从同一观测截止点连续预测 4 步，每步 50 ms。上一步预测的 latent 进入下一步 RGB 上下文，历史 Event 特征及其时间戳保持不变。B1 只读 RGB。共享检测头分别读取四步预测。目标 RGB 仅在预测完成后用于计分。

### 单独评测真实帧上界

```bash
CUDA_VISIBLE_DEVICES=0 python -m foresight.evaluate_rollout --upper-bound
```

上界默认使用 `configs/evaluate_rgb.yaml`，可用 `--config` 更换推理配置。`--upper-bound` 与 `--ckpt` 互斥，配置中的预测器权重也会清空。每个起点分别取 +50、+100、+150、+200 ms 的真实 RGB，经冻结 DINOv2 和共享检测头直接检测。四次检测相互独立，不经过预测器。与预测模型共用观测起点、运动分组和检测头。该参照可以看见真实目标帧，单独报告检测指标，不参与因果预测排名。

<a id="multi-gpu"></a>

## 单机多卡评测

直接运行原有命令即可使用全部可见 GPU，无需 `torchrun`。指定 `CUDA_VISIBLE_DEVICES=0,1` 可用两张卡，指定 `CUDA_VISIBLE_DEVICES=0` 可用单卡。`--batch-size` 和 `--workers` 均按卡设置。例如，8 张卡各用 4 个 worker，共启动 32 个数据加载进程。

每个划分先按 `--max-samples` 截取起点，再统一选取高动态和非匀速子集。每张卡独立加载模型，处理连续的一段批次。批次数少于卡数时，只给有数据的卡分配任务。评测程序按原始起点顺序合并预测框和特征统计，再对各组完整样本计算 COCO AP 和按 patch 数加权的特征误差。结果目录和导出命令保持不变。

### 单卡与双卡对照

以下命令用同一权重评测 val 前 17 个起点。每批 2 个起点，共 9 批，最后一批只有 1 个起点。两次运行都应保留全部 17 个起点，两个运动子集各含 4 个起点。

```bash
out="$Work/outputs/rollout/check-$(date +%Y%m%d-%H%M%S)"
for devices in 0 0,1; do
  CUDA_VISIBLE_DEVICES="$devices" python -m foresight.evaluate_rollout \
    --config configs/evaluate_m1_beta01.yaml \
    --ckpt "$Work/outputs/v31_m1_beta01/checkpoints/best.ckpt" \
    --split val --max-samples 17 --batch-size 2 --workers 2 \
    --output-dir "$out/$devices"
done
cmp "$out/0/inventory.json" "$out/0,1/inventory.json"
```

- 逐时距比较 `h1_predictions.json` 到 `h4_predictions.json`。两次的 `sample_id` 和 `target_id` 顺序应相同，`sample_id` 应与 `inventory.json` 中的 `groups.all` 完全一致。
- 比较 `metrics.json` 中各组的样本数、GT 数、AP、AP75、AR100 和全图、前景、背景的 L1 与 cosine。样本数和 GT 数应完全一致。浮点指标有差异时，记录精度、GPU 型号、最大绝对差和对应的时距及子集。
- 对照真实帧上界时，将上例的 `--config` 和 `--ckpt` 两项替换为 `--upper-bound`，使用新输出目录。上界的 `region_totals` 为 `null`，只比较检测指标。也可用 `--max-samples 1` 检查两卡可见时单个起点只出现一次。

## 导出到实验工作台

将 `RUN_DIR` 设为评测结束时打印的结果目录。仅在这一步指定工作台实验名。已有实验沿用原名，新实验可以直接命名。

```bash
RUN_DIR=/absolute/path/to/completed-run
python -m foresight.export_dashboard \
  --input-dir "$RUN_DIR" \
  --experiment-name "261210-v3.1-M1-beta01"
```

上界使用对应的结果目录和实验名 `261201-DINOv2_future_reference`。导出只读取 `metrics.json`，不加载模型或 DSEC 数据。成对结果须包含完整的 val 和 test，且配置名、权重、推理精度、分组比例和样本上限一致。单划分结果导出 12 条。修改实验名后可以重新导出，只替换该目录的 `dashboard-import.json`。

## 样本和指标

`rollout_dataset(config, split)` 支持 train、val、test。它在一次扫描中检查 40 帧历史到第 4 个未来帧的相邻时间间隔均为 50±1 ms，4 个目标帧都须有裁剪后有效的 GT 框。模型只取最后 4 帧历史，所有划分均关闭数据增强。已有单步训练与评测保留各自的清单。共同起点上 +50 ms 的 AP 应与相同起点的单步结果比较。

同一划分内用最后三帧观测中共同出现的轨迹计算两个分数。高动态取最大的末段框中心速度模长，非匀速取最大的相邻两段速度向量差的模长，均为 px/s。没有三帧共同轨迹的起点得零分。两组独立选取前 20%（向上取整，同分按样本 ID），允许重叠。可用 `--top-fraction` 调整。计分时保留所选未来帧内所有目标，分别重算 COCO AP。前景和背景误差按 patch 数加权。

## 结果目录

默认目录为 `$Work/outputs/rollout/<配置文件主名>/<划分>/full-<时间戳>/`。上界使用 `future_reference` 作为目录名。两个划分一起评测时，划分目录为 `both`。小样本评测使用 `smoke-<N>` 代替 `full`。单独评测一个划分时，原始文件与导入文件同级。

```text
full-<时间戳>/
├── dashboard-import.json      # 执行导出命令后生成
├── val/
│   ├── metrics.json
│   ├── inventory.json
│   └── h1_predictions.json … h4_predictions.json
└── test/
    └── 同上
```

导出命令最后一行打印文件路径和记录数。每行保留该划分、时距和子集的所有检测、特征、逐类指标，样本数、GT 数、精度、权重及清单哈希。导出仅含配置及权重文件名，省去服务器绝对路径。四步均值由工作台按子集计算。val 和 test 各自独立统计，不混合求均值。

- 检测指标为 AP、AP50、AP75、APs、APm、APl、AR1、AR10、AR100，逐类保留 AP、AR 和 num_gt。AP/AR 使用 0–1 原始值。
- 特征指标为全图、前景和背景各自的 L1 与 cosine。缺测保留原始 null 或缺省。真实帧上界不含预测器哈希和特征误差。
- 各划分的 `metrics.json` 保留完整元数据和原始指标，可独立复核或导出。`inventory.json` 保存样本清单和分组统计。四份预测缓存保存逐帧框、分数、类别与区域统计，可用 `score_cached` 重新计分。

[内网 Agent 导出提示词](https://event-rgb-experiments.hanzhonghui0816.chatgpt.site/help#export-prompt)适用于 Direct、Rollout 和真实帧上界。导出程序自动读取原始 `mode`。在工作台「导入导出」选择生成的 JSON，保留文件中的任务，预览后应用。
