# M1：SmoothL1 beta=0.1 对照

本实验从 `codex/event-rgb-v31` 的 `5806986` 创建 `codex/m1-beta01`。该基线包含 M1、HDF5 reader cache、独立保存 last checkpoint 和 DDP layout 修复；不需要 teacher、Event SSL 或 F³ 分支。

## 唯一训练改动

`configs/event_no_align_beta01.yaml` 继承 `event_no_align.yaml`，仅将 `optimization.smooth_l1_beta` 从 `1.0` 改为 `0.1`，并使用独立输出目录 `$Work/outputs/v31_m1_beta01`。现有训练实现已经读取此字段，无需修改 loss 或模型代码。

沿用 M1 的四个因果 next-step RGB 特征监督、RVT/FPN、双路 predictor、随机初始化和冻结 DINOv2。`align_weight=0`；不增加 cosine、变化加权、SSL 或 Event aux。默认 40 epochs，predictor lr `1e-4`、Event lr `2e-4`、seed 42、每卡 batch 1、accumulation 1。

正式对照应匹配旧 M1 实际的 GPU 数、每卡 batch、梯度累积、seed、数据划分及训练预算；仓库默认值不代表旧运行实际值。如果旧运行元数据不可用，可在同一 checkout 按同一执行配方重新训练 beta=1 与 beta=0.1 两组。不要为 beta=0.1 单独调整学习率。

## 新训练与恢复

在 Delta 的本分支 checkout 内执行。以下单卡、batch 1 是仓库默认启动示例；复现已有实验时，两组都使用原运行的 GPU 数与每卡 batch。

```bash
export Work=/data3/hzh
CUDA_VISIBLE_DEVICES=2 /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m foresight.train \
  --config configs/event_no_align_beta01.yaml
```

如需重新训练 beta=1 对照，使用同样的执行设置与 `configs/event_no_align.yaml`。已有输出目录会拒绝覆盖；用 `--output-dir` 指定新的目录，并同步修改评测配置的 predictor 路径。

必须从头训练，不加载旧 M1 predictor 权重，也不对旧 beta=1 checkpoint 使用 `--resume`。恢复会读取 checkpoint 保存的完整配方，旧 beta 会覆盖新 YAML；这不构成 beta=0.1 新实验。只有本次 beta=0.1 训练中断后，才从它自己的 checkpoint 恢复：

```bash
CUDA_VISIBLE_DEVICES=2 /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m foresight.train \
  --config configs/event_no_align_beta01.yaml \
  --resume "$Work/outputs/v31_m1_beta01/checkpoints/last.ckpt"
```

恢复沿用保存的 batch，不同时传 `--batch-size`。新训练的实际配置写入 `config_train.yaml`，恢复配置写入 `config_resume.yaml`；检查其中的 `smooth_l1_beta: 0.1`、`align_weight: 0.0` 和实际 batch。

## 训练中验证与独立检测评测

训练默认遍历完整 validation，本实验使用以下两个 checkpoint：

| 文件 | 用途 |
|---|---|
| `best.ckpt` | 四个 next-step 平均 SmoothL1 最低；其数值随 beta 改变 |
| `last.ckpt` | 恢复训练 |

本实验沿用 M1 的 `best.ckpt` 评测方式：训练不加载 detector，按四个 next-step 的 validation prediction loss 选择权重，再用冻结检测头评测该权重的 val/test AP。不同 beta 的 SmoothL1 数值不直接横向比较，但每次训练仍按自己的 validation loss 选取 `best.ckpt`。不评测 `best_foreground.ckpt`，也不要求重新评测旧 M1；已有 M1 主结果继续作为参考。

`evaluate_m1_beta01.yaml` 与 `evaluate_m1_beta01_test.yaml` 分别评测新实验的完整 val/test；`manifest=null`、`max_samples=null`、`subset=all`、`horizon_steps=1`、`event_mode=correct` 均继承基线。复用 M1 已训练的 v3.1 future-detection head，默认位置是 `$Work/outputs/v31_detector/checkpoints/best.ckpt`。它不随 beta 实验重新训练。若实际权重路径不同，在配置中显式修改；不要用 teacher 检测头或短程 smoke 检测头替代正式结果。

```bash
CUDA_VISIBLE_DEVICES=2 /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m foresight.evaluate \
  --config configs/evaluate_m1_beta01.yaml
CUDA_VISIBLE_DEVICES=2 /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m foresight.evaluate \
  --config configs/evaluate_m1_beta01_test.yaml
```

`evaluate_m1.yaml` 与 `evaluate_m1_test.yaml` 仅作为可选的旧 M1 `best.ckpt` 评测入口，不是本次新实验的前置步骤。

`foresight.evaluate` 的 CLI 只接受 `--config` 和 `--output`，split、checkpoint 与 event_mode 从 YAML 读取。不要直接使用默认指向 M2 的 `evaluate_event.yaml`。报告 AP/AP75、前景 L1、全图 L1、cosine 和样本数，确认两组 sample IDs 相同；AP JSON 使用 0–1 刻度。不同 beta 的 SmoothL1 数值不用于跨组判断优劣。需要检查 Event 依赖时，另建继承评测配置，把 `evaluation.event_mode` 改为 `mismatched` 并指定独立输出文件。

## 验证记录

2026-12-09 在 Delta 独立 checkout `/home/hzh/code/event/event_foresight_m1_beta01` 完成以下检查：

- 现有训练、checkpoint、配置及评测相关测试：**80 passed**。
- 解析后对照配置，确认训练设置仅 `optimization.smooth_l1_beta` 与 `output_dir` 不同；四份 val/test 评测配置均已重新验证使用 `best.ckpt`，共享 detector，保持完整样本与单步预测协议。
- GPU 2（RTX 4090）、BF16、batch 1、2 workers，真实 DSEC 上执行 3 个 optimizer steps 与 2 个 validation batches；生成 `best.ckpt`、`best_foreground.ckpt`、`last.ckpt`，随后恢复到第 4 步并再次验证。
- checkpoint 与恢复后的任务均保持 `beta=0.1`、`align_weight=0`；predictor 与 Event 参数组的 optimizer 状态均有非零更新，冻结 DINO 权重与官方初始化逐项相等。首次训练及验证的峰值 allocated 显存为 **4.303 GiB**。

证据目录为 `/data3/hzh/outputs/m1_beta01_validation_20261209/`：`tests.log`、`cuda_verified.log`、`best_checkpoint_config_check.json`，以及 `verified/validation.json`、`verified/validate.py`、`verified/train/`。首次临时验证脚本缺少 multiprocessing main guard，在数据 worker 启动时失败；修正后在独立的 `verified/` 下完成上述验证。

正式 40-epoch 训练尚未启动。Delta 已确认存在 DSEC 与官方 DINOv2 权重，但默认位置下未找到旧 M1 正式训练配置与 v3.1 共享检测头；短程检查没有计算检测 AP。启动时需核对原 M1 的实际训练配方，检测评测时需填写已有 v3.1 检测头的实际路径。
