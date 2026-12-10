# M1 beta=0.1：仅输出残差

分支 `codex/m1-residual` 从 `codex/m1-beta01@6f7e5ea` 创建。本实验保留可学习常量 query，仅增加历史 RGB 特征到最终输出的恒等旁路。历史特征初始化 query 属于独立实验，不在此分支启用。

## 方法与因果边界

对第 `j` 个预测时刻，按它自己的 observation cutoff 选取最近可见 RGB：

```text
a_j = max { i : context_times[i] <= observation_times[j] }
anchor_j = history[:, a_j]
delta_j = output_proj(norm(hidden_j))
prediction_j = anchor_j + delta_j
```

`anchor_j` 是冻结 DINOv2 输出的原始 patch 特征，旁路不经过 `context_proj`，相加后也不再归一化。query 仍从 `query_token` 起步；RGB/Event cross-attention、RoPE、8 层主干及 Event gate 均保持原样。loss 继续计算最终 prediction 与未来 GT 特征之间的 `SmoothL1(beta=0.1)`。

四路并行 next-step 训练的输入为 `[z0,z1,z2,z3]`、目标为 `[z1,z2,z3,z4]`，对应 anchor 分别是 `[z0,z1,z2,z3]`，不能统一使用最后一帧。索引按每个 cutoff 独立计算，支持不规则时间和非单调的 query/cutoff 顺序；没有可见 RGB 时拒绝预测。外部时间准备与校验仍由 `foresight.timing` 负责。

单步预测使用截止时刻的最近 RGB；多步 rollout 从第二步起使用上一步预测作为最近 context，Event 输入保持最初观察窗口。不会读取未来真实 RGB 或 Event。

残差 head 的 weight/bias 初始化为零，因此新模型的预测严格等于对应 anchor，起点是 persistence。第一次 backward 时，非零梯度只到达输出 head，主干与 Event 分支保持连接但梯度为零；head 更新后，后续 backward 可以训练主干、Event attention 和 gate。AdamW 的 weight decay 仍可能改变零梯度参数，因此“零梯度”不等于“参数完全不更新”。默认 `output_mode: absolute` 保持旧初始化不变。

## 配置与 checkpoint

`configs/event_no_align_beta01_residual.yaml` 继承 `event_no_align_beta01.yaml`，只增加 `model.predictor.output_mode: residual` 和独立输出目录 `$Work/outputs/v31_m1_beta01_residual`。沿用 `align_weight=0`、冻结 DINOv2、40 epochs、predictor lr `1e-4`、Event lr `2e-4`、seed 42；默认每卡 batch 1、accumulation 1。实际 GPU 数、每卡 batch、梯度累积、样本集合和训练预算应与用于对照的 M1 beta=0.1 运行一致。

本实验从头训练，不加载原 M1 的 absolute predictor，也不以它的 checkpoint 恢复。两种模型参数形状相同，但权重含义不同；residual checkpoint 的 architecture 带 `output_mode: residual`，显式 predictor 权重加载会拒绝跨模式使用。旧 absolute checkpoint 的 architecture 格式保持原样，默认模型继续兼容。

`--resume` 会沿用 checkpoint 保存的训练配方，因此只恢复本分支本次实验的 `last.ckpt`；不要把旧 absolute checkpoint 传给 `--resume` 来创建残差实验。

## Delta 训练与验证

仅在 Delta 的本分支 checkout 执行。以下是仓库默认单卡、每卡 batch 1 示例；正式实验替换为与 M1 beta=0.1 相同的 GPU 分配与每卡 batch。训练入口自动使用所有可见 GPU，不需要额外 `torchrun`。

```bash
export Work=/data3/hzh
CUDA_VISIBLE_DEVICES=2 /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m foresight.train \
  --config configs/event_no_align_beta01_residual.yaml
```

中断后恢复：

```bash
CUDA_VISIBLE_DEVICES=2 /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m foresight.train \
  --config configs/event_no_align_beta01_residual.yaml \
  --resume "$Work/outputs/v31_m1_beta01_residual/checkpoints/last.ckpt"
```

新训练可以通过 `--batch-size` 覆盖每卡 batch，恢复时沿用保存的 batch。已有输出目录拒绝覆盖；新运行可用 `--output-dir` 指定独立目录，并同步调整评测配置中的 predictor checkpoint。实际配方保存在 `config_train.yaml` 或 `config_resume.yaml`，应确认 `output_mode: residual`、`smooth_l1_beta: 0.1` 和 `align_weight: 0.0`。

训练不加载 detector，沿用四个 next-step 的平均 validation prediction loss 选择 `best.ckpt`，再以现有共享冻结检测头评测完整 val/test。只评测 `best.ckpt`，不要求评测 `best_foreground.ckpt` 或重评旧 M1。两份配置使用单步预测、`event_mode: correct`、全量样本；若共享检测头实际路径不同，修改 YAML 中的 `detector_checkpoint`。

```bash
CUDA_VISIBLE_DEVICES=2 /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m foresight.evaluate \
  --config configs/evaluate_m1_beta01_residual.yaml
CUDA_VISIBLE_DEVICES=2 /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m foresight.evaluate \
  --config configs/evaluate_m1_beta01_residual_test.yaml
```

比较 M1 beta=0.1 的 AP、AP75、APs、前景/全图 L1、cosine 及样本清单。AP JSON 为 0–1 刻度。残差降低学习恒等映射的负担，但是否改善定位与动态区域需要实验结果判断。

## 实现检查

新增 `tests/test_residual_predictor.py` 覆盖各 target 的零残差恒等、非单调 cutoff、无 anchor 拒绝、非零 head 的 RGB/Event 因果性、rollout 使用前一步预测、head 更新后主干/Event 梯度、absolute/residual checkpoint 语义隔离及训练/评测配置。Delta 上的定向检查命令：

```bash
CUDA_VISIBLE_DEVICES= /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m pytest -q \
  tests/test_residual_predictor.py tests/test_dino_world.py \
  tests/test_v31_training.py tests/test_training.py tests/test_interfaces.py
```

2026-12-10 在 Delta 独立源码目录 `/home/hzh/code/event/m1-ablations-20261210-NOZvK8/residual` 验证：

- 全套测试 **232 passed**，包含新增残差测试与原有训练、恢复、评测功能。
- RTX 4090 GPU 3、BF16、batch 1、2 workers、activation checkpointing 开启，真实 DSEC 上完成 3 个 optimizer steps 与 2 个 validation batches，再从 `last.ckpt` 恢复到第 4 步并验证。
- predictor 与 Event 两个 optimizer 参数组均有非零更新，确认零 head 初始化没有阻断后续 Event 学习；冻结 DINO 权重与官方初始化逐项一致。保存及恢复后的配置、architecture 保持 `output_mode=residual`、beta=0.1、align_weight=0。
- 配置解析确认相对 M1 beta=0.1 只有 `model.predictor.output_mode` 和 `output_dir` 改变，val/test 均引用本实验的 `best.ckpt`。

日志与验证脚本在隔离源码目录的父目录；训练、checkpoint 和 `validation.json` 在 `/data3/hzh/outputs/m1_ablations_validation_20261210_NOZvK8/residual/`。这些是短程功能检查，不是正式实验结果；正式训练与检测 AP 尚未运行。本地主机仅编辑和静态检查。
