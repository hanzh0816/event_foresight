# M1 beta=0.1：历史特征初始化 query

分支 `codex/m1-history-query` 从 `codex/m1-beta01@6f7e5ea` 创建。本实验单独改变未来 query 的初始内容，保持绝对特征输出；输出残差在独立分支 `codex/m1-residual` 中实验。

## 方法与因果边界

原 M1 为每个未来 patch 使用相同的可学习 `query_token`。新增 `model.predictor.query_init: history` 后，query 从同一位置最近可见 RGB 特征开始：

\[
a_j=\max\{i:t_i\leq o_j\},\qquad
q_j^{(0)}=z_{a_j}+e_{\rm query},\qquad
\hat z_j=W_{\rm out}\operatorname{LN}(h_j).
\]

其中 `o_j` 是每个 query 的 observation cutoff。初始化使用原始冻结 DINO patch 特征，不经过 RGB KV 的 `context_proj`。当前 M1 的 feature/hidden dimension 都是 768，无新增投影或参数；只有自定义两者不等的模型才添加 query 分支线性映射。原有 query token 保留为可学习偏置。RGB/Event cross-attention、空间 self-attention 和输出 head 保持不变，query 的 RoPE 继续使用未来目标时刻。

四路 next-step 训练输入 `[z0,z1,z2,z3]`，目标为 `[z1,z2,z3,z4]`，对应 query anchor 必须分别为 `[z0,z1,z2,z3]`。实现按每个 cutoff 的 `searchsorted(right=True)-1` 选择 anchor，支持非单调 cutoff；统一使用 `history[:, -1]` 会向较早 query 泄露未来 RGB。没有可见历史时拒绝预测，避免负索引落到最后一帧。时间检查仍按项目的外部 `ForecastTiming` 约定执行。

单步预测使用截止时刻之前或等于截止时刻的最近 RGB。多步 rollout 第一步使用真实历史，后续 query 使用上一步预测反馈到 context 的特征；不会读取未来 RGB，Event context 继续固定为最初观测到的窗口。

本实验检验内容初始化能否改善预测。最终输出仍是绝对特征：没有 `anchor + prediction` 旁路，也不保证静止区域原样继承。不要将此分支的结果解释成输出残差的效果。

## 配置与从头训练

`configs/event_no_align_beta01_history_query.yaml` 继承已有 beta=0.1 配方，仅增加 `query_init: history` 和独立输出目录 `$Work/outputs/v31_m1_beta01_history_query`。保持 `smooth_l1_beta=0.1`、`align_weight=0`、冻结 DINO、随机 predictor/RVT 初始化及四路 next-step 监督，不加载 M1 predictor 权重，不增加 cosine、变化加权或额外监督。

默认每卡 batch 1、梯度累积 1、40 epochs、seed 42、predictor lr `1e-4`、Event lr `2e-4`。正式对照沿用已完成 M1 beta=0.1 运行的 GPU 数、每卡 batch、累积、seed、划分和训练预算；以下单卡命令仅演示仓库默认启动。在 Delta 的本分支 checkout 内执行：

```bash
export Work=/data3/hzh
CUDA_VISIBLE_DEVICES=2 /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m foresight.train \
  --config configs/event_no_align_beta01_history_query.yaml
```

新运行写入 `config_train.yaml`；核对其中 `model.predictor.query_init: history`、beta、batch 和预算。需要相同的多 GPU 配方时，设置相同 `CUDA_VISIBLE_DEVICES`，通过 `--batch-size` 或派生 YAML 设置每卡 batch，两个分支及对照保持一致。输出目录已存在时用 `--output-dir` 指向新目录，并同步调整评测权重路径。

只有本实验自己的训练中断后才恢复：

```bash
CUDA_VISIBLE_DEVICES=2 /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m foresight.train \
  --config configs/event_no_align_beta01_history_query.yaml \
  --resume "$Work/outputs/v31_m1_beta01_history_query/checkpoints/last.ckpt"
```

`--resume` 恢复 checkpoint 的完整配方，不能通过新的 YAML 将旧 M1 切换为 history query；恢复时不同时传 `--batch-size`。checkpoint architecture 仅在 history 模式记录 `query_init: history`，默认 learned 模式保留原 architecture 和参数键，因此旧 M1 仍能正常加载。正常 predictor 加载会检查 architecture，拒绝在 learned/history 两种语义之间混用 checkpoint，即使当前两者的参数形状完全相同。

## 验证与检测评测

训练默认不加载检测头，按四路平均 validation SmoothL1 选择 `best.ckpt`。正式 val/test 均使用该文件，复用已有 v3.1 共享检测头；不要求评测 `best_foreground.ckpt`。评测配置使用完整 val/test、单步 50 ms、正确 Event、相同样本协议：

```bash
CUDA_VISIBLE_DEVICES=2 /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m foresight.evaluate \
  --config configs/evaluate_m1_beta01_history_query.yaml
CUDA_VISIBLE_DEVICES=2 /home/hzh/anaconda3/envs/vjepa2-312/bin/python -m foresight.evaluate \
  --config configs/evaluate_m1_beta01_history_query_test.yaml
```

默认共享头为 `$Work/outputs/v31_detector/checkpoints/best.ckpt`。若实际位置不同，在两组评测配方中指向同一正式共享头。分别写入 `$Work/outputs/v31_m1_beta01_history_query_val.json` 和 `_test.json`。与原 M1 beta=0.1 比较 AP、AP75、APs、全图/前景 L1 和 cosine，保留 sample IDs 与样本数；AP JSON 使用 0–1 刻度。

## 实现检查

针对性测试位于 `tests/test_history_query.py`，并扩展 `tests/test_dino_world.py` 的现有检查，覆盖：首个 block 的实际 query 输入、非单调截止时刻、缺失 anchor 拒绝、四路 RGB/Event 因果梯度、未来 query 时间编码、rollout 使用预测反馈、activation checkpointing 与 BF16、forecaster 配置透传、旧默认参数契约和不同 query 模式的 checkpoint 拒绝，以及训练/评测配置差异。

2026-12-10 在 Delta 独立源码目录 `/home/hzh/code/event/m1-ablations-20261210-NOZvK8/history_query` 验证：

- 全套测试 **242 passed**，包含上述新增模式与原有训练、恢复、评测功能。
- RTX 4090 GPU 2、BF16、batch 1、2 workers、activation checkpointing 开启，真实 DSEC 上完成 3 个 optimizer steps 与 2 个 validation batches，再从 `last.ckpt` 恢复到第 4 步并验证。
- predictor 与 Event 两个 optimizer 参数组均有非零更新；冻结 DINO 权重与官方初始化逐项一致。保存及恢复后的配置、architecture 均保持 `query_init=history`、beta=0.1、align_weight=0。
- 配置解析确认相对 M1 beta=0.1 只有 `model.predictor.query_init` 和 `output_dir` 改变，val/test 均引用本实验的 `best.ckpt`。

日志与验证脚本在隔离源码目录的父目录；训练、checkpoint 和 `validation.json` 在 `/data3/hzh/outputs/m1_ablations_validation_20261210_NOZvK8/history_query/`。这些是短程功能检查，不是正式实验结果；正式训练与检测 AP 尚未运行。本地主机仅编辑和静态检查。
