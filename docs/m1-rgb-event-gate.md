# M1：RGB 条件 Event 通道门控

`codex/m1-rgb-event-gate` 从 `codex/m1-beta01` 创建。在 RVT 产出历史 Event 特征后，用已观测的冻结 RGB 特征逐 patch、逐通道调制 Event 特征，再送入原来的 8 层双路 predictor。输出仍为 32×64×768 的未来 DINOv2 特征，复用已有 v3.1 共享冻结检测头。

## 方法与因果边界

每个历史时刻的 RGB 特征为 `z`，RVT/FPN 特征为 `e`，形状均为 `[B,T,2048,768]`。共享的小型 MLP 只沿通道维计算：

```text
g = tanh(Linear(128,768)(GELU(Linear(768,128)(LayerNorm(z)))))
event_context = e * (1 + g)
```

最后一个 Linear 的 weight、bias 均初始化为 0，初始 `event_context=e`。DINOv2 保持冻结；RVT、门控和 predictor 从头联合训练。门控参数属于 predictor 参数组，学习率为 `1e-4`，RVT 使用 `2e-4`。不添加加性 RGB 分支，也不添加 alignment、SSL 或辅助损失；query 初始化、输出形式与原 beta=0.1 基线相同。

当前数据使用 4 帧、50 ms 间隔的 RGB 历史，每个 Event 输入窗口为对应 RGB 时刻之前的 `[t-50 ms,t)`。RVT 带有从较早窗口递推的状态；调制发生在 RVT/FPN 输出之后，不修改其内部状态。每个 Event token 只使用时间不晚于该窗口结束时刻的最近 RGB 特征，四个并行 next-step target 仍各自遵守原有观测截止。该规则记为 `latest-visible-rgb-or-identity`：若某个 Event 时刻没有可见 RGB anchor，则保留原 Event 特征。门控只支持与 RGB 相同的空间网格。

多步 rollout 在循环开始前，使用原始观测 RGB 对 Event context 调制一次，后续固定复用；生成的 RGB latent 不参与重新调制。底层的 anchor 选择支持不同输入时间，但本配置仍是现有 20 Hz DSEC 协议，尚未实现 5 Hz RGB 数据采样或旧 anchor 的空间运动补偿。

Event cross-attention 在投影 K/V 前仍执行 LayerNorm，所以这里主要改变 Event 的通道组成，不能仅凭门控幅度认定整块背景事件已被抑制。纯乘法保证零特征仍为零；零事件输入经过带偏置和状态的 RVT 后未必产生零特征，是否仍依赖正确 Event 需要干预评测。

## 配置

| 配置 | 用途 | 每卡 batch / workers | 输出目录 |
|---|---|---|---|
| `event_no_align_rgb_gate.yaml` | 门控实验基础配置 | 1 / 4 | `$Work/outputs/v31_m1_rgb_event_gate` |
| `event_no_align_rgb_gate_8gpu.yaml` | 门控实验 8 GPU 配方 | 8 / 16 | 同上 |
| `event_no_align_beta01_8gpu.yaml` | 同执行配方的无门控对照 | 8 / 16 | `$Work/outputs/v31_m1_beta01` |

门控的基础与 8 GPU 配置对应同一候选的不同执行配方，选择一份启动。基础配置继承 `event_no_align_beta01.yaml`，新增字段只有：

```yaml
model:
  predictor:
    event_conditioning: rgb_gate
    event_conditioning_dim: 128
```

8 GPU 配置另将 `data.batch_size=8`、`data.num_workers=16`；GPU 数由 `CUDA_VISIBLE_DEVICES` 决定。梯度累积为 1，因此 8 卡的全局 batch 为 64，训练 loader 合计 128 个 workers；`persistent_workers=true`、`prefetch_factor=1` 沿用基线。实际显存、主机内存和数据吞吐取决于服务器，尚不能用配置值代替测量。

其余协议保持 M1 beta=0.1：40 epochs、seed 42、BF16、四个因果 next-step 的全图 SmoothL1、`smooth_l1_beta=0.1`、`align_weight=0`、原学习率与调度、相同数据划分。8 GPU 对照配置与门控配置只在门控选项和输出目录上不同，不额外按全局 batch 缩放学习率。

## 服务器路径与训练

在目标服务器激活项目环境，进入本分支 checkout，设置该服务器自己的绝对路径：

```bash
export Work=/absolute/path/to/work
python3 -m pip install -e '.[event,test]'
```

默认目录如下；若实际目录布局不同，修改 YAML 的对应字段，不需要沿用任何 Delta 路径。

| 内容 | 默认路径 | 配置字段 |
|---|---|---|
| DSEC detection 数据和原始事件 | `$Work/DSEC` | `data.root` |
| 官方冻结 DINOv2 权重 | `$Work/models/dino_world/dinov2_vitb14_reg4_pretrain.pth` | `model.encoder_checkpoint` |
| 已训练的共享 v3.1 检测头 | `$Work/outputs/v31_detector/checkpoints/best.ckpt` | 评测配置的 `model.detector_checkpoint` |
| 门控 predictor 产物 | `$Work/outputs/v31_m1_rgb_event_gate` | 训练配置的 `output_dir` |

数据坐标与目录要求见 [v3.1 输入协议](v31.md#输入数据与时间边界)。训练不加载检测头，也不加载已有 M1/B1 predictor；`predictor_checkpoint`、`rgb_checkpoint`、`detector_checkpoint` 均为 `null`。基础训练命令：

```bash
CUDA_VISIBLE_DEVICES=0 python3 -m foresight.train \
  --config configs/event_no_align_rgb_gate.yaml
```

8 GPU 正式配方：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m foresight.train \
  --config configs/event_no_align_rgb_gate_8gpu.yaml
```

入口自动使用全部可见 GPU 并创建 Lightning DDP 进程。无门控对照使用同一组 GPU 和以下配置：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m foresight.train \
  --config configs/event_no_align_beta01_8gpu.yaml
```

若已有运行占用了对应输出目录，通过 `--output-dir "$Work/outputs/新的运行目录"` 启动独立运行，并同步修改评测配置中的 `model.predictor_checkpoint`。实际训练配置保存为运行目录中的 `config_train.yaml`。

## 恢复训练与权重选择

只从本门控实验自己的 `last.ckpt` 恢复。使用与原运行相同的 GPU 数、每卡 batch 和梯度累积；恢复会从 checkpoint 读取模型结构与训练配方，不同时传 `--batch-size`。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m foresight.train \
  --config configs/event_no_align_rgb_gate_8gpu.yaml \
  --resume "$Work/outputs/v31_m1_rgb_event_gate/checkpoints/last.ckpt"
```

若原运行采用基础配置，恢复时改用相同基础配置与原 GPU 数。跨服务器恢复时在当前 YAML 中更新数据、DINO 权重路径，`--resume` 指向迁移后的 checkpoint；可用 `--output-dir` 指定恢复产物位置。完整恢复会保留 checkpoint 内的门控参数、optimizer 状态与 batch 配方，当前 YAML 只更新允许迁移的路径和运行选项。恢复配置保存为 `config_resume.yaml`。

`best.ckpt` 沿用基线规则，按完整 validation 上四个 next-step 的平均预测损失选择；`last.ckpt` 用于恢复。独立 AP 评测统一使用 `best.ckpt`，不切换到 `best_foreground.ckpt`。给旧 M1 checkpoint 加上新 YAML 再执行 `--resume` 会恢复旧配方，不能作为本门控实验的初始化。

## val/test 与 Event 干预评测

所有评测配置使用门控实验的 `best.ckpt` 和同一个已有 v3.1 共享检测头。基础配置已写入 predictor 路径；实际检测头位置不同，只需修改 `configs/evaluate_m1_rgb_gate.yaml`，其余评测配置继承这一设置。评测保持完整 split、`manifest=null`、`max_samples=null`、`subset=all`、单步 50 ms 预测；默认评测 batch 1、4 workers，与训练的 8 GPU 数据加载配方独立。

先运行正确 Event 的完整 val/test：

```bash
CUDA_VISIBLE_DEVICES=0 python3 -m foresight.evaluate \
  --config configs/evaluate_m1_rgb_gate.yaml
CUDA_VISIBLE_DEVICES=0 python3 -m foresight.evaluate \
  --config configs/evaluate_m1_rgb_gate_test.yaml
```

干预仅改变送入同一 checkpoint 的 Event 输入，保持接收样本自身 RGB 和样本集合。val/test 各有三个独立配置：

```bash
for mode in mismatched zero off; do
  CUDA_VISIBLE_DEVICES=0 python3 -m foresight.evaluate \
    --config "configs/evaluate_m1_rgb_gate_${mode}.yaml"
done

for mode in mismatched zero off; do
  CUDA_VISIBLE_DEVICES=0 python3 -m foresight.evaluate \
    --config "configs/evaluate_m1_rgb_gate_test_${mode}.yaml"
done
```

| `event_mode` | 干预 | 主要比较 |
|---|---|---|
| `correct` | 本样本原始历史事件 | 门控实验与匹配配方的 M1 beta=0.1 基线 |
| `mismatched` | 换为其他序列的历史事件，RGB 保持不变 | 是否使用与当前场景对应的 Event |
| `zero` | 输入全零 Event voxel，仍运行 RVT、门控与融合 | 零输入下的网络响应 |
| `"off"` | 跳过 Event 编码、门控和 Event attention | 同一已训练模型移除 Event 分支后的变化 |

输出分别命名为 `$Work/outputs/v31_m1_rgb_event_gate_{val,test}.json` 与带 `_mismatched`、`_zero`、`_off` 后缀的文件，每份同时生成对应 `_predictions.json`。CLI 只接受 `--config`、`--output`，split 和 event mode 从 YAML 读取；可用 `--output` 改变单次结果位置。

报告 AP/AP75、前景与全图 latent L1/cosine、样本数和 sample IDs。AP 使用 0–1 刻度。先在 validation 上比较同配方基线与门控的 `correct` 结果，再结合干预判断增益是否依赖正确 Event；`off` 是同一训练模型的消融，不等同于独立训练的 B1。门控是否改善预测与检测，以正式匹配预算训练及完整评测结果为准。

## 验证记录

2026-12-11 在 Delta 的独立源码目录 `/home/hzh/code/event/m1-rgb-event-gate-20261211-UlQ3jE` 完成验证。本机只编辑、阅读和执行 Git 操作，没有运行项目代码或测试。

- 全部测试 **245 passed**，包括恒等初始化、非零门控下各 next-step 的因果截止、两步梯度传播、异步 anchor、无 anchor 恒等、rollout memory 固定、Event-off、优化器分组、严格 checkpoint 加载及训练/评测配置对照。
- 使用 `vjepa2-312` 环境，PyTorch `2.14.1+cu130`、Lightning `2.6.6`；GPU 1/5（RTX 4090），双卡 DDP、BF16、每卡 batch 1、每卡 2 workers。真实 DSEC 训练 3 个 optimizer steps，每卡验证 2 batches，保存 checkpoint 后恢复到第 4 步并再次验证。
- 恢复后保持 `rgb_gate`、瓶颈 128、原 anchor 规则、beta=0.1 与 align=0。门控新增 **199,040** 个参数，末层 weight/bias 均已产生非零更新；两个 optimizer 参数组均有更新，所有保存的参数 step 为 4。冻结 DINO 权重与官方初始化逐项相等。
- 正式 40-epoch 训练、8 GPU batch 8 的资源测量及完整检测 AP 评测未运行。本次验证确认训练与恢复可用，不代表预测收益。

源码目录保留 `tests.log`、`smoke.log`、`resume.log`、`smoke.yaml`、`resume.yaml` 与 `verify_smoke.py`。训练产物和检查结果位于 `/data3/hzh/outputs/m1_rgb_event_gate_validation_20261211_UlQ3jE/`，其中 `validation.json` 记录上述 checkpoint 检查，`train/` 保存短程配置和权重。
