# 未来 Event 自监督与 M1 联合训练

实现分支 `codex/event-future-ssl`，基于 `codex/event-rgb-v31@403ad5c`，包含 HDF5 Dataset 缓存优化。保留 v3.1 的 RVT-S、FPN、768 维接口和双路 Cross-Attention，在 RVT 输出上增加训练用的未来 Event decoder。新配置均关闭 M2 的历史 RGB alignment。

实现日期：2026-12-03。仅做静态审查和 diff 检查，未执行 Python、测试、训练或 GPU 验证。下面的超参数是实验起点，尚无收敛或 AP 结果。

## 训练路径

可以先直接运行 M1＋Event 辅助监督，比较新增目标的效果。Event-only 预训练是另一个入口，完成后再分别比较微调时是否保留 Event loss。

| Event 初始化 | 微调目标 | 配置 | 输出目录，位于 `$Work/outputs/` |
| --- | --- | --- | --- |
| 随机 | RGB future | `event_no_align.yaml`，原 M1 | `v31_m1` |
| 随机 | RGB future + Event future | `event_future_aux.yaml` | `v31_event_future_aux` |
| SSL 预训练 | RGB future | `event_ssl_finetune.yaml` | `v31_event_ssl_finetune` |
| SSL 预训练 | RGB future + Event future | `event_ssl_finetune_aux.yaml` | `v31_event_ssl_finetune_aux` |

四组 predictor 均从头训练，DINOv2 始终冻结。SSL 初始化只迁移 RVT、FPN 和输出投影；保留 Event 辅助监督的配置还迁移 decoder。所有 RVT 参数继续更新，不需要 B1 或 detector checkpoint。四组微调沿用 M1 的样本清单、40 epochs、学习率和选点方式；预训练的额外成本单独记录。

在仓库目录设置本机数据根路径。以下 GPU 卡号为示例：

```bash
export Work=/data3/hzh

# 随机初始化，直接联合训练 RGB + Event future loss
CUDA_VISIBLE_DEVICES=0 python -m foresight.train \
  --config configs/event_future_aux.yaml --batch-size 1

# 独立的 Event-only 预训练
CUDA_VISIBLE_DEVICES=0 python -m foresight.train \
  --config configs/event_ssl_pretrain.yaml --batch-size 1

# 预训练完成后，初始化 RVT，只用 RGB future loss
CUDA_VISIBLE_DEVICES=0 python -m foresight.train \
  --config configs/event_ssl_finetune.yaml --batch-size 1

# 或初始化 RVT + decoder，继续使用两种 future loss
CUDA_VISIBLE_DEVICES=0 python -m foresight.train \
  --config configs/event_ssl_finetune_aux.yaml --batch-size 1
```

`event_ssl_pretrain.yaml` 默认 20 epochs，预训练最优权重保存为 `$Work/outputs/v31_event_ssl_pretrain/checkpoints/best.ckpt`。后两个配置的 `model.event_checkpoint` 已指向此文件；使用其他输出目录时相应修改这一字段。预训练数据只有固定 train 序列参与参数更新，val 序列用于选点，test 不参与。

每卡 batch 可用 `--batch-size` 修改，实际配置写入 `config_train.yaml`；学习率不自动缩放。`data.num_workers` 默认 4，通过 YAML 调整。`accumulation_steps` 默认为 1。

恢复训练使用同阶段配置和完整 checkpoint，沿用保存的 batch、optimizer 与 scheduler：

```bash
CUDA_VISIBLE_DEVICES=0 python -m foresight.train \
  --config configs/event_ssl_finetune_aux.yaml \
  --resume "$Work/outputs/v31_event_ssl_finetune_aux/checkpoints/last.ckpt"
```

恢复时不传 `--batch-size`，也不再读取 `model.event_checkpoint`。联合训练仍需本机 DINOv2 文件供模型构造；Event-only 预训练和恢复均不需要 DINOv2 权重。

## 模型与监督边界

```mermaid
flowchart LR
  X[历史 Event 窗口] --> G[RVT + FPN + 投影]
  G --> H[因果 Event tokens]
  H --> P[双路 Cross-Attention predictor]
  R[历史 RGB] --> F[冻结 DINOv2]
  F --> P
  P --> Z[预测未来 DINO 特征]
  Z --> LR[RGB SmoothL1]
  RF[真实未来 RGB] --> FT[冻结 DINOv2 target]
  FT --> LR
  H --> D[逐时间独立的空间 decoder]
  D --> E[未来 Event occupancy logits]
  E --> LE[balanced focal loss]
  EF[未来原始 Events] --> Y[分 bin、分极性 occupancy target]
  Y --> LE
```

Event-only 预训练只构造 `RVT + decoder`。联合训练将同一份 RVT 输出同时交给 predictor 和 decoder，Event 辅助梯度直接回到 RVT，不经过融合 gate。RGB loss 更新 predictor、融合模块和 RVT；Event loss 更新 RVT 和 decoder。decoder 不接收 RGB 或融合后的 query。

默认 RVT 输入为 `[B,4,20,512,1024]`，输出为 `[B,4,2048,768]`。decoder 对每个时间步独立执行：

```text
32×64×768 tokens
  → 1×1 Conv，128 通道 + GELU
  → 上采样到 64×128，3×3 Conv，64 通道 + GELU
  → 上采样到 128×256，3×3 Conv，32 通道 + GELU
  → 1×1 Conv，20 个 logits 通道
  → [B,4,10,2,128,256]
```

时间步只并入卷积的 batch 轴，decoder 不混合时间，也不使用 BatchNorm。RVT 状态从每个 clip 的零状态开始，按历史顺序递推。因此第 `i` 个输出只依赖截至 `t_i` 的 Event。

每个截止时刻 `t_i` 的输入窗口是 `[t_i−50 ms,t_i)`，对应标签为 `[t_i,t_i+50 ms)`。四个 teacher-forcing 输出分别监督自己的下一窗口；前三个标签可以与较晚的历史输入窗口复用原始数据，但不会进入较早输出的计算。

未来标签直接按原始事件的像素中心映射到 `128×256` 网格，50 ms 均分为 10 个 5 ms bin，每个 bin 保留负、正两种极性。有至少一个事件的格子置 1，否则为 0。标签顺序为 `[time,bin,polarity,height,width]`，极性 0 为负，1 为正。它不经过 `log1p` 或双线性插值。历史输入仍使用原来的负极性 10 bins、正极性 10 bins 通道布局。

历史输入、未来标签和 RGB 共享水平翻转。未来 Event 不进入历史编码、递归状态、K/V 或输入归一化。

## Loss 的计算

RGB 目标保持原 M1 的四步右移监督。设冻结 DINO 特征为 `z_0,…,z_4`，输入是前四帧，各截止时间预测对应下一帧：

```text
target = [z_1,z_2,z_3,z_4]
L_rgb = mean(SmoothL1(predicted_features, target, beta=1))
```

均值覆盖 batch、时间、patch 和特征维度。DINO target 停止梯度，检测框不参与训练 loss。

Event loss 在每个样本、每个预测时间内分别计算。令 `p=sigmoid(logit)`、`y∈{0,1}`、`gamma=2`，正负类为所有 bin、极性和空间格子的集合：

```text
positive = sum[-y * (1-p)^gamma * log(p)] / max(num_positive, 1)
negative = sum[-(1-y) * p^gamma * log(1-p)] / max(num_negative, 1)
loss_bt = (positive + negative) / number_of_present_classes
L_event = mean(loss_bt over batch and time)
```

正负类都存在时各占一半；整个窗口无事件时，只使用负类均值。实现用 FP32 `binary_cross_entropy_with_logits` 计算稳定的 focal 项，不直接对 sigmoid 取 log。类别计数和归一化都在张量中完成。

两阶段目标分别为：

```text
Event-only 预训练：L = L_event
联合训练：       L = L_rgb + event_future_weight * L_event
```

联合配置以 `event_future_weight: 0.1` 起步。该系数需要结合两项 loss、Event 指标和下游 AP 验证，不能沿用 M2 alignment 的有效性判断。预训练后的 RGB-only 对照将其设为 0，既不构造 decoder，也不读取未来 Event 标签。

## 数据、日志与 checkpoint

预训练需要各序列的 `events/left/events.h5` 和 `images/timestamps.txt`，不读取 RGB 图片或 `tracks.npy`。它使用固定 split 内全部满足连续性与 Event 覆盖条件的 clip；模型仍只看四段历史。RGB+Event 联合训练保留原有的 40 帧 inventory 条件和目标帧标注筛选，样本 ID 不变，数据依赖与原 M1 一致。

时间戳相邻间隔偏离 50 ms 超过 1 ms 的片段被视为断点。联合训练所需的未来 Event 超出录制范围会报错，不会通过删除样本改变对照；预训练在建立自身清单时过滤覆盖不足片段。覆盖完整但事件数为零的窗口是有效样本。

TensorBoard 的 `monitor/` 保留 RGB prediction、total 和新增 Event future loss；Event activity、正负 focal、正负预测分数、precision、recall、IoU 放在 `details/event/`。step 曲线记录主 GPU 的本地值，epoch 统计汇总所有 GPU。完整 CSV 和 `validation_history.jsonl` 保留这些指标。Event 指标按样本与时间平均，阈值为 0.5，未定义的 `0/0` 比率记为 0；balanced focal 下的 sigmoid 分数不作为校准概率。

预训练按 `val_event_future_loss` 保存 `best.ckpt`。联合训练仍按 `val_feature_loss` 保存 `best.ckpt`、按 `val_foreground_l1` 保存 `best_foreground.ckpt`；若显式配置共享检测头，沿用原 AP 选点规则。`last.ckpt` 每个 epoch 独立更新。

辅助 decoder 保存在训练 checkpoint 中。原评测入口只加载 forecaster 的 predictor 与 Event encoder，所以不会构建 decoder，也不会读取未来 Event 标签。评测新模型时，在 `configs/evaluate_event.yaml` 中把 `model.predictor_checkpoint` 和结果输出路径改为本次运行，继续使用同一个冻结 detector 和 val/test 清单。

## 代码入口

| 文件 | 内容 |
| --- | --- |
| `foresight/data/events.py` | 原始事件分桶、occupancy 标签、历史与目标窗口复用 |
| `foresight/data/event_ssl.py` | 不依赖 RGB/标注的预训练清单与加载 |
| `foresight/models/event_decoder.py` | 逐时间独立的空间 decoder |
| `foresight/training/losses.py` | 正负类平衡 focal 与 Event 指标 |
| `foresight/training/event_ssl.py` | Event-only 训练与验证 |
| `foresight/training/predictor.py` | M1＋Event 辅助监督 |
| `foresight/models/checkpoints.py` | SSL encoder/decoder 初始化 |

尚需在训练服务器验证真实 batch 前后向、SSL checkpoint 初始化与恢复、DDP 和吞吐。实验判断以匹配选点的 future detection 为准，同时比较 future Event 指标与零输出、历史持久化基线，并记录 Event 错配/关闭的配对结果。
