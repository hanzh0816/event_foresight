# 未来 Event 自监督与 M1 联合训练

实现分支 `codex/event-future-ssl`，基于 `codex/event-rgb-v31@403ad5c`，包含 HDF5 Dataset 缓存优化。保留 v3.1 的 RVT-S、FPN、768 维接口和双路 Cross-Attention，在 RVT 输出上增加训练用的未来 Event decoder。新配置均关闭 M2 的历史 RGB alignment。

2026-12-04 的真实 DSEC 短程训练、两卡 DDP、权重迁移和恢复验证仅覆盖原有单窗口方法，记录见文末。

## Multi-horizon Event SSL

### P0 交叉评分与训练预算

目标是检查四窗模型能否区分未来不同时间段，并核对原单窗口与四窗口预训练的有效批量、训练起点数和优化步数。只使用 `codex/event-future-ssl` 分支。本实验不需要训练或运行下游模型。

#### 内网 Agent 执行提示词

```text
请在 event_foresight 的 codex/event-future-ssl 分支更新代码，按 docs/event-ssl.md
的 P0 小节执行单元测试并生成四窗交叉评分报告。先读已有验证记录。
若没有最佳轮矩阵，先搜索实际训练目录，仍缺失时只用四窗预训练的 best.ckpt
重算一次完整 val。不要执行文档其他训练命令，不改动原训练目录或上传工作台。
请直接粘贴代码版本、测试结果和完整 ssl.md，注明矩阵的来源。缺项写 NA 和原因。
```

#### 读取已有记录

在仓库根目录执行，确保 `$Work` 是实际运行根目录的绝对路径。

```bash
git fetch origin
git switch codex/event-future-ssl
git pull --ff-only origin codex/event-future-ssl
git rev-parse --short HEAD
python -m pytest -q tests/test_ssl_diagnostics.py tests/test_validate_ssl.py

OUT="$Work/outputs/p0_ssl_$(date +%Y%m%d_%H%M%S)"
python -m scripts.ssl_diagnostics --data-root "$Work/DSEC" --output-dir "$OUT"
```

报告会打印到终端，并写入 `$OUT/ssl.md`、`$OUT/ssl.json`。原单窗口和四窗口目录默认为 `$Work/outputs/v31_event_ssl_pretrain`、`$Work/outputs/event_ssl_multihorizon`。目录已迁移时，用 `--single-dir`、`--multi-dir` 指定实际目录。以下步骤不需要 GPU。

- 从 `last.ckpt` 读取最后保存的全局优化步数和训练设置。如果缺失，记录可由 `best.ckpt` 或保存的 YAML 恢复的配置项，不以最佳轮步数代替总步数。每卡批量 × 进程数 × 梯度累积步数为完整批次的有效批量。
- 训练起点数优先读取保存的清单。传入 `--data-root` 时，缺少清单会按原配置和当前 DSEC 的时间戳、事件流覆盖范围重建，不解码图像或体素。重建值不含分布式补齐，不代表读取过的样本总数。没有 DSEC 时可省略该参数。
- 四窗的 `validation_history.jsonl` 已保存逐时距诊断。选择现有记录中 `metrics.event_future_loss` 最低的一轮。若仅有 `metrics_val.json`，该文件代表最近一次验证，只有 epoch 和 global_step 都与同一次训练的 `best.ckpt` 一致时才作为最佳轮使用。

#### 仅当缺少最佳验证矩阵时重算

若原报告包含最佳轮的两张矩阵，到此结束。否则确认四窗预训练权重存在，使用一张 GPU 在全量 val 上重新验证一次。权重迁移后相应修改 `--ckpt`。使用与上文相同的 `OUT`，其 `recomputed` 子目录必须尚不存在。

```bash
python -m scripts.validate_ssl \
  --ckpt "$Work/outputs/event_ssl_multihorizon/checkpoints/best.ckpt" \
  --data-root "$Work/DSEC" --output-dir "$OUT/recomputed"
python -m scripts.ssl_diagnostics --data-root "$Work/DSEC" \
  --validation-dir "$OUT/recomputed" --output-dir "$OUT"
```

验证脚本按原精度加载四窗 Event 编码器与解码器，使用全部 val 序列。新报告标记 `recomputed=true`，保留权重的原始轮次和步数。再次汇总时只替换验证数据来源，预算仍取自两个训练目录。若权重不可用，保留已有报告并注明哪些值无法恢复。

#### 回传与解读

回传完整 Markdown，包含单窗和四窗的训练预算、验证来源、轮次、步数、验证起点数、平均 focal loss、两张 4×4 矩阵和逐窗 precision、recall、activity。矩阵行是预测窗口，列是真实窗口。50、100、150、200 ms 分别表示四个连续 50 ms 窗口的右端点。

每列固定真实窗口。focal loss 的优势为其余预测的最低损失减正确预测损失，IoU 的优势为正确预测值减其余预测的最高值。正数表示正确窗口占优，零表示并列。重点检查后两个窗口，分差很小时需考虑相邻窗口事件分布相似的影响。这里的 IoU 衡量事件占用，独立于检测框 AP。

### 预训练

在 `codex/event-future-ssl` 分支的仓库根目录运行。两个阶段共用同一个绝对路径 `$Work`，预训练只读取 `$Work/DSEC` 中的时间戳和左相机事件。

```bash
python -m pytest -q tests/test_event_ssl_multihorizon.py
python -m foresight.train --config configs/event_ssl_multihorizon.yaml
```

预训练使用固定的 train 和 val 序列，按帧枚举起点，保留历史与未来连续且事件流完整覆盖的样本。四个历史窗分别在各自时间戳结束，宽度均为 50 ms。以最后一个时间戳 t 为界，一次读取 [t, t+200 ms) 内的事件作为标签，依次切成 4 个互不重叠的 50 ms 窗口。每窗含 10 个 5 ms 分箱，每个分箱区分负、正极性。训练时同步水平翻转输入和标签。

RVT-S 依次处理四个历史窗。空间解码器只接收末状态，末层卷积一次输出 80 通道，重排为 `[B,4,10,2,128,256]`。沿用正负类平衡的 focal loss（γ=2），在每个样本和未来窗口内独立计算，随后等权平均。默认训练 20 轮，每张 GPU 的 batch size 为 8，数据加载使用 16 个 worker，梯度累积步数为 1。

输出目录为 `$Work/outputs/event_ssl_multihorizon`。每次验证把逐时距指标和 `cross_horizon` 矩阵写入 `validation_history.jsonl`，`metrics_val.json` 只保留最近一次。矩阵行是预测窗，列是真实窗，按结束时距 50、100、150、200 ms 排列。比较 `focal_loss`（越低越好）和 `iou`（越高越好）时，固定真实窗查看对应预测是否最优。按四个对角元素的平均 focal loss（`metrics.event_future_loss`）选择 `checkpoints/best.ckpt`。

预训练结束后切换到 `codex/direct-event-ssl`，使用 `configs/direct_m1_ssl_multihorizon.yaml`。该配置自动读取上述最佳权重，只迁移并微调 RVT-S、FPN 和 768 维投影。Direct 预测器读取全部四个历史状态，不使用事件解码器或辅助损失。微调、评测和导出命令见该分支的 `docs/direct-forecasting.md`。

## 原有单窗口训练路径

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
export Work=/absolute/path/to/work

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

[SwanLab 本地看板](swanlab.md)的 `monitor/` 保留 RGB prediction、total 和新增 Event future loss；Event activity、正负 focal、正负预测分数、precision、recall、IoU 放在 `details/event/`。step 曲线记录主 GPU 的本地值，epoch 统计汇总所有 GPU。完整 CSV 和 `validation_history.jsonl` 保留这些指标。Event 指标按样本与时间平均，阈值为 0.5，未定义的 `0/0` 比率记为 0；balanced focal 下的 sigmoid 分数不作为校准概率。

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

实验判断以匹配选点的 future detection 为准，同时比较 future Event 指标与零输出、历史持久化基线，并记录 Event 错配/关闭的配对结果。

## 短程验证记录（2026-12-04）

代码基线为 `4109d35`，另含本轮卷积权重布局修复。环境为 RTX 4090 24 GiB、PyTorch `2.14.1+cu130`、Lightning `2.6.6`，使用两张 GPU。训练均采用 BF16、每卡 batch=2、梯度累积=1，保持正式模型与输入尺寸。

| 路径 | 完成的训练与验证 |
| --- | --- |
| Event-only 预训练 | 单卡 4 个 optimizer steps，恢复后继续到 step 6 |
| 随机初始化 RGB＋Event future | 单卡 4 steps，恢复后继续到 step 6 |
| SSL 初始化，RGB-only 微调 | 逐张量核对 RVT 权重一致，完成 2 steps |
| SSL 初始化，保留 Event loss | 逐张量核对 RVT 和 decoder 权重一致，完成 2 steps |
| Event-only 两卡 DDP | 从完整 train 清单采样，完成 2 steps 和验证，每卡 4 workers |
| SSL 初始化联合微调，两卡 DDP | 从完整 train 清单采样，完成 2 steps 和验证，每卡 4 workers |

单卡训练使用 `thun_00_a`，验证使用 `zurich_city_16_a`；每个短 epoch 训练 2 batches、验证 1 batch。两卡验证共计 4 个样本。所有应训练参数都有有限梯度，各优化器参数组均发生权重更新；DINO 参数冻结且无梯度。恢复后的 optimizer step 从 4 延续到 6。已核对 best/last checkpoint、optimizer 状态、验证记录，以及当时日志中的 `monitor/` 和 `details/event/` 分类；汇总见调试目录的 `artifact_report.json`。

完整数据清单检查得到：联合训练 train/val 为 46,719 / 7,806，样本 ID 与当前 M1 完全一致，未来 Event 覆盖检查通过；独立 SSL 为 52,517 / 10,437。这里的完整检查指清单构造和覆盖校验，短程训练只读取其中少量 batch。

分别对两项 loss 求梯度，确认 Event loss 更新 RVT 和 decoder，RGB loss 更新 RVT 和 predictor。将历史的后两个 Event 窗口置零后，前两个输出的 Event features 和 logits 最大差均为 0。标准预测 checkpoint 加载器能加载全部 forecaster 权重，不构造辅助 decoder。

本轮发现 decoder、RVT LSTM 和 FPN 的 1×1 卷积会触发 `Grad strides do not match bucket view strides`。这些位置的激活和梯度采用 channels-last，而权重采用默认布局。修复将对应权重在构造时设为 channels-last；GPU 对照中输出与梯度逐元素一致，最终两卡运行不再出现该警告。模型结构、参数值、loss 和数据协议保持一致。

同日检查公共检测头，确认 `input_proj` 存在相同问题，也已将其权重设为 channels-last。投影层的输出和梯度逐元素一致；完整检测头输出一致，反向传播的微小差异在未修改模型的重复运行中同样存在。完整检测头通过 BF16、batch=2 的两卡两步优化，未再出现梯度布局警告。DINOv2 teacher 的主 adapter 和时序 adapter 在本次定向前后向中权重与梯度布局匹配，未作修改。脚本及结果保存在 `$Work/outputs/debug_event_ddp_branches_20261204/`。

每卡峰值已分配显存：单卡 SSL 约 3.75 GiB，单卡联合训练约 6.64 GiB；两卡 SSL 约 3.78 GiB，联合微调约 7.04 GiB。数字来自 `torch.cuda.max_memory_allocated()`；两卡联合微调的 allocator reserved 峰值约 8.09 GiB。短程运行包含初始化、worker 启动和 checkpoint 保存，未据此估算正式训练吞吐。

环境仍会提示 PyTorch `AccumulateGrad` stream mismatch。此次运行未出现死锁、非有限 loss 或缺失梯度；该提示涉及的潜在性能开销尚未测量。Lightning 对验证日志提出的 `sync_dist=True` 建议无需照搬：当前代码已先做全局归约，再记录汇总值。

临时脚本、配置快照、日志、checkpoint、清单摘要和代码补丁保存在 `$Work/outputs/debug_event_future_ssl_20261204/`，其中 `source_commit.txt` 和 `source.patch` 记录代码状态。这些 checkpoint 仅用于实现验证。
