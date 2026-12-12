# F³ 式前端与 RVT 联合训练

在 M1 的 RVT 前增加可学习的 Event 编码器，将原始事件的空间位置、包内时间和极性转换为局部特征图。前端、RVT 和 predictor 从头联合训练，只使用未来 RGB 的 DINO 特征作为监督。实验检验这种表示能否提高未来 latent 预测和共享检测头下的 AP。

配置继承 `configs/event_no_align.yaml`，沿用 M1 的样本集合、四包历史、50 ms 间隔、RVT-S/FPN 和 8 层双路 Cross-Attention。DINOv2 冻结。当前配置不加载 Event 预训练权重，不构造 Event decoder，alignment 和 Event auxiliary loss 均为 0，训练无需 detector checkpoint。

2026-12-07：完成代码与配置的静态整理，尚未在本机或 Delta 运行。吞吐、显存和预测收益待服务器验证。

## 输入与模型

```text
每包原始 Events，DSEC cam0，480×640，50 ms
  → 1 ms 分桶，同一 (x,y,bin,polarity) 合并并记录 count
  → 共享的四级可学习时空网格，按事件坐标插值
  → 正、负极性分别按像素求和，16×480×640
  → 6 个 ConvNeXtV2 局部块，32×480×640
  → resize 到 32×512×1024
  → 原 RVT-S + FPN + 投影
  → 每包 32×64×768 Event tokens
  → 原 predictor 的 Event cross-attention
  → 未来 DINO latent
```

数据直接读取 `events/left/events.h5`，使用左事件相机原始坐标。每个截止时间 `t_i` 只读取 `[t_i−50 ms,t_i)`。四个窗口分别编码，RVT 随后按时间递推；每个 clip 的递归状态从零开始。历史 RGB 与 Event 共用水平翻转。

1 ms 时间 bin 以窗口起点为基准。用 bin 中心距窗口末尾的归一化时间作为网格坐标 `age`：

```text
bin = floor((timestamp_us - window_start_us) / 1000)
age = (window_end_us - (window_start_us + (bin + 0.5) * 1000)) / 50000
```

相同 `(x,y,bin,polarity)` 的事件得到相同编码，因此合并后用 `count × embedding` 累加，与逐事件求和等价。此路径保留事件计数，不做 `log1p`，也不随机采样或限制每包事件数。空事件窗口保留在 batch 中。

四级网格的坐标顺序为 `(x,y,age)`，分辨率从 `[8,8,1]` 增长到 `[160,120,20]`，每级输出 2 维，共 8 维。分辨率表示 cell 数，各轴顶点数加 1。每级最多分配 `2^19` 个表项；当前默认网格均能完整存储，增大分辨率超过容量时使用 hash 索引。正负极性共享这组表，分别聚合后拼成 16 通道。设 `c_j` 为合并后的计数：

\[
S^{\pm}(u)=\sum_{j:u_j=u,\,p_j=\pm}c_j\phi_\theta(x_j,y_j,\mathrm{age}_j),
\qquad F=\rho_\theta([S^-(u),S^+(u)]).
\]

局部网络使用 32 通道和 7×7 depthwise convolution，ConvNeXtV2 的 GRN 使用每张特征图的空间统计。得到原始分辨率的特征图后，再缩放到 RVT 的输入尺寸。事件编码默认每 65,536 个合并条目分块处理，按像素求和使用 FP32；分块不会丢弃事件。模型逐包执行前端和 RVT，activation checkpointing 在反向时重算激活，跨包递归状态仍保留梯度。

默认前端有 906,838 个参数，其中编码表 870,390 个。RVT 的输入通道从 20 改为 32 后，连同 stem 的增量，相比 M1 共增加 935,062 个可训练参数。RVT 后续层、FPN、Event token 数量和 predictor 的融合顺序保持 M1 设置；新增前端带来的计算仍需实测。

结构参考 [F³ 论文](https://arxiv.org/html/2509.25146v2)及[官方实现](https://github.com/grasp-lyrl/fast-feature-fields)。本实验保留正负极性、使用 50 ms 输入，并由 RGB future loss 直接训练；原论文的默认 20 ms 输入、忽略极性和 future-Event 预训练不在本配置中。

## Loss 与梯度

冻结 DINOv2 输出五帧特征 `z_0,…,z_4`。模型输入前四帧 RGB 和对应历史 Event，四个因果 query 分别预测下一帧：

```text
target = [z_1,z_2,z_3,z_4]
L = mean(SmoothL1(predicted_features, stop_gradient(target), beta=1))
```

均值覆盖 batch、时间、patch 和特征维度。RGB loss 的梯度经过 predictor、Event cross-attention、RVT、局部 CNN，直到时空编码表；DINOv2 不更新。检测框继续用于原有样本筛选和前景指标统计，不进入训练 loss。

每个 query 只使用自身观测截止以前的 RGB 和 Event。前三个 query 的 RGB target 虽然也属于后续上下文，因果 attention 仍限制各自可见的历史；本配置不读取未来 Event 标签。

## 训练与评测

在仓库目录设置数据根路径。以下卡号为示例：

```bash
export Work=/data3/hzh
CUDA_VISIBLE_DEVICES=0 python -m foresight.train \
  --config configs/event_f3.yaml --batch-size 1
```

输出目录为 `$Work/outputs/v31_event_f3`。默认沿用 M1 的 40 epochs、每卡 batch 1、梯度累积 1 步和 cosine 调度，warmup 占训练预算的 5%。predictor 学习率为 `1e-4`；F³ 前端、RVT、FPN 和 Event 投影共同使用 `event_lr: 2e-4`。AdamW weight decay 为 `0.05`。新配置没有增加早停；需要缩短预算时修改 YAML 的 `optimization.epochs`。

`--batch-size` 覆盖每卡 batch，实际值写入训练目录的 `config_train.yaml`，学习率不自动缩放。worker 数量通过 `data.num_workers` 修改。`model.event.f3` 配置前端；其余模型与训练字段沿用 v3.1。

恢复使用保存的 batch、optimizer 和 scheduler，不传 `--batch-size`：

```bash
CUDA_VISIBLE_DEVICES=0 python -m foresight.train \
  --config configs/event_f3.yaml \
  --resume "$Work/outputs/v31_event_f3/checkpoints/last.ckpt"
```

`best.ckpt` 按 `val_feature_loss` 选择，`best_foreground.ckpt` 按 `val_foreground_l1` 选择；`last.ckpt` 每轮独立更新。[SwanLab 本地看板](swanlab.md)使用 `monitor/` 查看训练曲线，完整指标保存在 `details/`、CSV 和逐轮验证记录中。

评测使用现有共享冻结检测头：

```bash
CUDA_VISIBLE_DEVICES=0 python -m foresight.evaluate \
  --config configs/evaluate_event_f3.yaml
```

默认读取 `$Work/outputs/v31_event_f3/checkpoints/best.ckpt` 和 `$Work/outputs/v31_detector/checkpoints/best.ckpt`，在 val 上评测。测试集、更换选点或其他输出路径通过 YAML 的 `evaluation.split`、`model.predictor_checkpoint` 和 `evaluation.output` 调整。与 B1、M1 和现有最佳 Event 模型比较时，使用同一个检测头、同一份窗口清单和相同选点规则。

## 独立图片推理

F³ 配置的 `--events` 接收 `.npz`，其中 `window_0` 到 `window_3` 对应按旧到新排列的四张历史 RGB。每个数组为整数 `[N,5]`，列顺序是 `x,y,time_bin,polarity,count`：

- `x` 为 `0…639`，`y` 为 `0…479`，与输入 RGB 使用同一个原始左事件相机坐标。
- `time_bin` 从各自 50 ms 窗口的起点计数，默认 `0…49`。窗口终点对应这张 RGB 的时间。
- `polarity` 为 0（负）或 1（正），`count` 是同一 `(x,y,time_bin,polarity)` 的正整数事件数量。
- 空窗口使用形状 `[0,5]` 的整数数组，仍保留对应的 `window_i` 键。

前端自行将 `time_bin` 换算为距窗口末尾的 `age`；文件里不存归一化时间或浮点 embedding。

```bash
CUDA_VISIBLE_DEVICES=0 python -m foresight.infer \
  --config configs/evaluate_event_f3.yaml \
  --images '$Work/inputs/frame0.png' '$Work/inputs/frame1.png' \
           '$Work/inputs/frame2.png' '$Work/inputs/frame3.png' \
  --events '$Work/inputs/history_events.npz' \
  --output '$Work/outputs/v31_event_f3_prediction.json'
```

RGB 图像尺寸为 `640×480`，默认相邻时刻间隔 50 ms。预测步数和检测分数阈值继续通过 `inference.horizon_steps`、`inference.score_threshold` 配置。

## 服务器验证

正式训练前，在 Delta 完成以下检查并记录结果：

- 真实 DSEC 的 batch 1 和 batch 大于 1 能完成前向、反向；空事件窗口能够加载，F³ 编码表、局部 CNN 和 RVT 都收到梯度。
- 调整较晚的历史包不改变较早 query 的输出，确认原有因果边界仍成立。
- 短程训练能够保存、恢复 checkpoint，评测入口能够加载同一前端并使用共享检测头。
- 记录数据加载耗时、训练吞吐和峰值显存，与相同 batch 的 M1 对比；多卡训练再验证 DDP。

当前实验只验证直接联合训练，不包含独立 Event SSL 或 5 ms 时间量化消融。
