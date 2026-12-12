# v3 固定滑窗 Event-to-DINO 教师实验

本实验从 `ef50c7b` 创建 `codex/event-teacher-v3` 分支，实现 [research-v3.md](/root/papers/projects/event-rgb-wm/research-v3.md) 中独立教师的预对齐与检测体检。它训练两个相互独立的模型：Event-to-DINO teacher，以及只接收真实 frozen DINO 特征的当前帧 detector。训练完成后冻结二者，用同一个 detector 衡量 teacher 输出的检测保真度。

**2026-12-02 数据协议更新：**所有 teacher 配置及 `configs/teacher_detector.yaml` 的训练和验证均改为 20 Hz，使用全部四个 phase。此前 5 Hz 实验是历史结果，不代表新配方的效果。当前配置不再以隐藏中间 RGB 为训练约束；每四帧的相位划分仅用于评测分组及 RGB anchor 诊断。

这是中心事件窗口重建当前帧特征的实验。50 ms 窗口包含目标时刻之后 25 ms 的事件，时序教师的 200 ms 窗口包含之后 100 ms 的事件。后续连续时间世界模型不在本次训练范围内。

## 模型与监督

```mermaid
flowchart LR
    E["事件 [t−25 ms, t+25 ms)"] --> V["10 bins / polarity<br/>log1p counts<br/>20 × 512 × 1024"]
    V --> T["可训练 RVT-S + FPN<br/>每个窗口独立、state = None"]
    T --> Z["2048 × 768 DINO patch features"]
    I["20 Hz RGB<br/>448 × 896"] --> D["冻结 DINOv2 ViT-B/14-reg4"]
    D --> GT["真实 2048 × 768 features"]
    Z --> L["全图 + 活跃区域<br/>Smooth L1 + cosine"]
    GT --> L
    GT --> H["独立训练 Deformable DETR<br/>当前帧检测，20 epochs"]
    Z -. "训练完成后，冻结检测头评测" .-> H
```

Teacher 复用 RVT-S 的四级空间编码与 FPN，输出 stride-16 网格 `32 × 64`，逐 patch 投影到 DINO 最后一层的 768 维特征空间。每个样本只有一个 50 ms 窗口；不保存跨样本 recurrent state，不输入 RGB，不创建 DINO-world predictor。时间顺序通过正负极性各 10 个 bins 表达。

DINO 的参数始终冻结，使用最后一层归一化后的 patch tokens，不包含 CLS/register token，不额外做 L2 normalization 或 PCA。目标 RGB 先完成无梯度编码，再运行 teacher。Teacher 的 activation checkpointing 默认打开。

每个 patch 的误差为 `SmoothL1(beta=1) + 0.2 × (1−cosine)`。总损失是全图平均误差，再加一份在原始事件计数活跃区域内独立归一化的误差，默认 `active_weight=1`。空活跃区域的 active 项为零，全图项仍然存在。Teacher 不读取检测框，也不使用检测损失；训练和验证保留没有框标注的 RGB 帧。

Detector 使用同一冻结 DINO encoder，独立优化 Deformable DETR 的分类、框回归和 GIoU 损失。当前 recipe 同样使用全部 20 Hz RGB，但检测数据要求有效 GT 框。Teacher 和 detector 均默认 batch 8、**20 epochs**，没有 `max_steps` 截断。保持 epoch 数时，20 Hz 配方相较原 5 Hz 配方约有四倍样本和优化步数；配置不自动缩减训练预算，warmup 和 cosine schedule 按新的总步数计算。

## 时间、坐标与数据协议

- Train/Val/Test 分别使用互不重叠的 41/6/12 个序列；监督频率不改变序列划分。
- 按每个原始序列的 `frame_index % 4` 固定相位：phase 0 保留为 RGB anchor 参照，phase 1/2/3 对应之后的 +50/+100/+150 ms。相位在过滤样本之前确定，不因缺少标注或无效样本重新编号。`keyframe_stride=4` 只定义相位分组和 anchor 诊断，不再限制训练采样频率。
- Teacher 和 detector 的训练、训练中 validation 均使用 `train_phases: [0, 1, 2, 3]` 和 `val_phases: [0, 1, 2, 3]`，即 20 Hz。训练后在独立 val/test 上评测全部四个 phase；这些相位不再称为未见 RGB 的隐藏相位。
- 窗口固定为 `[t−25000, t+25000)` 微秒，训练、验证与最终评测完全一致。边界窗口不足 50 ms 时排除，并记录样本 ID。
- DSEC 个别局部 RGB 时间间隔不符合 50 ms；涉及不连续间隔的四帧 block 被排除，后续 frame index 和 phase 保持原样。输出 metadata 记录异常间隔及排除的样本 ID。
- RGB、事件和检测框使用 dsec-det 的 `left_distorted_event` 图像平面；不单独对事件应用 `rectify_map`。RGB resize 到 `448 × 896`，事件 resize 到 `512 × 1024`，使用相同归一化视场。水平翻转同步作用于 RGB、事件、活跃 mask 和框。
- Teacher 的训练库存包含无标注 RGB 帧；最终检测评测仅保留有效 GT 的目标，与现有 COCO 指标语义一致。当前帧 dataset 设 `prediction_frames=0`，继续复用现有 evaluator 的 GT 和指标计算。

事件读取按 worker 缓存所选序列的 HDF5 File 和 `t/x/y/p` Dataset 对象，首次访问时打开，后续随机采样复用；默认 `persistent_workers: true` 使缓存跨 epoch 保留。初始化扫描结束后关闭父进程的句柄，worker 各自重新打开。每个字段的解压数据块缓存为 1 MiB，41 个训练序列约为每 worker 164 MiB 的数据块缓存容量，另有索引和 HDF5 元数据开销。缓存随进程退出释放，无需预生成文件；未命中的数据块仍从 HDF5 读取和解压，voxel 构建保持在线执行。

## 训练、运行记录与恢复

配置入口为 `configs/teacher.yaml`、`configs/teacher_detector.yaml`。路径沿用 `$Work`：DSEC 为 `$Work/DSEC`，DINO 权重为 `$Work/models/dino_world/dinov2_vitb14_reg4_pretrain.pth`。按实际位置修改配置即可。

在 Delta 检查空闲设备与一次真实输入的显存峰值后启动。两个任务可以分配到不同空卡；仅在已确认总显存足够时把二者放到同一卡。脚本没有自动选卡或抢占其他任务的行为。

```bash
export Work=/data3/hzh
python scripts/run_teacher_experiment.py \
  --output-dir "$Work/outputs/v3_teacher_20hz" \
  --teacher-gpu 3 --detector-gpu 3
```

远程长跑应通过已有持久终端或 `nohup` 启动上述命令。脚本并发启动两个训练子进程，把每个进程的命令、PID、启动时间、最近 validation 进度、退出码与失败原因原子写入 `status.json`。进程状态来自 `Popen.poll()`；日志文件存在或启动成功不代表训练结束。一项训练失败时，另一项继续运行，已完成 checkpoint 保留。

输出目录结构：

```text
v3_teacher_20hz/
  status.json
  logs/teacher.log
  logs/detector.log
  logs/evaluate_val.log
  logs/evaluate_test.log
  teacher/config_train.yaml
  teacher/validation_history.jsonl
  teacher/checkpoints/{best,last}.ckpt
  detector/config_train.yaml
  detector/validation_history.jsonl
  detector/checkpoints/{best,last}.ckpt
  metrics_val.json
  metrics_test.json
```

每个训练子目录保存各自的 CSV。Teacher 与 detector 的曲线汇入同一个 [SwanLab 本地看板](swanlab.md)。Teacher 的 `best.ckpt` 选择四个 phase 汇总的 validation 总对齐损失最低的状态，detector 的 `best.ckpt` 选择四个 phase 汇总的 validation AP 最高的状态。`last.ckpt` 保存完整模型、optimizer、scheduler 和训练进度，用于恢复。

默认拒绝重用已有实验目录。恢复已停止且有 `last.ckpt` 的实验：

```bash
python scripts/run_teacher_experiment.py \
  --output-dir "$Work/outputs/v3_teacher_20hz" \
  --teacher-gpu 3 --detector-gpu 3 --resume
```

恢复前检查记录中的子进程 PID 与 Linux start ticks，任何子进程仍存活时拒绝重复启动。已经验证完成 20 epochs 的训练会跳过；未完成训练恢复自己的 `last.ckpt`，保留原优化器、batch 与数据协议。若中断发生在第一次 checkpoint 保存之前，脚本要求新实验目录，不会擅自覆盖旧输出。

20 Hz 实验使用新的 `*_20hz` 输出目录。历史 5 Hz checkpoint 仍可用于历史评测，已训练好的 detector 可作为冻结检测头复用，并继续记录其 5 Hz 训练来源。

两个训练都成功退出、`last.ckpt` 确认达到第 20 个 epoch 且保留 `best.ckpt` 后，脚本自动按顺序执行完整 val 和 test 检测评测。它只有在两项训练和两项评测全部成功后才写入 `status: completed`。

## 训练后的检测体检

```bash
CUDA_VISIBLE_DEVICES=3 python -m foresight.evaluate_teacher \
  --config configs/teacher.yaml \
  --teacher-checkpoint "$Work/outputs/v3_teacher_20hz/teacher/checkpoints/best.ckpt" \
  --detector-checkpoint "$Work/outputs/v3_teacher_20hz/detector/checkpoints/best.ckpt" \
  --split val --output "$Work/outputs/v3_teacher_20hz/metrics_val.json"
```

`--split test` 对应测试集。正式结果不设置 `--max-samples`。每个 split 在相同目标样本和同一冻结检测头上计算四个变体：

| 变体 | 输入 detector 的 feature | 用途 |
| --- | --- | --- |
| `teacher_raw` | 中心事件窗口生成的完整 teacher feature | 本次要求的主要当前帧检测结果 |
| `dino_current` | 真实当前 RGB 的 DINO feature | 检测头的当前帧 RGB 参照 |
| `anchor_persistence` | 最近的 phase-zero RGB feature | 稀疏 RGB persistence 参照 |
| `teacher_active_anchor` | 活跃 patch 用 teacher，其余 patch 用最近 phase-zero RGB | v3 文档要求的静态区补回体检 |

报告包含整体与四个 phase 的 COCO AP/AP50/AP75、尺度 AP、样本和 GT 数，以及 sample-ID digest、teacher checkpoint epoch/global step、全图与活跃区 feature L1。Phase 0 的 anchor 就是当前帧，因而 persistence 在这一相位等于真实 RGB；+50/+100/+150 ms 分组用于观察距 anchor 不同时间的表现。这三个相位的 hybrid 使用之前的 anchor，不读取目标 RGB 作为静态补全。20 Hz 训练已经包含所有相位，分组结果衡量独立序列上的泛化，不再衡量隐藏训练相位的恢复能力。

本实验尚未实现 Step 0 的 `预测 +200 ms 特征 → 线性插值` 世界模型基线，因此这些当前帧重建结果不单独证明连续时间 forecasting 增益。实际训练与评测是否完成，以实验目录内进程状态、完整 checkpoint 和最终指标文件为准。

## DINOv2 Event teacher 对照实验

`codex/event-teacher-dinov2` 从 RVT 实验提交 `ab0a79f` 开始，使用 `configs/teacher_dinov2.yaml` 检验预训练视觉骨干能否改善 Event 特征的检测保真度。历史 5 Hz RVT teacher 的 test AP 为 3.52，同一冻结检测头在真实当前 RGB 上为 27.08，persistence 为 14.90；原始报告位于 Delta 的 `/data3/hzh/outputs/v3_teacher_20261130`。

```mermaid
flowchart LR
    E["50 ms Event voxels<br/>20 × 512 × 1024"] --> A["可训练 Event patch adapter<br/>stride 4 → 2 → 2<br/>64 → 128 → 256 → 768"]
    A --> P["32 × 64 patch tokens<br/>DINO position / CLS / registers"]
    P --> V["预训练 DINOv2 ViT-B Transformer<br/>12 blocks + final LayerNorm<br/>小学习率微调"]
    V --> Z["2048 × 768 Event features"]
    R["当前 RGB"] --> D["独立冻结 DINOv2"]
    D --> L["原有全图 + 活跃区域<br/>Smooth L1 + cosine"]
    Z --> L
    Z -. "训练后评测" .-> H["上一轮同一冻结 detector"]
```

Adapter 直接输出 patch tokens，所有 20 个极性/时间通道参与卷积。RGB patch embedding 被替换，DINO 的 position embedding、CLS/register tokens、12 层 attention/MLP 和 final LayerNorm 从同一官方 checkpoint 初始化并参与微调；未使用的 RGB patch embedding 和 mask token 不参与优化。监督分支另持有独立冻结的 DINO 参数，训练不改变目标特征空间。每个 Event 窗口独立，不读当前 RGB 或上一 RGB anchor 作为模型输入。

当前训练和验证均使用全部四相位的 20 Hz 数据，保持中心 50 ms 窗口、20 epochs、原有全图与活跃区域损失、BF16、5% warmup 和 cosine schedule。Adapter 学习率为 `2e-4`，预训练 Transformer 学习率为 `2e-5`，逐 block activation checkpointing 限制显存。默认配置每卡 batch 为 8；多卡训练应相应减小每卡 batch，使 `每卡 batch × 卡数 × accumulation_steps` 保持为 8。两组学习率和完整架构随 checkpoint 保存。

复用原 detector 的运行方式：

```bash
export Work=/data3/hzh
python scripts/run_teacher_experiment.py \
  --teacher-config configs/teacher_dinov2.yaml \
  --detector-checkpoint "$Work/outputs/v3_teacher_20261130/detector/checkpoints/best.ckpt" \
  --teacher-gpu 0 \
  --output-dir "$Work/outputs/v3_teacher_dinov2_20hz"
```

此模式只训练新的 teacher。脚本核对复用 detector 的 best checkpoint 和同目录 last checkpoint，确认来源实验完成了 20 epochs；记录配置及 detector 文件 hash，恢复时拒绝更换这些输入。Teacher 完成后自动运行原有完整 val/test 四变体评测。多卡 teacher 使用逗号分隔的 GPU 列表，独立评测只使用列表中的第一张 GPU。

主要比较新旧 `teacher_raw`、`teacher_active_anchor` 的 AP 和各 phase 的 AP；同时核对样本 digest、GT 数、DINO 参照与 persistence。该模型同时引入预训练 Transformer 和更大的编码器，结果用于判断这一组合是否有效，单轮结果不单独分离参数量与预训练的贡献。新旧实验若使用不同监督频率和训练步数，需要在比较时一并注明。

2026-12-01 历史 5 Hz 配方验证：CPU 全套测试 400 项通过，排除既有的 HDF5 spawn 测试；随后新增的隔离 CLI 回归通过。Delta 使用真实 DSEC、官方预训练权重完成 batch 8 的 BF16 前向/反向，确认全部可训练参数获得有限梯度且 RGB 监督权重不变；可训练参数为 87,065,984，三步探针最大 allocated 显存约 3.29 GiB。实际 Lightning 以四个数据 worker 完成三步训练、验证和 best/last 保存，再与旧 detector 完成 16 样本、四个相位、四个变体的评测接口检查。这些短运行不构成 AP 实验结果。当时正式 recipe 为单卡 batch 8、20 epochs、phase-zero train/val；GPU 0 的输出位于 `/data3/hzh/outputs/v3_teacher_dinov2_20261201`，完成状态以该目录的 `status.json` 为准。

## 固定双窗口时序教师

`codex/event-teacher-temporal` 从 `6c28a50` 开始，配置为 `configs/teacher_temporal.yaml`。目标是增强 Event 教师对目标时刻的特征恢复能力，当前使用 20 Hz RGB 监督。训练目标仍为同一冻结 DINOv2 ViT-B/14-reg4 的最后层 `32×64×768` 特征；教师不读取 RGB、RGB anchor、检测框或跨样本状态。

每次查询时刻为 `t`，三个事件表示均从同一次最大窗口读取中构建：

| 表示 | 固定窗口 | 分桶 | 用途 |
| --- | --- | --- | --- |
| 局部 query | `[t−25,t+25)` ms | 每极性 10 bins，20 通道 | 复用原 Event patch adapter，生成空间 query |
| 精细时序 | `[t−25,t+25)` ms | 25 个 2 ms 时间片，各含负/正两通道 | 保留目标附近的时间顺序 |
| 长窗时序 | `[t−100,t+100)` ms | 20 个 10 ms 时间片，各含负/正两通道 | 提供目标前后的运动和可见性上下文 |

所有分支保持原有左事件相机坐标、`log1p` 计数和 `512×1024` 输入。时序分支的 batch 形状为 `[B,T,2,H,W]`，经过共享的逐时间片 CNN 后变为 `[B,T,2048,192]`，时间不折叠进输入通道。时间片添加以 100 ms 为单位的真实相对时间 Fourier 编码和尺度 embedding，再经两层非因果 temporal attention，融合前后以及不同尺度的信息。

局部 query 对每个时间片预测空间采样偏移；四个 head 各取四个位置，默认偏移上限为四个 patch。采样 key/value 后，对全部时间片和采样点联合归一化 attention，再残差融合到 query。此模块学习跨时间的空间对应，不使用外部光流或运动标注。融合后的 token 进入预训练 DINOv2 的 12 个 Transformer blocks，得到目标时刻特征。

逐时间片 CNN、时间注意力和可变形聚合使用分块及 activation checkpointing；可变形采样和 softmax 统计使用 FP32，其余训练使用 BF16。分块仅控制执行内存，不改变每个样本可访问的时间范围。空间 DINO backbone 全量微调，学习率 `2e-5`；局部 adapter 和所有新增时序模块学习率 `2e-4`。默认 batch 8、20 epochs、5% warmup、cosine 衰减；初始化来自官方 DINOv2，未加载前一轮 Event teacher 权重。

损失仍为全图与事件活跃区域分别归一化的 `SmoothL1(beta=1) + 0.2×cosine distance`，activity 仍由局部 50 ms 原始事件计数定义。所有四个 phase 的 RGB 均作为冻结特征监督，训练中 validation 同样覆盖 20 Hz 全部相位。监督采样间隔由 200 ms 改为 50 ms，局部 50 ms 和上下文 200 ms 窗口的长度、分桶和模型结构保持不变。训练配置、窗口、分桶、时序布局与模型结构随 checkpoint 保存。

最大 200 ms 窗口必须完整，序列边界样本会比 50 ms 教师更少。与旧模型比较时应使用同一有效样本集合，不能直接把库存变化造成的差异归为模型收益。现有 COCO 指标、相位和检测头接口保持不变；评测脚本中的 RGB/persistence/hybrid 仅是独立参照，原始教师前向始终只接收 Event。

单独启动教师训练：

```bash
export Work=/data3/hzh
CUDA_VISIBLE_DEVICES=0 python -m foresight.train \
  --config configs/teacher_temporal.yaml \
  --output-dir "$Work/outputs/v3_teacher_temporal_20hz/teacher"
```

`best.ckpt` 按全部四相位的 validation 对齐损失选择，`last.ckpt` 用于恢复。训练完成后的检测体检可用原 `foresight.evaluate_teacher` 命令，改用本配置与新 teacher checkpoint，沿用 `/data3/hzh/outputs/v3_teacher_20261130/detector/checkpoints/best.ckpt`。该冻结检测头保留其历史 5 Hz 训练来源。20 Hz 配方的 AP 收益尚未评测。

2026-12-01 历史 5 Hz 配方启动前验证：Delta 完整测试集 **475 passed**。真实 DSEC batch 8 的三步 BF16 前反向验证了所有可训练参数都有非零有限梯度，冻结 RGB 编码器逐参数保持不变；可训练参数 **88,229,344**，峰值 allocated 显存 **8.78 GiB**。实际 Lightning 使用四个 worker 完成三步训练、两批验证和 best/last 保存，随后将保存的 teacher 重载并接入原检测头，完成八样本、四相位、四变体的接口检查。短运行不用于判断最终 AP。当时任务输出位于 `/data3/hzh/outputs/v3_teacher_temporal_20261201`，仅训练教师并保留原检测头；其训练数据和 checkpoint 选择均使用 phase zero。
