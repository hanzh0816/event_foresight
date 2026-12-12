# v3 固定滑窗 Event-to-DINO 教师实验

本实验从 `ef50c7b` 创建 `codex/event-teacher-v3` 分支，实现 [research-v3.md](/root/papers/projects/event-rgb-wm/research-v3.md) 中独立教师的预对齐与检测体检。它训练两个相互独立的模型：Event-to-DINO teacher，以及只接收真实 frozen DINO 特征的当前帧 detector。训练完成后冻结二者，用同一个 detector 衡量 teacher 输出的检测保真度。

这是中心事件窗口重建当前帧特征的实验。窗口包含目标时刻之后 25 ms 的事件，实验结果不能称为严格未来预测。后续连续时间世界模型不在本次训练范围内。

## 模型与监督

```mermaid
flowchart LR
    E["事件 [t−25 ms, t+25 ms)"] --> V["10 bins / polarity<br/>log1p counts<br/>20 × 512 × 1024"]
    V --> T["可训练 RVT-S + FPN<br/>每个窗口独立、state = None"]
    T --> Z["2048 × 768 DINO patch features"]
    I["5 Hz 关键帧 RGB<br/>448 × 896"] --> D["冻结 DINOv2 ViT-B/14-reg4"]
    D --> GT["真实 2048 × 768 features"]
    Z --> L["全图 + 活跃区域<br/>Smooth L1 + cosine"]
    GT --> L
    GT --> H["独立训练 Deformable DETR<br/>当前帧检测，20 epochs"]
    Z -. "训练完成后，冻结检测头评测" .-> H
```

Teacher 复用 RVT-S 的四级空间编码与 FPN，输出 stride-16 网格 `32 × 64`，逐 patch 投影到 DINO 最后一层的 768 维特征空间。每个样本只有一个 50 ms 窗口；不保存跨样本 recurrent state，不输入 RGB，不创建 DINO-world predictor。时间顺序通过正负极性各 10 个 bins 表达。

DINO 的参数始终冻结，使用最后一层归一化后的 patch tokens，不包含 CLS/register token，不额外做 L2 normalization 或 PCA。目标 RGB 先完成无梯度编码，再运行 teacher。Teacher 的 activation checkpointing 默认打开。

每个 patch 的误差为 `SmoothL1(beta=1) + 0.2 × (1−cosine)`。总损失是全图平均误差，再加一份在原始事件计数活跃区域内独立归一化的误差，默认 `active_weight=1`。空活跃区域的 active 项为零，全图项仍然存在。Teacher 不读取检测框，也不使用检测损失；训练和验证保留没有框标注的关键帧。

Detector 使用同一冻结 DINO encoder，独立优化 Deformable DETR 的分类、框回归和 GIoU 损失。当前 recipe 同样只使用 5 Hz phase-zero 训练帧，但检测数据要求有效 GT 框。Detector 明确训练 **20 epochs**；teacher 的 **20 epochs** 是本次初始实验预算，研究文档没有指定 teacher 的 epoch 数。两个 recipe 均没有 `max_steps` 截断。

## 时间、坐标与数据协议

- 按每个原始序列的 `frame_index % 4` 固定相位：phase 0 是 5 Hz RGB 关键帧；phase 1/2/3 对应相邻关键帧之后的 +50/+100/+150 ms。相位在过滤样本之前确定，不因缺少标注或无效样本重新编号。
- Teacher 和 detector 的训练、训练中 validation 都只使用 phase 0。训练后的独立 val/test 评测开放四个 phase；隐藏中间时刻不参与 checkpoint 选择。
- 窗口固定为 `[t−25000, t+25000)` 微秒，训练、验证与最终评测完全一致。边界窗口不足 50 ms 时排除，并记录样本 ID。
- DSEC 个别局部 RGB 时间间隔不符合 50 ms；涉及不连续间隔的四帧 block 被排除，后续 frame index 和 phase 保持原样。输出 metadata 记录异常间隔及排除的样本 ID。
- RGB、事件和检测框使用 dsec-det 的 `left_distorted_event` 图像平面；不单独对事件应用 `rectify_map`。RGB resize 到 `448 × 896`，事件 resize 到 `512 × 1024`，使用相同归一化视场。水平翻转同步作用于 RGB、事件、活跃 mask 和框。
- Teacher 的训练库存包含无标注关键帧；最终检测评测仅保留有效 GT 的目标，与现有 COCO 指标语义一致。当前帧 dataset 设 `prediction_frames=0`，继续复用现有 evaluator 的 GT 和指标计算。

## 训练、运行记录与恢复

配置入口为 `configs/teacher.yaml`、`configs/teacher_detector.yaml`。路径沿用 `$Work`：DSEC 为 `$Work/DSEC`，DINO 权重为 `$Work/models/dino_world/dinov2_vitb14_reg4_pretrain.pth`。按实际位置修改配置即可。

在 Delta 检查空闲设备与一次真实输入的显存峰值后启动。两个任务可以分配到不同空卡；仅在已确认总显存足够时把二者放到同一卡。脚本没有自动选卡或抢占其他任务的行为。

```bash
export Work=/data3/hzh
python scripts/run_teacher_experiment.py \
  --output-dir "$Work/outputs/v3_teacher_experiment" \
  --teacher-gpu 3 --detector-gpu 3
```

远程长跑应通过已有持久终端或 `nohup` 启动上述命令。脚本并发启动两个训练子进程，把每个进程的命令、PID、启动时间、最近 validation 进度、退出码与失败原因原子写入 `status.json`。进程状态来自 `Popen.poll()`；日志文件存在或启动成功不代表训练结束。一项训练失败时，另一项继续运行，已完成 checkpoint 保留。

输出目录结构：

```text
v3_teacher_experiment/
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

每个训练子目录保存各自的 CSV。Teacher 与 detector 的曲线汇入同一个 [SwanLab 本地看板](swanlab.md)。Teacher 的 `best.ckpt` 选择 phase-zero validation 总对齐损失最低的状态，detector 的 `best.ckpt` 选择 phase-zero validation AP 最高的状态。`last.ckpt` 保存完整模型、optimizer、scheduler 和训练进度，用于恢复。

默认拒绝重用已有实验目录。恢复已停止且有 `last.ckpt` 的实验：

```bash
python scripts/run_teacher_experiment.py \
  --output-dir "$Work/outputs/v3_teacher_experiment" \
  --teacher-gpu 3 --detector-gpu 3 --resume
```

恢复前检查记录中的子进程 PID 与 Linux start ticks，任何子进程仍存活时拒绝重复启动。已经验证完成 20 epochs 的训练会跳过；未完成训练恢复自己的 `last.ckpt`，保留原优化器、batch 与数据协议。若中断发生在第一次 checkpoint 保存之前，脚本要求新实验目录，不会擅自覆盖旧输出。

两个训练都成功退出、`last.ckpt` 确认达到第 20 个 epoch 且保留 `best.ckpt` 后，脚本自动按顺序执行完整 val 和 test 检测评测。它只有在两项训练和两项评测全部成功后才写入 `status: completed`。

## 训练后的检测体检

```bash
CUDA_VISIBLE_DEVICES=3 python -m foresight.evaluate_teacher \
  --config configs/teacher.yaml \
  --teacher-checkpoint "$Work/outputs/v3_teacher_experiment/teacher/checkpoints/best.ckpt" \
  --detector-checkpoint "$Work/outputs/v3_teacher_experiment/detector/checkpoints/best.ckpt" \
  --split val --output "$Work/outputs/v3_teacher_experiment/metrics_val.json"
```

`--split test` 对应测试集。正式结果不设置 `--max-samples`。每个 split 在相同目标样本和同一冻结检测头上计算四个变体：

| 变体 | 输入 detector 的 feature | 用途 |
| --- | --- | --- |
| `teacher_raw` | 中心事件窗口生成的完整 teacher feature | 本次要求的主要当前帧检测结果 |
| `dino_current` | 真实当前 RGB 的 DINO feature | 检测头的当前帧 RGB 参照 |
| `anchor_persistence` | 最近的 phase-zero RGB feature | 稀疏 RGB persistence 参照 |
| `teacher_active_anchor` | 活跃 patch 用 teacher，其余 patch 用最近 phase-zero RGB | v3 文档要求的静态区补回体检 |

报告包含整体与四个 phase 的 COCO AP/AP50/AP75、尺度 AP、样本和 GT 数，以及 sample-ID digest、teacher checkpoint epoch/global step、全图与活跃区 feature L1。Phase 0 的 anchor 就是当前关键帧，因而 persistence 在这一相位等于真实 RGB；主要隐藏帧诊断需分别查看 +50/+100/+150 ms。隐藏相位的 hybrid 使用之前的关键帧，不读取目标 RGB 作为静态补全。

本实验尚未实现 Step 0 的 `预测 +200 ms 特征 → 线性插值` 世界模型基线，因此这些当前帧重建结果不单独证明连续时间 forecasting 增益。实际训练与评测是否完成，以实验目录内进程状态、完整 checkpoint 和最终指标文件为准。

## DINOv2 Event teacher 对照实验

`codex/event-teacher-dinov2` 从 RVT 实验提交 `ab0a79f` 开始，使用 `configs/teacher_dinov2.yaml` 检验预训练视觉骨干能否改善 Event 特征的检测保真度。原始 RVT teacher 的 test AP 为 3.52，同一冻结检测头在真实当前 RGB 上为 27.08，persistence 为 14.90；原始报告位于 Delta 的 `/data3/hzh/outputs/v3_teacher_20261130`。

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

训练继续使用 phase-zero 5 Hz 数据、中心 50 ms 窗口、20 epochs、原有全图与活跃区域损失、BF16、5% warmup 和 cosine schedule。Adapter 学习率为 `2e-4`，预训练 Transformer 学习率为 `2e-5`，逐 block activation checkpointing 限制显存。默认配置每卡 batch 为 8；多卡训练应相应减小每卡 batch，使 `每卡 batch × 卡数 × accumulation_steps` 保持为 8。两组学习率和完整架构随 checkpoint 保存。

复用原 detector 的运行方式：

```bash
export Work=/data3/hzh
python scripts/run_teacher_experiment.py \
  --teacher-config configs/teacher_dinov2.yaml \
  --detector-checkpoint "$Work/outputs/v3_teacher_20261130/detector/checkpoints/best.ckpt" \
  --teacher-gpu 0 \
  --output-dir "$Work/outputs/v3_teacher_dinov2_experiment"
```

此模式只训练新的 teacher。脚本核对复用 detector 的 best checkpoint 和同目录 last checkpoint，确认来源实验完成了 20 epochs；记录配置及 detector 文件 hash，恢复时拒绝更换这些输入。Teacher 完成后自动运行原有完整 val/test 四变体评测。多卡 teacher 使用逗号分隔的 GPU 列表，独立评测只使用列表中的第一张 GPU。

主要比较新旧 `teacher_raw`、`teacher_active_anchor` 的 AP 和三个隐藏 phase 的 AP；同时核对样本 digest、GT 数、DINO 参照与 persistence。该实验同时引入预训练 Transformer 和更大的编码器，结果用于判断这一组合是否有效，单轮结果不单独分离参数量与预训练的贡献。

2026-12-01 验证：CPU 全套测试 400 项通过，排除既有的 HDF5 spawn 测试；随后新增的隔离 CLI 回归通过。Delta 使用真实 DSEC、官方预训练权重完成 batch 8 的 BF16 前向/反向，确认全部可训练参数获得有限梯度且 RGB 监督权重不变；可训练参数为 87,065,984，三步探针最大 allocated 显存约 3.29 GiB。实际 Lightning 以四个数据 worker 完成三步训练、验证和 best/last 保存，再与旧 detector 完成 16 样本、四个相位、四个变体的评测接口检查。这些短运行不构成 AP 实验结果。正式 recipe 仍为单卡 batch 8、20 epochs、完整 train/val；GPU 0 启动后输出到 `/data3/hzh/outputs/v3_teacher_dinov2_20261201`，完成状态以该目录的 `status.json` 为准。
