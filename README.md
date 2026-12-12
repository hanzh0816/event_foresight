# Event Foresight

基于 DINO-Foresight 的 RGB 未来目标检测基线：四张历史 RGB → DINOv2 → PCA → Predictor → inverse PCA → Detector。

输入为四张按时间排序、间隔约 50ms 的 640×480 图片，预处理至 448×896；预测未来 50ms 的目标，输出原图坐标下的检测框、类别和分数。

## 安装与权重

将 `/absolute/path/to/work` 换成实际的绝对路径。训练和看板需指定相同的 `Work`。

```bash
export Work=/absolute/path/to/work
python -m pip install -e '.[test]'
python scripts/link_checkpoints.py
```

运行需要 CUDA。默认权重目录为 `$Work/models/event_foresight/`，包含 `dinof.pt`、`detector.pt` 和 `assets.json`；`checkpoints` 通过软链接访问它们。使用其他目录时，先准备好这些文件，再建立链接：

```bash
python scripts/link_checkpoints.py --root /path/to/checkpoints
```

DSEC 数据根目录由 `configs/*.yaml` 的 `data.root` 指定。默认的 `detector.yaml` 和 `predictor.yaml` 使用 `$Work/DSEC`。配置中的普通相对路径依旧按仓库根目录解析。

## DSEC 数据检查

完整 RGB/Event 检查需要额外安装 HDF5 读取依赖：`python -m pip install -e '.[event]'`。

搬运数据后，先在安装了本项目依赖的 Python 环境中检查完整 train/val/test：

```bash
python scripts/check_dsec.py --data-root /path/to/DSEC
# 可选：保存 JSON 报告（路径放在 DSEC 之外）
python scripts/check_dsec.py --data-root /path/to/DSEC --output outputs/dsec_check.json
```

默认检查 RGB + Event：逐序列检查文件、所有 RGB 帧是否存在且非空、时间戳、检测标注、曝光时间、HDF5 结构及全部有效窗口的事件覆盖，并抽样解码图片和事件。使用项目默认 40 帧历史、4 帧输入、50ms 预测协议，检查固定的 41/6/12 个序列，不读取子集 manifest。输出 `train/eval/test=PASS/FAIL` 和有效窗口数；训练检查包含 train 和 val，eval 对应 val。通过退出码为 `0`，数据缺失或无效为 `1`。

追加 `--deep` 可解码全部 PNG、分块扫描全部事件并校验时间索引，适合检查传输损坏；耗时取决于数据量。200ms 实验追加 `--event-window-us 200000`；仅跑 RGB 时用 `--rgb-only`。Event 检查要求曝光文件齐全，以保持曝光结束时刻对齐协议。脚本只检查数据，不加载模型权重或使用 GPU。

## 推理与评估

四图推理不需要标签或未来图像：

```bash
CUDA_VISIBLE_DEVICES=3 python -m foresight.infer \
  --images frame0.png frame1.png frame2.png frame3.png \
  --output outputs/prediction.json
```

评估默认使用官方 Predictor 和已有 RGB Detector：

```bash
CUDA_VISIBLE_DEVICES=3 python -m foresight.evaluate \
  --split val --data-root "$Work/DSEC" \
  --output outputs/rgb_val.json
```

可用 `--manifest configs/val600.json` 评估固定子集，或用 `--max-samples 8` 快速检查。指标 JSON 使用 0–1 数值，同时导出各样本预测。

评估和推理均支持 `--checkpoint <Detector checkpoint>`；替换 Predictor 时使用 `--predictor-checkpoint <Predictor checkpoint>`。

## 训练

`foresight.train` 将各实验的曲线统一写入 `$Work/outputs/swanlog/`。运行一次 `python -m foresight.swanlab_watch`，即可自动查看新实验。各输出目录保留原始 CSV 指标。无需公网或登录。启动看板、离线安装和跨实验对比见 [SwanLab 使用说明](docs/swanlab.md)。

默认冻结 Encoder/PCA/Predictor，仅训练检测头。已有 RGB Detector 用于初始化；从头训练时将 `model.detector_checkpoint` 设为 `null`。

```bash
CUDA_VISIBLE_DEVICES=3,5 python -m foresight.train \
  --stage detector --config configs/detector.yaml
```

可选的 Predictor 训练冻结 Encoder/PCA，以真实未来 RGB 特征为目标：

```bash
CUDA_VISIBLE_DEVICES=3,5 python -m foresight.train \
  --stage predictor --config configs/predictor.yaml
```

训练自动使用全部可见 GPU。`data.batch_size` 为每卡 batch，有效 batch 为每卡 batch × GPU 数 × `accumulation_steps`。默认将 CSV、配置和 checkpoint 保存到 `$Work/outputs/<stage>_<time>/`。

恢复同阶段训练：

```bash
CUDA_VISIBLE_DEVICES=3,5 python -m foresight.train --stage detector \
  --resume "$Work/outputs/detector_RUN/checkpoints/last.ckpt"
```

`--resume` 恢复模型、优化器、调度器和训练步数，不接受导入的 `dinof.pt`/`detector.pt`。保持原 GPU 数和 batch 设置；epoch 中途恢复可能重读该轮开头的样本。

使用训练后的 Predictor 训练检测头时，在配置中设置 `model.predictor_checkpoint`。

## 开发

`main` 保持 RGB 基线，新实验使用独立分支：

```bash
python -m pytest -q
git checkout main
git checkout -b codex/experiment-name
```

权重和 `outputs/` 不提交到 Git。上游来源与许可证见 [SOURCES.json](foresight/vendor/SOURCES.json) 和 `foresight/vendor/`。

## Event Encoder（本分支）

E2 将 DINOv2 的输入投影改成 10 通道，微调整个 Encoder，用当前配对 RGB 的 PCA 特征做 SmoothL1 对齐。每个时刻使用曝光结束前 50ms 的事件，正负极性各 5 个等宽 bin；PCA、RGB Teacher、Predictor 和 Detector 均保持固定。推理只需要四段历史事件。

```bash
python -m pip install -e '.[event,test]'
CUDA_VISIBLE_DEVICES=3,5 python -m foresight.train --stage event
```

默认从 RGB 权重初始化，沿用固定 train6000/val600；两卡有效 batch 为 8。已有 E2 权重位于 `checkpoints/event/e2_7500.pt`，作为新训练初始化时加 `--init-from checkpoints/event/e2_7500.pt`。`--resume` 仅用于新项目产生的 Event 训练 checkpoint。

通过固定 Predictor/Detector 评估 Event-only 未来检测：

```bash
CUDA_VISIBLE_DEVICES=3 python -m foresight.evaluate --config configs/event.yaml \
  --encoder-checkpoint checkpoints/event/e2_7500.pt \
  --split val --output outputs/event_val.json
```

也可传入新训练的 `outputs/event_*/checkpoints/last.ckpt`。评估的事件分箱协议从 Encoder checkpoint 读取，避免配置与权重不匹配。

独立推理使用 `python -m foresight.infer_event --help`：输入含绝对微秒时间戳 `t`、原图坐标 `x/y` 和极性 `p` 的 NPZ，以及四个历史曝光结束时刻；不需要 RGB 或标签。旧实验权重可通过 `scripts/import_event_weights.py --source ... --output ...` 导出为新资产，优化器状态不迁入。

## 时间采样（本分支）

本分支基于 `codex/event-encoder`，只扩展每个历史时刻之前的事件窗口与分箱。五个桶按从早到晚排列，计数统一换算成等效 10ms 计数，再做 log/截断/resize；四个输入截止时刻与未来目标保持不变。

| 配置（`configs/`） | 窗口 | 桶宽，ms（从早到晚） |
|---|---:|---|
| `event_50ms_uniform.yaml` | 50ms | 10 / 10 / 10 / 10 / 10 |
| `event_50ms_recent_fine.yaml` | 50ms | 20 / 12 / 8 / 6 / 4 |
| `event_50ms_old_fine.yaml` | 50ms | 4 / 6 / 8 / 12 / 20 |
| `event_200ms_uniform.yaml` | 200ms | 40 / 40 / 40 / 40 / 40 |
| `event_200ms_recent_fine.yaml` | 200ms | 100 / 50 / 25 / 15 / 10 |

这些配置均从 E2-7500 初始化，重置优化器，训练 1500 次更新；两卡有效 batch 为 8。200ms 窗口之间存在重叠，并非四段互不相交的 200ms 事件。

```bash
CUDA_VISIBLE_DEVICES=3,5 python -m foresight.train --stage event \
  --config configs/event_200ms_recent_fine.yaml

CUDA_VISIBLE_DEVICES=3 python -m foresight.evaluate --config configs/event.yaml \
  --encoder-checkpoint checkpoints/event/200ms_recent_fine.pt \
  --split val --output outputs/event_200ms_val.json
```

`200ms_recent_fine.pt` 是迁入的已有权重。`configs/event_test600.json` 保留已使用过的 test 子集，可通过 `--split test --manifest configs/event_test600.json` 复测旧比较。
