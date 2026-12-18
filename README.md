# Event Foresight v3.1

用历史 RGB 与事件预测 DSEC 下一时刻的 DINOv2 特征，再用共享冻结检测头评测未来目标检测。默认间隔 50 ms，四帧历史；模型由冻结 DINOv2、RVT-S 和 8 层双路 Cross-Attention 预测器组成。B1/M1/M2 可以直接开始自监督训练，无需先训练或加载检测头。

**[Direct Forecasting 训练与评测](docs/direct-forecasting.md)** 提供 RGB-only 的 B1-Direct 和 RGB＋Event 的 M1-Direct。四个独立查询共享截至同一时刻的历史，分别预测 +50、+100、+150、+200 ms。运行 `python -m foresight.train --config configs/direct_rgb.yaml` 或 `python -m foresight.train --config configs/direct_m1.yaml`。这两份配置默认加载共享检测头做验证。

在 M1-Direct 上比较 [Event SSL 初始化与辅助监督](docs/direct-forecasting.md#event-ssl) 时，使用 `configs/direct_m1_ssl.yaml` 和 `configs/direct_m1_ssl_aux.yaml`。两者都从第一阶段的 Event SSL 权重开始训练，共用 Direct 评测入口。

[Direct P1 实验](docs/direct-p1.md)分别检验 Event 引导的 RGB 注意力与相邻未来时刻的特征差分监督。两组都从单窗 Event SSL 开始，沿用 Direct 评测与工作台导出入口。

本分支新训练的 SmoothL1 默认 β=0.1，恢复训练沿用 checkpoint 中的配置。历史单步 M1 消融见[训练与验证说明](docs/m1-beta01.md)。

实现以项目 v3.1 设计为准。架构、监督、消融与验证记录见 [docs/v31.md](docs/v31.md)。2026-11-27 的实现已完成真实 DSEC 的 batch 1/3 BF16 前向、反向与因果性检查。2026-11-28 用合成特征对比完整 K/V＋mask 与可见 K/V 前缀，8 层 M2 predictor 的前向＋反向耗时下降约 58%–60%；不含 DINO、RVT 和数据读取。其他训练效率调整仅完成静态审查；未启动训练或评测 AP。

## 安装、权重与数据

在每台训练服务器设置 `Work`，指向存放数据、权重和训练产物的根目录。变量名区分大小写。请将示例中的 `/absolute/path/to/work` 换成实际的绝对路径。

```bash
export Work=/absolute/path/to/work
python -m pip install -e '.[event,test]'
mkdir -p "$Work/models/dino_world"
curl -fL --retry 3 -C - \
  'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth' \
  -o "$Work/models/dino_world/dinov2_vitb14_reg4_pretrain.pth"
```

已有该权重时无需重新下载。模型严格加载本地官方 `dinov2_vitb14_reg4_pretrain.pth`；不自动下载。编码器去掉 CLS/register tokens，使用最后层经 LayerNorm 的 768 维 patch 特征，无 PCA。

配置统一使用 `$Work/DSEC`、`$Work/models/` 和 `$Work/outputs/`。保持这组子目录布局时，切换服务器只需修改 `Work`；目录不同则调整 YAML 中对应后缀。事件配置继承 RGB predictor 配置。数据需要 DSEC detection 已映射到左事件相机坐标的 `images/left/distorted`、`images/timestamps.txt`、`object_detections/left/tracks.npy`，以及 `events/left/events.h5`。具体坐标与目录约定见 [输入数据](docs/v31.md#输入数据与时间边界)。

默认配置要求 `Work` 是非空绝对路径，未设置时会报错。YAML 和命令行中的运行路径支持 `$Work`、`${Work}`；不带根目录的相对路径也从 `Work` 解析，绝对路径可直接使用。`--config` 仍相对代码仓库，`extends` 相对当前 YAML，详细规则见 [配置与训练预算](docs/v31.md#配置与训练预算)。旧仓库中的 `outputs/` 不会自动迁移。

## 训练与评测

[Direct Forecasting](docs/direct-forecasting.md) 沿用训练配置，一次查询四个时距。B1-Direct 将下例中的 `direct_m1` 换为 `direct_rgb`。

```bash
python -m foresight.evaluate_direct --config configs/direct_m1.yaml \
  --ckpt "$Work/outputs/direct_m1/checkpoints/best.ckpt"
```

[四时距交叉评测与内网 Agent 提示词](docs/cross-horizon.md) 可直接用已有预测框计算 4×4 的 AP 和 AP75 矩阵，无需加载权重。

[DSEC 四步 rollout 评测](docs/rollout-evaluation.md) 每次指定一份推理配置和预测器权重，默认一次完成 val、test 的 +50、+100、+150、+200 ms 和三个运动分组。单独评测真实帧检测上界时使用 `python -m foresight.evaluate_rollout --upper-bound`。

```bash
python -m foresight.evaluate_rollout --config configs/evaluate_m1_beta01.yaml \
  --ckpt "$Work/outputs/v31_m1_beta01/checkpoints/best.ckpt"
```

Direct、Rollout 和真实帧上界共用一个导出命令。将 `RUN_DIR` 设为评测结束时 `Completed` 打印的目录，`EXPERIMENT_NAME` 设为工作台实验名。命令从 `metrics.json` 读取预测方式，生成 `$RUN_DIR/dashboard-import.json`。

```bash
python -m foresight.export_dashboard --input-dir "$RUN_DIR" --experiment-name "$EXPERIMENT_NAME"
```

在仓库目录运行。完整 Event-RGB 模型 M2 直接启动：

```bash
CUDA_VISIBLE_DEVICES=0 python -m foresight.train \
  --config configs/event_predictor.yaml
```

M2 联合训练 RVT、Event neck 和 predictor，DINOv2 冻结；监督来自未来特征预测和历史 Event-RGB 对齐损失。默认 `model.detector_checkpoint: null`，不加载检测头、不计算 AP。`best.ckpt` 按验证预测损失 `val_feature_loss` 选择，`best_foreground.ckpt` 按前景 latent L1 选择。`last.ckpt` 每轮验证后独立覆盖保存，不依赖 best 是否改善；关闭验证时在每个 epoch 结束保存，用于恢复训练。

RGB 基线 B1 和无对齐辅助的消融 M1 分别启动：

```bash
CUDA_VISIBLE_DEVICES=0 python -m foresight.train \
  --config configs/predictor.yaml

CUDA_VISIBLE_DEVICES=0 python -m foresight.train \
  --config configs/event_no_align.yaml
```

三组相互独立，M2 不需要 B1 权重。配置分别保存到 `$Work/outputs/v31_b1`、`$Work/outputs/v31_m1`、`$Work/outputs/v31_m2`。默认每卡 batch 1、40 epochs，`optimization.accumulation_steps: 1`，不开启梯度累积。只有显存无法容纳所需的每卡 batch 时，才降低每卡 batch 并手动开启累积。当前继续使用原来目标帧有有效检测框的样本集合，数据加载仍需 `tracks.npy`；检测框用于筛选窗口和统计前景指标，不进入 predictor 的训练 loss。

共享检测头使用真实 RGB 的冻结 DINO 特征和检测标注独立训练：

```bash
CUDA_VISIBLE_DEVICES=0 python -m foresight.train \
  --config configs/detector.yaml
```

检测头任务只创建冻结 encoder 和 detector，只解码目标图像；样本集合与检测标注保持原样。默认每卡 batch 4、累积 1 步、40 epochs，最佳权重保存为 `$Work/outputs/v31_detector/checkpoints/best.ckpt`。它与 predictor 训练相互独立，可分配不同 GPU 同时训练。上面的 `0` 为卡号示例，需替换为实际分配的 GPU。

实验设置写在 YAML 中：`data` 管理默认 batch 和 workers，`timing` 指定可选的自定义时间，`optimization` 管理学习率、累积和训练预算，`model` 管理结构及权重路径。新训练可以用 `--batch-size 4` 覆盖每卡 batch，实际值写入训练目录的 `config_train.yaml` 中的 `data.batch_size`。不传则使用 YAML 默认值；`--resume` 沿用 checkpoint 中的 batch，不能同时传 `--batch-size`，恢复后的配置保存为 `config_resume.yaml`。

默认时间由调用层一次性准备并显式传入模型，不额外检查时间值；自定义时间在模型外校验，见[时间边界](docs/v31.md#输入数据与时间边界)。训练命令接受 `--config`、`--batch-size`、`--resume` 和 `--output-dir`。恢复沿用 checkpoint 配方；当前只接受 `event-foresight-v31-training-v2`，旧训练 checkpoint 不再兼容。官方 DINOv2 预训练权重继续使用。字段说明与恢复方式见 [配置与训练预算](docs/v31.md#配置与训练预算)。

训练默认用 SwanLab 本地模式记录曲线，无需联网或登录。各实验共用 `$Work/outputs/swanlog/`。在服务器运行一次 `python -m foresight.swanlab_watch`，打开[曲线页](http://127.0.0.1:5093/charts)即可自动看到新增实验。主要指标以 `monitor/` 开头，分项以 `details/` 开头。参见[离线安装、访问看板与跨实验对比](docs/swanlab.md)和[训练指标说明](docs/v31.md#训练日志)。

predictor 与检测头都完成后，用同一个冻结头评测：

```bash
CUDA_VISIBLE_DEVICES=0 python -m foresight.evaluate \
  --config configs/evaluate_event.yaml
```

`configs/evaluate_event.yaml` 已指定 M2 predictor 权重、共享检测头和结果路径；B1 使用 `configs/evaluate_rgb.yaml`。调整 YAML 的 `evaluation` 部分可选择 split、事件干预、预测步数和子集，临时结果路径可用 `--output` 覆盖。需要在 predictor 训练期间验证 AP 时，见 [可选 AP 验证](docs/v31.md#共享检测头与-checkpoint)。

评测输出 COCO AP/AR、类别 AP、分区域 latent 指标、样本清单及预测框。AP 使用 0 到 1 的数值，框坐标对应原图 `640×480`。多步 rollout、高动态子集和独立图片推理的用法见 [评测与推理](docs/v31.md#评测与推理)。

### M1 beta=0.1 的 Event 编码器尺寸

本项目沿用原有的 RVT-S 名称，将加宽版称为 RVT-M，在此基础上加深第 3、4 阶段的版本称为 RVT-L。参数量包含 RVT、FPN 和 768 维投影。三档都输出 `32×64×768` 的 Event 特征。

| 尺寸 | 四级通道 | 每级 Block-SA / Grid-SA 的组数 | FPN 通道 | Event 参数量 | 训练配置 |
|---|---|---|---:|---:|---|
| RVT-S | 48/96/192/384 | 1/1/1/1 | 256 | 8.37 M | [原版](configs/event_no_align_beta01.yaml) |
| RVT-M | 96/192/384/768 | 1/1/1/1 | 512 | 32.93 M | [8 卡](configs/event_no_align_rvt_m_8gpu.yaml) |
| RVT-L | 96/192/384/768 | 1/1/2/2 | 512 | 50.66 M | [8 卡](configs/event_no_align_rvt_l_8gpu.yaml) |

M 和 L 均从头训练 40 epochs，继承 M1 的 `smooth_l1_beta=0.1`、`align_weight=0` 和 8 层 predictor。两份新配置按 **8 卡 × 每卡 4 个样本 × 累积 2 步 = 64** 设置。训练自动使用全部可见 GPU，改用 4 卡时将 `optimization.accumulation_steps` 改为 4 即可保持总 batch 64。

设置好 `Work` 后，选 `m` 或 `l` 运行。训练按 `val_feature_loss` 选择各自的 `best.ckpt`。独立评测共用冻结的 `v31_detector`，使用完整 val/test、原始匹配事件和单步预测。

```bash
size=m  # RVT-L 使用 size=l
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m foresight.train \
  --config "configs/event_no_align_rvt_${size}_8gpu.yaml"

CUDA_VISIBLE_DEVICES=0 python -m foresight.evaluate \
  --config "configs/evaluate_m1_rvt_${size}.yaml"
CUDA_VISIBLE_DEVICES=0 python -m foresight.evaluate \
  --config "configs/evaluate_m1_rvt_${size}_test.yaml"
```

训练目录为 `$Work/outputs/v31_m1_rvt_${size}/`，评测结果分别写入同级的 `v31_m1_rvt_${size}_val.json` 和 `v31_m1_rvt_${size}_test.json`。

## 文件入口

- [模型与服务器交接说明](docs/v31.md)：结构、配置、因果边界、恢复与待验证项目；模块位置见[代码结构](docs/v31.md#代码结构与来源)。
- [Event 表征调研](docs/event-representation-survey.md)：相关文献。
- [上游来源](foresight/vendor/SOURCES.json)、[检测模块许可证](foresight/models/detection/APACHE-LICENSE)：保留的第三方代码来源与许可。

权重、数据和 `$Work/outputs/` 不提交到 Git。
