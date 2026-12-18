# M1-Direct SSL 的两组 P1 实验

两组各从同一份单窗 Event SSL 权重开始训练，分别与 `direct_m1_ssl.yaml` 比较。保持四个时距、样本、优化器和冻结检测头一致，首轮不叠加改动。每份训练 YAML 同时用于独立评测。

| 脚本参数 | 配置 | 工作台实验名 |
|---|---|---|
| `guided_keys` | [direct_m1_ssl_guided_keys.yaml](../configs/direct_m1_ssl_guided_keys.yaml) | `261218-v3.1-M1-direct-ssl-guided-keys` |
| `change` | [direct_m1_ssl_change.yaml](../configs/direct_m1_ssl_change.yaml) | `261218-v3.1-M1-direct-ssl-change` |

## 实验一 · Event 引导 RGB 注意力

检验同位置的历史事件信息能否帮助未来 query 选择 RGB 特征。在启用 Event 的第 $l$ 层，使用原有投影生成两个模态的 Key 和 Value，在施加 3D RoPE 之前计算

$$
K'_R = K_R + \alpha_l K_E .
$$

RGB 注意力用 $K'_R$ 做匹配，读取原有 $V_R$。接下来的 Event 注意力复用原始 $K_E,V_E$，保持原有的 $\tanh(\gamma_l)$ 残差系数。每路 K/V 每层只投影一次。8 层各增加一个初始化为 0 的可学习标量，初始输出与原结构在相同权重下等价。只对齐相同历史时间戳、相同网格的 token，仍按观测截止时刻裁剪可见历史。现有四帧和四窗满足这一条件。

`model.predictor.event_guided_keys: true` 启用该结构，损失沿用原有四档平均 SmoothL1。验证记录中的 `metadata.event_key_alpha` 按层号给出系数。系数变化可以检查参数是否更新，单看数值无法确定该路径对 AP 的贡献。

## 实验二 · 相邻未来时刻的特征差分监督

沿用原有双路注意力。令 $h=1,2,3,4$ 对应 +50、+100、+150、+200 ms。模型从同一历史独立预测四张特征图。用冻结 DINO 提取真实目标 $Z_h$，按相邻未来时刻计算

$$
L_{\rm change} = \frac{1}{3}\sum_{h=1}^3
\operatorname{SmoothL1}_{0.1}
(\hat Z_{h+1}-\hat Z_h, Z_{h+1}-Z_h),
\qquad
L_{\rm total}=L_{\rm prediction}+0.1 L_{\rm change}.
$$

三段均在 FP32 中求差，梯度同时回传到两端。观测末帧不参与差分。各段对样本、patch 和通道取平均。差分只用于训练及验证损失，推理仍可单独查询。特征变化包含可见性和外观变化，无法直接解释为光流。

`optimization.change_weight` 默认为 0，本轮取 0.1 作为初始试验值，尚未调参。原损失和差分损失共用 `smooth_l1_beta: 0.1`。训练和验证分别记录未加权的 `train_change_loss` 与 `val_change_loss`，验证文件使用 `metrics.change_loss`。

## 训练与评测

在 `codex/direct-event-ssl` 分支的仓库根目录执行。依赖与 [Direct 训练协议](direct-forecasting.md) 相同，环境变量 `Work` 指向运行根目录。两组都需要以下已有数据和权重。

- `$Work/DSEC`
- `$Work/models/dino_world/dinov2_vitb14_reg4_pretrain.pth`
- `$Work/outputs/v31_detector/checkpoints/best.ckpt`
- `$Work/outputs/v31_event_ssl_pretrain/checkpoints/best.ckpt`

预训练只初始化 RVT-S、FPN 和 Event 输出投影，并继续联合训练。预测器与融合层随机初始化。DINOv2 和检测头冻结，检测头只参与验证选点与独立评测。两组均无 Event Decoder，无未来 Event 输入或辅助标签。

### 1. 测试与短测

```bash
python -m pytest -q tests/test_event_guided_keys.py tests/test_direct_ssl.py \
  tests/test_direct_p1.py tests/test_direct_training.py tests/test_direct_evaluation.py \
  tests/test_dino_world.py tests/test_v31_training.py tests/test_parallel_evaluation.py
python -m scripts.direct_p1 guided_keys smoke
python -m scripts.direct_p1 change smoke
```

短测使用独立的 `$Work/outputs/smoke-direct_m1_ssl_<variant>-<时间戳>`。每卡批量仍为 8，训练 2 个优化步，验证每卡 2 批，训练 DataLoader 用 2 个 worker。随后从短测的 `last.ckpt` 重新加载，在 val 前 16 个共同起点运行 Direct 评测。短测不导出工作台结果。检查训练损失有限、`metrics_val.json` 中的新增字段及 `eval/metrics.json` 的四档结果。

### 2. 两次独立训练

```bash
python -m scripts.direct_p1 guided_keys run
python -m scripts.direct_p1 change run
```

脚本沿用全部可见 GPU，无需 torchrun。默认每卡 8 个起点、16 个 worker、累积 1 步，8 卡时全局批量 64。采用 40 轮、种子 42、BF16、预测器学习率 1e-4、Event 编码器学习率 2e-4。两组使用相同资源。若用 4 卡，在两组的 `smoke` 和 `run` 命令末尾均加 `--accumulation-steps 2`，维持全局批量 64。该参数只写入临时子配置，实际配方保存在各训练目录的 `config_train.yaml`。

`run` 顺序调用 `foresight.train`、`foresight.evaluate_direct` 和 `foresight.export_dashboard`。训练按 val 全集四档平均 AP 最高保存 `best.ckpt`。完整评测读取该权重，逐个划分汇总全部 GPU 的预测，输出 24 条结果。脚本只生成导入文件，不上传。

只训练时将 `run` 换成 `train`。已有正式训练产物时，按需要选择以下命令，第二组把 `guided_keys` 换成 `change`。训练已经完成时仅执行 `evaluate`。

```bash
python -m scripts.direct_p1 guided_keys resume
python -m scripts.direct_p1 guided_keys evaluate
```

`resume` 从本组 `last.ckpt` 恢复完整训练配方，保持原 GPU 数。不要从其他模型的下游 checkpoint 续训。评测使用原始 YAML 和训练好的权重。每次完整评测写入新的 `$Work/outputs/direct_m1_ssl_<variant>/eval_direct/both/full-<时间戳>/`。

### 3. 返回内容与判据

- 返回分支、提交、测试结果、两组短测结果、实际 GPU 数、每卡批量、累积步数、训练轮数与预训练权重来源。若有失败，附上命令和首个错误。
- 每组返回完整的 `p1.md` 和 `dashboard-import.json`。前者可直接粘贴，后者供工作台导入。保留 `val/metrics.json`、`test/metrics.json` 和预测缓存。若内网无法传文件，贴出两份 Markdown 并给出导入文件路径。
- 检查每组 val/test 分别有 7,722/9,520 个共同起点。每个划分含四时距、全集、高动态和非匀速 Top 20%。Markdown 中 AP 与 AR 为 0–100，L1 保留原单位，JSON 中 AP 与 AR 为 0–1。
- 分别对照已有的 `261217-v3.1-M1-direct-ssl`。主要观察 +150 与 +200 ms 全集平均 AP，另报四档均值、+50 ms、AP75、AR100、小目标 AP、前景 L1 和两个运动子集。对照 test 全集四档平均 AP 24.835，远期平均 AP 22.665。先按 val 比较，再用 test 检查结果是否一致。一次训练的小幅差异不能排除随机波动。
- 这两组检验融合和差分监督各自的贡献。四窗 SSL 与新融合的交互、未见时距泛化需要独立实验。
