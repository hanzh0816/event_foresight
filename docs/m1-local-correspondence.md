# M1 局部空间对应监督

以 M1 的 `SmoothL1(beta=0.1)` 为对照，检验预测特征对邻近历史 patch 的相对相似度能否改善下一帧检测。保持冻结 DINOv2、RVT/FPN、双路 predictor 和原有推理接口。只在计算训练损失和验证损失时使用下一帧真实 RGB，无新增可训练参数。

## 监督信号

四个并行预测分别使用自己的历史参照。对于目标 `z1, z2, z3, z4`，依次在 `z0, z1, z2, z3` 的 32×64 网格上取同位置的 3×3 邻域。角点有 4 个有效候选，边缘有 6 个，内部有 9 个。对第 i 个历史帧、位置 p 的每个有效邻居 j，计算

```text
score(x, j) = cosine(x[p], z_i[j]) / temperature
P_teacher   = softmax_j(score(z_{i+1}, j))
P_model     = softmax_j(score(prediction_{i+1}, j))
L_corr      = mean_{b,i,p} KL(P_teacher || P_model)
L_total     = SmoothL1(prediction, target, beta=0.1) + 0.01 * L_corr
```

[损失实现](../foresight/training/losses.py)只对余弦相似度分支做通道归一化。逐个偏移读取历史特征，堆叠标量相似度，屏蔽越界项，再用 FP32 计算 log-softmax 和 KL。历史和真实未来特征均停止梯度。梯度只经预测特征回传至 predictor 和 RVT/FPN。物体新出现、被遮挡或位移超出邻域时，真实相似度分布也可能无法反映运动方向。

[训练入口](../foresight/training/predictor.py)默认 `optimization.correspondence_weight=0`，旧配置跳过此项。新配置固定 `correspondence_temperature=0.1`、`correspondence_weight=0.01`。用 seed 42 从 DSEC train 抽取 8 个窗口，在随机初始化的 M1 上逐样本计算未加权 KL 与 SmoothL1 对预测特征的梯度 L2 范数比，范围为 5.88–6.91，中位数 6.57。首版按这个量级选择 0.01，初始化时加权项的梯度范数约为主项的 6.6%。训练期间权重保持不变。

## 训练和恢复

先按 [README](../README.md) 配置环境和绝对路径 `Work`。基础配置 [event_no_align_local_corr.yaml](../configs/event_no_align_local_corr.yaml) 继承 `event_no_align_beta01.yaml`，默认每卡 batch 1。正式配方 [event_no_align_local_corr_8gpu.yaml](../configs/event_no_align_local_corr_8gpu.yaml) 设为每卡 batch 8、16 workers，8 卡总 batch 64。沿用 40 epochs、BF16、seed 42、梯度累积 1、`align_weight=0` 及原学习率。两个配置共用输出目录，选择其一从头训练。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m foresight.train \
  --config configs/event_no_align_local_corr_8gpu.yaml
```

中断后用本实验自己的 `last.ckpt` 恢复。恢复会采用 checkpoint 内保存的配方，直接恢复旧 M1 会沿用旧损失。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m foresight.train \
  --config configs/event_no_align_local_corr_8gpu.yaml \
  --resume "$Work/outputs/v31_m1_local_corr/checkpoints/last.ckpt"
```

## 指标与评测

CSV 的 `train_correspondence_loss_step`、`train_correspondence_loss_epoch`、`val_correspondence_loss` 记录未加权 KL。`metrics_val.json` 中的 `prediction_loss` 为原始 SmoothL1，`correspondence_loss` 为未加权 KL，`total_loss` 包含加权项。与 M1 一致，`best.ckpt` 仍按四个预测的验证 SmoothL1（`val_feature_loss`）最低选择。

以下配置使用最后一个 +50 ms 预测、原始配对 RGB/Event、完整 val/test 和同一个共享冻结检测头 `$Work/outputs/v31_detector/checkpoints/best.ckpt`。比较两组的 AP、AP75、AR100 和前景 L1。

```bash
CUDA_VISIBLE_DEVICES=0 python -m foresight.evaluate --config configs/evaluate_m1_local_corr.yaml
CUDA_VISIBLE_DEVICES=0 python -m foresight.evaluate --config configs/evaluate_m1_local_corr_test.yaml
```

## 功能验证

2026-12-12 在 Delta 跑完 247 项测试。数值测试逐位置枚举有效邻域，核对 KL 的方向、平均方式、预测梯度和教师停梯度。训练测试覆盖不同大小的验证批次、主损失选模及与 M1 对照的配置一致性。

真实 DSEC 双卡 BF16/DDP 检查采用每卡 batch 1，训练 3 步后恢复到第 4 步，两次验证各用 4 个样本。总损失与加权公式一致，两个优化器参数组均有更新，冻结 DINO 的 176 个状态张量与官方权重逐项一致。尚未运行 8 卡 40 epoch 训练或正式检测评测。
