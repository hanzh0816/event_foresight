# Direct 四时距交叉评测

固定同一个历史截止时刻，将四组预测框分别与 +50、+100、+150、+200 ms 的标注计算 COCO AP 和 AP75。每个模型得到两张 4×4 表。**行是预测时距，列是 GT 时距**。例如第 2 行第 3 列用 +100 ms 的预测框评测 +150 ms 的标注。

## 交给内网 Agent 的提示词

```text
请在 event_foresight 的 codex/direct-forecasting 分支更新代码（git pull --ff-only），
阅读 docs/cross-horizon.md，在项目环境中运行 scripts.cross_horizon。
只做 val / all，使用下表中两次正式 Direct 评测的原始缓存，核对 predictor SHA 和样本清单。
不要重新推理、训练、改动缓存或上传工作台。

成功后请直接粘贴 git rev-parse --short HEAD 和完整 Markdown 输出。
保留标题、样本数、哈希、单位、两模型各自的 AP 与 AP75 四张 4×4 表，以及每列分差。
按下表复核两条 AP 对角线，并注明是否一致。请勿转置、截图或只给文件路径。
若缺少缓存、版本不符或评分失败，写明受影响的实验、缺失项或报错，未得到的结果填 NA。
```

## 选择已有结果

在 `evaluate_direct` 打印的 `Completed` 目录中查找 `val/metrics.json`。单独评测 val 时，文件就在该目录下。正式结果的 `mode` 为 `direct`，`max_samples` 为空。两份 val 清单的 SHA-256 前缀均为 `61ed01227038`，各含 7,722 个起点。

| 实验 | 配置 | predictor SHA-256 前缀 | +50 ms AP | +100 ms AP | +150 ms AP | +200 ms AP |
|---|---|---|---:|---:|---:|---:|
| `261215-v3.1-B1-direct` | `direct_rgb.yaml` | `4806008fe160` | 31.318 | 27.638 | 22.809 | 19.409 |
| `261215-v3.1-M1-direct` | `direct_m1.yaml` | `2e1762b96e3c` | 33.195 | 30.220 | 26.860 | 23.068 |

每个划分须保留 `metrics.json`、`inventory.json` 和 `h1_predictions.json` 至 `h4_predictions.json`。工作台导出的 `dashboard-import.json` 没有逐帧预测框，无法据此计算非对角线。

## 运行

在仓库根目录执行，将两个时间戳分别替换为上表对应的目录。可以直接传入各自的 `val/` 子目录。使用项目 Python 环境和 CPU 即可，默认从 `$Work/DSEC` 读取时间戳和 `tracks.npy`，其他数据目录可用 `--data-root` 指定。

```bash
B1_RUN="$Work/outputs/direct_rgb/eval_direct/both/full-<B1时间戳>"
M1_RUN="$Work/outputs/direct_m1/eval_direct/both/full-<M1时间戳>"
python -m scripts.cross_horizon --input-dir "$B1_RUN" "$M1_RUN" --split val --subset all
```

进度写入 stderr，成功后 stdout 输出可直接复制的 Markdown。比较多个模型时，脚本要求样本清单、冻结编码器、检测头和精度一致。如需单独分析运动分组，可选 `--subset high_motion` 或 `--subset nonuniform`，沿用原分组，不随预测时距改变。

## 计分和判断

脚本按 `sample_id = 序列:截止帧` 匹配同一历史，核对预测原本对应的目标帧。交叉计算时只在内存副本中将 `target_id` 改为同一序列的「截止帧 + GT 步数」，保留原框、类别、置信度及空检测。每个格子用原评测器在整个分组上计算，不重用特征误差。对角线逐项与原 `metrics.json` 中的 AP、AP75 核对，容差为 0–1 标度下的 `1e-6`。表内分数按 0–100 显示。

固定一列比较四行，尤其关注 +150 和 +200 ms 的 GT。每列分差为对角线分数减去该列其余三行的最高分。正数表示请求正确时距时该列得分最高。分差接近零时，需检查相邻时距的预测是否过于相似，或目标在相邻帧间移动太少。

例如 +200 ms 预测在 +150 ms 的 GT 列胜过 +150 ms 预测，可能提示预测位置滞后。分类、漏检和置信度排序也能改变 AP。判断是否真的滞后，还需沿真实轨迹比较预测中心的有符号误差。
