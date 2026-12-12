# SwanLab 离线训练与本地看板

训练默认使用 [SwanLab 本地模式](https://docs.swanlab.cn/api/py-init.html)（`mode="local"`）。实验机无需连接公网、登录或设置 API Key。SDK 同时写入实验数据和本地看板索引，`mode="offline"` 只保存实验数据，不能直接用 `swanlab watch` 查看看板。训练期间无需常驻看板服务。

## 已有训练环境离线安装

项目依赖包含 `swanlab[dashboard]==0.10.7`，常规安装已包含配套的 SwanBoard。如果实验机已有项目的其他依赖，在与实验机操作系统、CPU 架构、Python 小版本匹配的联网环境准备完整 wheel 目录。

```bash
python -m pip wheel --wheel-dir swanlab-wheels 'swanlab[dashboard]==0.10.7'
```

把整个 `swanlab-wheels/` 复制到实验机，在训练用的 Python 环境执行。

```bash
python -m pip install --no-index --find-links ./swanlab-wheels 'swanlab[dashboard]==0.10.7'
python -m pytest -q tests/test_swanlab_logger.py
```

测试使用临时目录，检查离线曲线读回、空看板启动、并发写入、续训版本和非主进程行为，无需 DSEC 或 GPU。

## 启动一次，查看所有新实验

在训练使用的 Python 环境中进入仓库，设置与训练相同的 `Work`。以 Delta 为例，可以在第一次训练前启动看板。

```bash
export Work=/data3/hzh
python -m foresight.swanlab_watch
```

看板只监听服务器的 `127.0.0.1:5093`，可用 `--port` 改端口。需要断开 SSH 后继续运行时，在 tmux 中启动。浏览器所在电脑可用 SSH 转发端口。

```bash
ssh -N -L 5093:127.0.0.1:5093 Delta
```

打开[多实验曲线页](http://127.0.0.1:5093/charts)。在其他终端按原命令训练，保持相同的 `Work` 即可。项目首页和曲线页在可见时每 5 秒检查一次实验和曲线索引，有新增时自动刷新页面。已有曲线的数据点由 SwanBoard 持续更新。查看单次实验的详情时，页面不会因其他实验启动而重载。

各分支共用 `$Work/outputs/swanlog/`。即使指定不同的 `--output-dir`，曲线仍写入同一看板。旧分支未使用 `Work` 时默认写入仓库的 `outputs/swanlog/`。如需单独分组，在训练与看板两边设置相同的绝对路径，例如 `export FORESIGHT_SWANLAB_DIR="$HOME/experiments/swanlog"`。

看板读取该目录的 `runs.swanlab` 索引，不会递归合并散落在旧输出目录里的数据库。查看旧目录或导出的副本时，保留完整的 `swanlog/`，使用 `FORESIGHT_SWANLAB_DIR=/path/to/swanlog python -m foresight.swanlab_watch --port 5094`。SDK 提示的原生 `swanlab watch` 也能读取已有目录，新增实验需要手动刷新网页。

## 训练产物与续训

每次启动由全局 rank 0 写入一个实验，名称包含输出目录名、训练阶段和 CSV 版本号，例如 `v31_m1-predictor-v0` 对应 `logs/version_0/metrics.csv`。训练结束后的补充验证写入同一个实验。`--resume` 在原目录创建新版本，保留 Lightning 恢复后的 step，旧曲线也会保留。训练配置、CSV 和 checkpoint 仍放在各自的输出目录中。
