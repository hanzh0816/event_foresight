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

训练和看板共用同一个 `Work`。实验产物按 `$Work/outputs/<实验名>/` 分开存放，所有实验的曲线统一写入同级的 **`$Work/outputs/swanlog/`**。指定 `--output-dir` 只改变该次训练的产物目录。

在训练服务器上激活项目环境并进入仓库。将下面的占位路径换成实际的绝对路径。若已设置 `Work`，直接执行第二行即可。可以在首次训练前启动看板。

```bash
export Work=/absolute/path/to/work
python -m foresight.swanlab_watch
```

看板只监听服务器的 `127.0.0.1:5093`，可用 `--port` 改端口。需要断开 SSH 后继续运行时，在 tmux 中启动。若在另一台电脑上打开浏览器，在该电脑执行以下命令，将 `user@host` 换成训练服务器的 SSH 地址或别名。

```bash
ssh -N -L 5093:127.0.0.1:5093 user@host
```

打开[多实验曲线页](http://127.0.0.1:5093/charts)。在其他终端按原命令训练，保持相同的 `Work` 即可。项目首页和曲线页在可见时每 5 秒检查一次实验和曲线索引，有新增时自动刷新页面。已有曲线的数据点由 SwanBoard 持续更新。查看单次实验的详情时，页面不会因其他实验启动而重载。

默认路径要求 `Work` 是非空绝对路径，变量名区分大小写。若要单独分组，可在训练和看板两边设置相同的 `FORESIGHT_SWANLAB_DIR`，例如 `export FORESIGHT_SWANLAB_DIR="$Work/outputs/ablation/swanlog"`。执行 `unset FORESIGHT_SWANLAB_DIR` 可恢复默认路径。

看板读取该目录的 `runs.swanlab` 索引，不会递归合并散落在旧输出目录里的数据库。查看旧目录或导出的副本时，保留完整的 `swanlog/`，使用 `FORESIGHT_SWANLAB_DIR=/path/to/swanlog python -m foresight.swanlab_watch --port 5094`。SDK 提示的原生 `swanlab watch` 也能读取已有目录，新增实验需要手动刷新网页。

## 训练产物与续训

每次启动由全局 rank 0 写入一个实验，名称包含输出目录名、训练阶段和 CSV 版本号，例如 `v31_m1-predictor-v0` 对应 `logs/version_0/metrics.csv`。训练结束后的补充验证写入同一个实验。`--resume` 在原目录创建新版本，保留 Lightning 恢复后的 step，旧曲线也会保留。训练配置、CSV 和 checkpoint 仍放在各自的输出目录中。
