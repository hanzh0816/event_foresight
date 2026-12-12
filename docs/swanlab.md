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

测试使用临时目录，检查离线看板读回、续训版本和非主进程行为，无需 DSEC 或 GPU。

## 查看一个训练目录

默认日志目录是 `<output_dir>/swanlog/`。训练启动并生成该目录后，在实验机上运行以下命令，将路径换成实际输出目录。

```bash
swanlab watch /path/to/output_dir/swanlog --host 127.0.0.1 --port 5092
```

在浏览器所在电脑上转发端口，例如使用 SSH 别名 `Delta`。

```bash
ssh -N -L 5092:127.0.0.1:5092 Delta
```

打开 [http://127.0.0.1:5092](http://127.0.0.1:5092)。也可以在训练结束后复制整个 `swanlog/` 到安装了相同版本的电脑，直接运行上面的看板命令。保留 `runs.swanlab` 数据库和每次运行的子目录。

## 跨实验对比与续训

要把多组实验放在同一个看板，先在各次训练的环境中设置同一个绝对路径，例如 `export FORESIGHT_SWANLAB_DIR="$HOME/experiments/swanlog"`，然后按原命令训练。查看时运行 `swanlab watch "$FORESIGHT_SWANLAB_DIR" --host 127.0.0.1 --port 5092`。该变量仅改变 SwanLab 的存储位置。默认独立目录下的已有实验不会自动合并。

每次启动由全局 rank 0 写入一个实验，名称包含输出目录名、训练阶段和 CSV 版本号，例如 `v31_m1-predictor-v0` 对应 `logs/version_0/metrics.csv`。训练结束后的补充验证写入同一个实验。`--resume` 在原目录创建新版本，保留 Lightning 恢复后的 step，旧曲线也会保留。训练配置、CSV 和 checkpoint 仍放在各自的输出目录中。
