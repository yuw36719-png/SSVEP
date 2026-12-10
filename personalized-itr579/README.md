# 579.55 bits/min 个体化目标 SSVEP 复现包

从 Ming 等人的原始脑电重训 25 个时间窗的全局与局部解码器，在每折校准数据上重选目标和停止策略，再回放留出的整块。首次运行会从作者 Figshare 下载数据。包内包括源码、依赖版本、数据指纹和逐试次验收基准。随包的预测仅在重训和评估完成后用于核对结果。

## Windows 或 Linux CPU

CPU 路径使用 64 位 Python 3.11。解压后在包含 `run.py` 的目录中执行。以下为 Windows PowerShell 命令。如果已将 Python 3.11 加入 PATH，也可将第一行的 `py -3.11` 换为该解释器的 `python`。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -Bu run.py --device cpu --workers 2
```

Linux CPU 使用 `python3.11 -m venv .venv`，后两行的解释器换成 `.venv/bin/python`。CPU 从头拟合的耗时取决于 BLAS、核数和内存。若发生内存不足，可用 `--workers 1` 减少第二阶段的校准并行度。

## DGX Spark / CUDA

项目精确复现的配置为 NVIDIA GB10、Python 3.12、PyTorch 2.11.0+cu130。系统需提供兼容的 NVIDIA 驱动。已有这一环境时可直接运行最后一行。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dgx.txt
.venv/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -Bu run.py --device cuda --workers 3
```

## 数据、恢复与输出

- 默认从作者 Figshare 下载约 2.92 GB，核对作者 ZIP 的 SHA-256，只解出离线的 15 个 MAT（约 2.31 GB），逐文件核对 SHA-256。训练会在本机生成约 4.57 GB 窗口分数。建议为数据与工作目录预留至少 12 GB，Python 环境和 CUDA 依赖另计。
- 单独下载并核验可运行 `python run.py --fetch-only`。已有作者 ZIP 可用 `python run.py --archive "路径/code&data.zip" --device cpu`。已有原始的 `S1.mat` 至 `S15.mat` 可用 `python run.py --data-dir "离线MAT目录" --device cuda --workers 3`。该目录应为原始归档的 `code&data/data/offline`。
- `--work-dir` 指定下载与训练所在目录，默认为 `work`。中断后使用同一命令可复用已完成的下载分块和被试×窗口。源码或数值环境变化时请使用新的工作目录。
- `work/<设备>/results/verification.json` 给出逐项验收。相邻的 `subjects.csv` 是逐人指标，`folds.csv` 是逐折选择及目标编号，`trials.csv.gz` 是逐试次真值、预测、目标数和停窗。各数值库和设备可能在边界试次上产生不同的预测或停窗，程序保留实测结果并返回差异计数。

## 如何判断成功

| 项目 | 归档基准 |
|---|---:|
| 被试 / 留出整块数 | 15 / 270 |
| 菜单内正确数 / 测试试次 | 20,761 / 21,420 |
| 组平均准确率 / 名义停窗 | 96.88% / 106.84 ms |
| 组平均名义离线 ITR | 579.5541368 bits/min |
| 菜单差异 / 缺失或多余试次 / 预测或停窗差异 | 0 / 0 / 0 |

程序输出 `PASS` 代表以上计数吻合且 ITR 与归档值相差小于 1e-7 bits/min。退出码 2 表示本次重算完成并发现差异，详见 `verification.json`。

运行入口固定评估 `fine_fused`。保留的原始 `protocol.json` 定义候选目标数和内层阈值，里面的 `primary` 字段描述早期对照实验。当前实际部署系数由 `reproduce.py` 的 `replay()` 设定，采用 0.22 局部分数、0.8 位置重排和 0.05 停止门限。

## 实验口径与来源

在 66 导、250 Hz 的 200 目标记录上，每人 18 块逐块留一。每折以剩余 17 块、3,400 次试次校准，选择该被试的指令集合。实际选中 40–160 类，逐折平均 79.33。名义窗从 20 ms 起，每 20 ms 检查一次，最迟 500 ms 输出。ITR 按人计算后平均，分母取 500 ms 提示与移视时间加平均名义窗。另计 140 ms 视觉偏移时为 470.71 bits/min，按实际一秒录制周期计为 351.39 bits/min。这些均为历史数据的离线结果。

Gege Ming、Weihua Pei、Sen Tian、Xiaogang Chen、Xiaorong Gao 和 Yijun Wang 提供了原始记录。数据由作者在 Figshare 标注为 CC BY 4.0，下载器保留 MAT 的原始字节。此目录的程序按仓库 Apache-2.0 许可发布。代码基于本项目的 579.55 Windows / DGX 复现实现；派生的评价指标与归档预测由本项目生成。[论文](https://doi.org/10.34133/cbsystems.0555) · [作者数据及 MATLAB](https://figshare.com/s/c962d29d7752e27176be) · [数据许可](https://creativecommons.org/licenses/by/4.0/) · [代码许可](LICENSE)

