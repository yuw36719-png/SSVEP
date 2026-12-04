# SSVEP 离线解码论文主结果

本仓库提供两个独立实验的源码、参考成绩和核验入口。三通道实验使用 Wang Benchmark 与 BETA 的 40 类任务。200 目标实验使用 Ming 等人的离线 EEG，包括原版 B、左侧非对称九导和左右混合 21 导。两个实验各自安装依赖。

## 200 目标 · 左侧九导与混合 21 导

每名测试者用 17 块（3,400 次）本人标记试次校准，留 1 块测试。下表是完整解码器在 S6–S15 同一批 36,000 个试次上的最终 200 类准确率。

| 电极布局 | 判别窗 | 最终 200 类准确率 |
|---|---:|---:|
| 左侧九导，三根固定枕部电极加六根左侧电极 | 0.5 秒 | **76.50%**（27,541/36,000） |
| 左侧九导 | 0.2 秒 | **51.01%**（18,362/36,000） |
| 混合 21 导，13 左、1 中、7 右 | 0.5 秒 | **83.01%**（29,884/36,000） |

在 0.5 秒窗口下，混合 21 导比左侧九导多判对 2,343 次，10 名测试者均提高。完整模型、冻结权重、逐试次预测和原始 EEG 重放命令集中在同一目录。[17 块实验与复现指南](montage17/README.md) · [电极排布图](montage17/selection/mixed21.png) · [逐人成绩](montage17/results/subjects.csv)

固定论文的 **FB‑TDCA** 算法、21 导、0.5 秒和每目标 17 次校准，仅更换电极布局。在未参与选导的 S6–S15 上，论文原布局为 **80.84%**，混合布局为 **82.11%**，多答对 458/36,000 次（+1.27 个百分点，按人配对的 95% 区间 +0.27 至 +2.27）。按论文的全部 15 人统计，两者分别为 **81.37%** 和 **82.68%**。[论文算法的布局对照与复算](montage17/paper_comparison/README.md)

## 200 目标 · 两块本人校准的九导版本

| 版本 | 每人 400 次校准、0.5 秒判别窗下的最终 200 类准确率 |
|---|---|
| [原版 B](s1_200/README.md) | 原九导，整试次离线滤波。开发被试 S1 为 **75.22%**，[S2–S15 的 14 人均值](ssvep200_validation/README.md)为 **53.53%**。 |
| [筛选的非对称九导](asymmetric_nine/README.md) | 保留三个锚点，另选同侧六导。S6–S15 仅使用判别截止前的信号，完整版为 **69.01%**，去掉个人位置校正为 **68.73%**。 |

在相同的十名被试、分块和信号截止时间下，原版 B 使用原九导为 **52.92%**，仅更换为筛选九导后为 **56.45%**。完整版还使用了四名历史被试的模板。[同条件对照与逐试次核验](asymmetric_nine/README.md)

在同一批 S6–S15 的 0.5 秒试次上，**左侧九导每目标校准 2 次（共 400 次）为 69.01%**，本地复现的论文原九导 **FB‑TDCA 每目标校准 14 次（共 2,800 次）为 67.88%**。左侧九导少用 2,400 次本人标记试次，样本均值高 1.13 个百分点（按人配对的 95% 区间 −1.76 至 +4.02）。14 次是仓库复现曲线上的数据点。[预算对照、历史模板与滤波条件](asymmetric_nine/README.md#两块本人校准与论文算法的-14-块对照)

## 原版实验与参考成绩

| 实验 | 主要结果 | 复现范围 |
|---|---|---|
| 三通道、0.5 秒、每类一次目标校准 | Wang 确认集 28 人，无 G 版 69.40%，OS-SSVEP 63.18%；BETA 70 人，60.85% 与 52.85% | 从 EEG 和冻结的来源权重生成两套逐试次预测，再按被试配对生成论文表。[两行主表](results/three_channel_main.csv) |
| 200 目标、S1 九通道、每类两次校准 | 同位置迁移方法在 0.5 / 0.2 秒为 75.22% / 52.78%，同预算 FB-TDCA 为 64.25% / 46.50% | 从作者的官方 S1.mat 重新拟合，生成六种主条件及八种三因素组合在两档窗长下的结果。[28 行参考表](s1_200/expected/全部条件成绩.csv) |
| 200 目标、S2–S15 九通道、每类两次校准 | 0.5 / 0.2 秒下 B 比同条件 FB-TDCA 平均提高 9.50 / 4.08 个百分点，两个窗长均有 14/14 人提高 | [14 人汇总、逐人结果与复现](ssvep200_validation/README.md) |
| 200 目标、S1 九通道、每类 17 次校准 | 0.5 / 0.2 秒下 B 为 81.33% / 61.67%，FB-TDCA 为 88.53% / 74.08% | [17 次校准配对成绩](ssvep200_validation/s1_17_calibrations/summary.csv) |
| 200 目标、全体 15 人、每类 2–17 次校准 | 两种方法均逐点拟合，提供 S2–S15 的配对均差与同时区间，S1 单列 | [完整性能曲线与优势区间](ssvep200_validation/calibration_curve/README.md) |

## 三通道实验

输入包括 Wang 和 BETA 的官方 MAT、这项研究的冻结权重附件，以及两份固定版本的作者依赖。两个上游获取工具会逐文件验证 SHA-256。请下载下方的权重 ZIP，解压到仓库外的目录（示例中为 `../weights`）；其下应直接包含 `nog_weights/` 和 `os_weights/`。无 G 解码使用 40 份来源编码器权重，OS 使用 9 份 L23 确认折权重。附件 SHA-256 为 `036114f2d2669176606d6d8ac489f2d301cdaa157e8f6a66f0daf67b364c3bce`。[下载三通道冻结权重 ZIP](https://github.com/yuw36719-png/SSVEP/releases/download/paper-results-v1.0.0/ssvep-three-channel-weights.zip) · [无 G 输入与权重说明](three_channel/decoder/README.md) · [OS 作者代码与确认流程](three_channel/os_eeg/README.md)

以下命令从仓库根目录运行。请在三通道专用 Python 3.13 环境中执行。第一步安装软件依赖；CUDA 用户按本机设备安装匹配的 PyTorch 构建。复算全体需要 Wang 35 人、BETA 70 人，OS 的经典分支也会读取各折来源被试的 EEG。如果已经有官方数据，可以跳过两个 EEG 下载命令。[Wang 和 BETA 下载页](https://bci.med.tsinghua.edu.cn/download.html)

~~~sh
python -m pip install -r three_channel/requirements.txt
python three_channel/decoder/prepare_assets.py mssame --download --out ../upstream/mssame
python three_channel/os_eeg/prepare_author.py --download --out ../upstream/os_ssvep
python three_channel/decoder/fetch_data.py wang --people all --data ../eeg
python three_channel/decoder/fetch_data.py beta --people all --data ../eeg
python -B three_channel/reproduce_main.py --data ../eeg --weights ../weights --mssame ../upstream/mssame --os-author ../upstream/os_ssvep --workers 4 --out ../three_channel_run
~~~

使用 NVIDIA CUDA 处理 OS 神经分支时，可在最后一行加 `--os-device cuda`。结果位于 `../three_channel_run/main_results.json`。若某阶段中断，可用对应子目录的命令单独重做该阶段，之后运行 `three_channel/comparison/replay_os.py` 汇总两套已算预测。Wang 的七名选导开发被试不进入配对确认表。Wang 其余 28 人曾作为来源被试参与选导模型拟合；确认阶段各折的目标被试从该折的来源训练中留出。两队列的配对差分别为 **+6.21 [5.02, 7.49]** 和 **+8.00 [7.16, 8.84]** 个百分点，方括号为按被试重采样的逐项 95% 区间。无 G 是历史结果字段 `B_noG`；早期含 G 的 B 有不同的成绩。每个队列中的比较均为回顾性离线评估。[选导、逐键核对与配对统计](three_channel/comparison/README.md)

## S1 的 200 目标实验

按作者论文给出的 Figshare 分享项取得 `code&data.zip`，从中取 `code&data/data/offline/S1.mat`。该实验使用独立 Python 3.13 环境和自己的数值库版本。进入 `s1_200` 后运行以下两条命令，替换最后一项文件路径。[论文作者数据](https://figshare.com/s/c962d29d7752e27176be) · [实验协议和运行指南](s1_200/README.md)

~~~sh
python -m pip install -r requirements.txt
python -B reproduce.py --source-mat "path/to/S1.mat"
~~~

中文论文表生成在 `runs/s1_v1/paper/全部条件成绩.csv`，验收报告为 `reproduction_check.json`。两档时间窗及所有方法共用 S1 的 3,600 个物理试次，实验沿用整试次双向滤波。ITR 是离线公式换算结果。

## 独立核验与材料来源

三通道实验的完整复算使用逐人的实际 EEG 窗，并在读取时核对窗内样本、刺激频率和相位的指纹。另用两位 S01 的完整官方 MAT 检查了无 G 原始数据入口，并用 BETA S01 原始 MAT 检查了 OS 目标端。原 S1 实验直接使用官方离线 S1.mat。新增 S2–S15 实验逐人使用相应的官方离线 MAT。[200 目标扩展验证](ssvep200_validation/README.md) [本次本地验收](results/verification.json)

三通道的 49 个冻结权重随版本发布，解码器逐文件校验指纹。研究源码的许可见仓库根目录。数据获取及使用以各作者发布项为准，第三方实现的固定版本和出处见各实验说明。[冻结权重下载](https://github.com/yuw36719-png/SSVEP/releases/download/paper-results-v1.0.0/ssvep-three-channel-weights.zip) · [仓库许可证](LICENSE)
