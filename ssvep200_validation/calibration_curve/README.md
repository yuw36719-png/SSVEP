# 200 目标九导校准曲线

使用 Ming 等人的离线 EEG，对 15 名被试分别在每目标 2 至 17 次校准下拟合 B 和 FB-TDCA，逐个整数次数实测。主要窗长 0.5 秒，次要窗长 0.2 秒。S1 为开发被试。组均值和区间使用其余 14 名被试 S2–S15，各人权重相等。[论文与原始数据出处](../README.md)

![两个窗长下 S2–S15 与 S1 的校准曲线以及被试内配对均差](results/calibration_curve.png)

## B 的优势区间

表内数值均为每目标校准次数。组均差定义为同一人的 B 准确率减去 FB-TDCA 准确率，再对 14 人取平均。将两个窗长的 32 个配对比较一起按 Bonferroni 校正，给出族置信水平 95% 的 t 区间。区间含零表示在这一精度下领先方向仍有不确定性。S1 一列为单人的实测差值。

| 判别窗 | 组均差为正 | 同时区间支持 B 领先 | 同时区间含零 | 同时区间支持 FB-TDCA 领先 | S1 的 B 更高 |
|---|---|---|---|---|---|
| 0.5 秒 | 2–6 | 2–3 | 4–9 | 10–17 | 2–6 |
| 0.2 秒 | 2–3 | 2 | 3–5 | 6–17 | 2–3 |

## S2–S15 组均值

| 每目标校准次数 | 0.5 秒 B | 0.5 秒 FB-TDCA | 差值（百分点） | 0.2 秒 B | 0.2 秒 FB-TDCA | 差值（百分点） |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 53.53% | 44.03% | +9.50 | 30.46% | 26.38% | +4.08 |
| 3 | 56.17% | 50.02% | +6.14 | 32.27% | 30.99% | +1.28 |
| 4 | 57.59% | 53.99% | +3.60 | 33.34% | 34.03% | -0.68 |
| 5 | 58.31% | 56.75% | +1.56 | 34.09% | 36.13% | -2.04 |
| 6 | 59.22% | 58.75% | +0.47 | 34.85% | 37.93% | -3.09 |
| 7 | 59.74% | 60.53% | -0.80 | 35.24% | 39.80% | -4.56 |
| 8 | 59.96% | 61.96% | -2.00 | 35.40% | 41.09% | -5.69 |
| 9 | 60.20% | 63.30% | -3.10 | 35.74% | 41.92% | -6.17 |
| 10 | 60.45% | 64.34% | -3.90 | 35.91% | 43.01% | -7.10 |
| 11 | 60.64% | 65.34% | -4.70 | 36.24% | 43.77% | -7.53 |
| 12 | 60.89% | 66.19% | -5.31 | 36.51% | 44.55% | -8.04 |
| 13 | 61.26% | 66.90% | -5.64 | 36.65% | 45.23% | -8.57 |
| 14 | 61.37% | 67.61% | -6.24 | 36.84% | 45.95% | -9.11 |
| 15 | 61.73% | 68.27% | -6.54 | 37.15% | 46.70% | -9.55 |
| 16 | 62.04% | 68.91% | -6.86 | 37.32% | 47.20% | -9.88 |
| 17 | 62.40% | 69.55% | -7.15 | 37.61% | 47.90% | -10.29 |

## S1 单人结果

| 每目标校准次数 | 0.5 秒 B | 0.5 秒 FB-TDCA | 差值（百分点） | 0.2 秒 B | 0.2 秒 FB-TDCA | 差值（百分点） |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 75.22% | 64.25% | +10.97 | 52.78% | 46.50% | +6.28 |
| 3 | 77.14% | 71.28% | +5.86 | 55.94% | 54.56% | +1.39 |
| 4 | 79.11% | 75.58% | +3.53 | 56.64% | 58.36% | -1.72 |
| 5 | 79.69% | 78.75% | +0.94 | 58.06% | 62.08% | -4.03 |
| 6 | 79.81% | 79.56% | +0.25 | 58.47% | 63.67% | -5.19 |
| 7 | 79.89% | 81.50% | -1.61 | 59.92% | 65.33% | -5.42 |
| 8 | 80.03% | 82.42% | -2.39 | 59.69% | 67.50% | -7.81 |
| 9 | 80.36% | 83.75% | -3.39 | 60.50% | 68.61% | -8.11 |
| 10 | 80.47% | 84.14% | -3.67 | 60.75% | 69.22% | -8.47 |
| 11 | 80.44% | 85.14% | -4.69 | 60.97% | 69.97% | -9.00 |
| 12 | 80.42% | 85.67% | -5.25 | 61.14% | 71.28% | -10.14 |
| 13 | 80.44% | 86.58% | -6.14 | 61.11% | 71.53% | -10.42 |
| 14 | 80.61% | 86.89% | -6.28 | 61.36% | 72.44% | -11.08 |
| 15 | 81.00% | 87.53% | -6.53 | 61.31% | 73.06% | -11.75 |
| 16 | 81.03% | 88.14% | -7.11 | 61.58% | 73.61% | -12.03 |
| 17 | 81.33% | 88.53% | -7.19 | 61.67% | 74.08% | -12.42 |

## 试次与划分

每人 18 个物理块，每块含 200 个目标各一次。留出第 k 块测试，每目标校准 n 次时，两种方法都用其后循环排列的 n 块训练。不同 n 的训练集合逐级包含；n=17 按作者的原始块序计算。每个被试、每个窗长、每个校准次数均覆盖同一批 3,600 个测试试次。所有预算和窗长合计 8,640 个配对评估折，来自 54,000 个不同的物理试次。沿用 S1 整试次双向滤波。优势区间对应这一确定的分块方案和离线任务。

DGX 使用 ARM CPU、Python 3.12.3 和冻结的 NumPy/SciPy 算法完成 S1 的 576 折及其余 7,278 折。另保留先前在 Windows、Python 3.13.15 下完成的 786 个非 S1 折。对 S2–S15 各人在两档窗长、两次校准的第一个测试块重新拟合，两台机器的两种方法预测逐行一致。[跨平台核对](cross_host_check.json) · [Windows 已完成折及文件摘要](windows_completed_folds.csv)

## 结果文件

[组均值、逐点与同时区间、提高人数](results/group.csv) · [逐被试成绩](results/subjects.csv) · [逐折正确数](results/folds.csv) · [优势区间表](results/advantage_ranges.csv) · [运行协议](protocol.json)

逐试次预测存放在 NPZ 中。数组 `predictions` 的轴依次为被试、校准次数、判别窗、测试块、真实目标、方法。相应的坐标数组包含轴标签。目标和预测类别均从 1 开始。核验脚本从 1,728,000 行等价的配对预测重算成绩和置信区间，并与之前发布的 576 个端点折逐行对照。[逐试次预测](results/predictions.npz) · [验收计数](results/verification.json)

## 完整 200 类分数矩阵

每位被试一个 ZIP，内含 576 个折文件。每折保存测试块、训练块、窗长以及两种方法各自的 200×200 分数矩阵，行对应真实目标，列对应候选目标。全部附件合计 8,640 折、17,280 个矩阵。所有折的逐行最大得分预测均已与公开预测文件核对。[15 个附件的 SHA-256 清单](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/fold-score-checksums.sha256)

[S1](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S01.zip) · [S2](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S02.zip) · [S3](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S03.zip) · [S4](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S04.zip) · [S5](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S05.zip) · [S6](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S06.zip) · [S7](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S07.zip) · [S8](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S08.zip) · [S9](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S09.zip) · [S10](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S10.zip) · [S11](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S11.zip) · [S12](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S12.zip) · [S13](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S13.zip) · [S14](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S14.zip) · [S15](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-calibration-v1.2.0/ssvep200-fold-scores-S15.zip)

核验某一份 ZIP 时，指定对应被试编号，例如 S1：

~~~sh
python -B ssvep200_validation/calibration_curve/verify_curve.py ssvep200_validation/calibration_curve/results --repo . --subject 1 --score-archive ssvep200-fold-scores-S01.zip
~~~

## 复现

以下命令均从仓库根目录执行。使用 Python 3.13，原始 EEG 和 SHA-256 见前一版验证说明。第一条核验命令可直接使用公开预测。后续命令从作者离线原始数据开始重新拟合。

~~~sh
python -m pip install -r s1_200/requirements.txt
python -B ssvep200_validation/calibration_curve/verify_curve.py ssvep200_validation/calibration_curve/results --repo .
python -B ssvep200_validation/calibration_curve/run_curve.py --source s1_200 --data "../ming/code&data/data/offline" --inputs ssvep200_validation/inputs.sha256 --output ../ssvep200_curve --jobs 4
python -B ssvep200_validation/calibration_curve/summarize.py --output ../ssvep200_curve --repo .
python -B ssvep200_validation/calibration_curve/verify_curve.py ../ssvep200_curve/results --repo .
~~~

如需重新绘图，在绘图环境安装 Matplotlib 后运行下列命令。

~~~sh
python ssvep200_validation/calibration_curve/plot_curve.py ../ssvep200_curve/results
~~~
