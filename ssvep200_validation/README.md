# 200 目标九导离线验证

比较同位置跨频回归 B 与 Ming 等人的 FB-TDCA。两种方法始终在同一人的同一测试块上，从全部 200 个候选目标中选择一个。S1 用于方法开发，S2–S15 用于检验冻结的 B 在其他人身上的表现，每位被试各自校准。

| 被试与每目标校准数 | 判别窗 | B 准确率 | FB-TDCA 准确率 | B 减 FB-TDCA（百分点） |
|---|---:|---:|---:|---:|
| S2–S15，2 次 | 0.5 秒 | 53.53% | 44.03% | +9.50 |
| S2–S15，2 次 | 0.2 秒 | 30.46% | 26.38% | +4.08 |
| S1，17 次 | 0.5 秒 | 81.33% | 88.53% | −7.19 |
| S1，17 次 | 0.2 秒 | 61.67% | 74.08% | −12.42 |

两次校准时，两个窗长均有 14/14 名验证被试提高。以每人的配对差计算 t 区间，自由度为 13，95% 区间分别为 7.27～11.73 和 3.00～5.15 个百分点。17 次校准仅评估了 S1，FB-TDCA 在两个窗长下均领先全部 18 个测试块。[14 人汇总](two_calibrations/group.csv) · [逐人成绩](two_calibrations/subjects.csv) · [S1 的 17 次校准结果](s1_17_calibrations/summary.csv)

### 数据与划分

EEG 来自 Gege Ming、Weihua Pei、Sen Tian、Xiaogang Chen、Xiaorong Gao 和 Yijun Wang 发布的频率–相位–空间编码数据。结果表、预测和分数矩阵是从其离线 EEG 计算得到的衍生结果。作者发布项采用 CC BY 4.0。[论文](https://doi.org/10.34133/cbsystems.0555) · [官方数据](https://figshare.com/s/c962d29d7752e27176be) · [输入文件 SHA-256](inputs.sha256) · [数据许可](https://creativecommons.org/licenses/by/4.0/)

每人 18 个物理块，每块含 200 个目标各一次。两次校准用测试块后循环排列的两块训练，17 次校准用其余全部块训练。两个窗长复用同一批物理试次。训练与测试在同一被试内按块隔离。预处理沿用 S1 的整试次双向滤波和 35 点视觉延迟，成绩用于离线评估。[原 S1 协议](../s1_200/README.md)

### 查看与核对成绩

两组结果目录各含逐折 `folds.csv` 和逐试次 `predictions.csv`。预测表每行同时列出真实目标、B 预测和 FB-TDCA 预测，目标编号从 1 到 200。S2–S15 共有 100,800 行（含两个窗长），S1 有 7,200 行。[S2–S15 逐试次预测](two_calibrations/predictions.csv) · [S1 逐试次预测](s1_17_calibrations/predictions.csv)

Release 的 `ssvep200-fold-scores.zip` 含两组实验的 540 个逐折文件，以及用于核对评分入口的 2 个 S1 两次校准文件。每个 NPZ 含 `adapted` 和 `fb_tdca` 两个 200×200 分数矩阵，每一行对应一个测试试次，列对应候选目标。行、列均按官方目标顺序排列。下列命令从仓库根目录运行，按行取最大得分类别并核对两份公开预测表。[下载分数矩阵](https://github.com/yuw36719-png/SSVEP/releases/download/ssvep200-validation-v1.1.0/ssvep200-fold-scores.zip)

~~~sh
python -m pip install -r s1_200/requirements.txt
python -B ssvep200_validation/verify_scores.py path/to/ssvep200-fold-scores.zip
~~~

### 从官方 EEG 重新拟合

使用 Python 3.13 和上面的固定依赖。下载官方 `code&data.zip`，解压 `code&data/data/offline` 至示例路径 `../ming/code&data/data/offline`，保留官方 ZIP 用于核对原始成员。先运行已有的 S1 入口，生成九导缓存、S1 两次校准参考分数和 17 次校准 FB-TDCA 参考分数。以下命令均从仓库根目录运行。

~~~sh
python -B s1_200/reproduce.py --source-mat "../ming/code&data/data/offline/S1.mat"
python -B ssvep200_validation/run_cohort.py --source s1_200 --reference s1_200/runs/s1_v1 --data "../ming/code&data/data/offline" --archive "../ming/code&data.zip" --output ../ssvep200_two --jobs 4
python -B ssvep200_validation/run_s1_17.py --source s1_200 --reference s1_200/runs/s1_v1 --cache s1_200/data_cache --output ../ssvep200_s1_17 --jobs 2
~~~

第一份扩展脚本先把 S1 第一个测试块在两个窗长的分数与原 S1 入口对照，再运行 S2–S15。第二份脚本逐折拟合 S1 的 17 次校准 B，并读入同折已验收的 FB-TDCA 分数。生成的 CSV 与对应参考目录使用相同文件名。内存较少时可将 `--jobs` 改为 1。
