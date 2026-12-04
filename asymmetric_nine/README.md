# 筛选的非对称九导联 · 200 目标解码

同一套九导在 17 块本人校准下，0.5 秒和 0.2 秒判别窗的最终准确率分别为 76.50% 和 51.01%。[17 块版与混合 21 导对照](../montage17/README.md)

两块本人校准，每个目标出现两次，共 400 个标记试次。默认解码器在 S6–S15 的 36,000 个留块试次中正确识别 **24,844 个目标（69.01%）**。关闭最后一步个人位置校正后，同一批试次答对 **24,743 个（68.73%）**。两者都从 40 个区域 × 5 个位置中直接输出一个目标。

| 同一批 S6–S15 试次，均为 0.5 秒判别窗 | 最终 200 选一 | 目标所在区域命中 | 给定真实区域后五选一 |
|---|---:|---:|---:|
| 原版 B，原九导 | 52.92% | 94.52% | 55.26% |
| 原版 B，换成筛选的九导 | 56.45% | 95.65% | 58.41% |
| 非对称九导，关闭个人位置校正 | 68.73% | 96.51% | 70.48% |
| **非对称九导，完整版** | **69.01%** | **96.49%** | **70.78%** |

“区域命中”从最终预测的目标读取区域编号。“给定真实区域后五选一”在模型输出全部 200 个分数后，取真实区域内的五个分数评估位置识别。推理时只需 EEG。按相同被试配对，仅更换导联使原版 B 提高 3.53 个百分点（95% t 区间 0.88～6.17）。固定新布局、来源数据和解码器后，个人校正贡献 0.28 个百分点（0.12～0.44），10 人中有 8 人提高。完整版比同布局原版 B 提高的 12.56 个百分点包括历史来源数据与算法的共同作用。位置识别仍是主要限制。真实区域已知时，完整版本识别上方目标为 82.17%，中心目标为 50.65%（各 7,200 次）。[汇总计数](results/group.csv) · [逐人成绩](results/subjects.csv) · [配对差值](results/paired.csv) · [逐位置成绩](results/positions.csv)

## 两块本人校准与论文算法的 14 块对照

同一批 S6–S15、0.5 秒判别窗、36,000 次物理测试试次，左侧九导完整版用 **每目标 2 次本人校准（共 400 次）** 答对 **24,844 次（69.01%）**。Ming 等人的原九导 FB‑TDCA 在仓库校准曲线的 **每目标 14 次（共 2,800 次）** 条件下答对 **24,437 次（67.88%）**。少用 2,400 次本人标记试次后，观察均值仍高 1.13 个百分点（多答对 407 次）。按十名被试配对，6 人提高、4 人降低，95% t 区间为 −1.76 至 +4.02 个百分点。[可复算的预算对照](results/calibration_budget_comparison.csv) · [从逐次预测核验](budget_comparison.py)

“达到 14 次的水平”描述上述离线样本的平均准确率。论文主实验使用 18 个物理块轮流留一块测试，14 次的数据点来自本仓库对作者算法的校准量复现。遍历 2–17 块，同一批十人的 FB‑TDCA 均值在 16 块时为 69.10%，与 69.01% 最接近。左九导另使用四名历史被试的 14,400 个带标签试次作模板，且电极布局与滤波可用范围均有差异。这项对照可以衡量新被试的标记负担，统计等效性仍需预先设定等效界值并另行检验。[论文方法](https://doi.org/10.34133/cbsystems.0555)

在仓库根目录运行 `python -m asymmetric_nine.budget_comparison` 即可核验全部 176 行配对结果。对照归档只取原校准曲线中 FB‑TDCA 在 S6–S15、0.5 秒下的最终预测，保留每目标 2 至 17 次校准的全部 16 档。预测数组按被试、校准块数、测试块、真实目标排列，块号、目标号和预测标签均从 1 起算。每次留出一块测试，取其后循环排列的相应数量物理块校准，17 块时按原始顺序拟合全部训练块。原归档 SHA-256 存在 NPZ 的 `source_archive_sha256` 字段，复算程序校验抽取后的 576,000 个预测标签。[预算对照预测](results/fbtdca_budget_reference.npz) · [原归档及生成协议](https://github.com/yuw36719-png/SSVEP/blob/4a066e6cff466969e8ca3fe2a618eef4cfc648f4/ssvep200_validation/calibration_curve/README.md)

## 电极和数据划分

原版 B 使用官方 MAT 的第 `22, 28, 29, 30, 32, 33, 34, 60, 64` 行。新版保留三个锚点 `32, 33, 34`，另选 `7, 12, 14, 19, 28, 57`。**输入按从小到大的一基行号排列**，即 `7, 12, 14, 19, 28, 32, 33, 34, 57`。图中新增六导的左右侧依据作者的补图 S11 和正文头皮图推定，复现实验以 MAT 行号为准。[选导记录](results/channel_selection.json) · [Ming 等人的原文与补充材料](https://doi.org/10.34133/cbsystems.0555)

![原版与筛选九导的位置对照，标出三个固定锚点和另外六个导联](results/montage.png)

- **开发**使用 S1–S5。在 25 对候选电极中，按已知区域内的五选一成绩逐步选取单侧六导，并在开发被试上确定融合权重和校正强度。
- **历史来源**使用 S2–S5 每人 18 块 × 200 个目标，共 14,400 个带标签试次，构建冻结解码流程所需的来源模板。400 次指每位新被试的个人校准量。
- **评估**使用 S6–S15，每人 18 个物理块。第 `k` 块测试时，只用本人第 `(k+1) % 18` 和 `(k+2) % 18` 块校准，块编号从 0 开始。每折输出 200 个预测，每个物理试次在测试中出现一次。
- **时间窗**从每个试次起点取 160 个采样点（250 Hz），在这段信号内独立双向滤波。前 35 点为视觉延迟，后 125 点为 0.5 秒判别窗。包含延迟共需约 640 毫秒的信号。接口余下的 25 点用末值填充。成绩来自离线回放，在线选键时间和准确率仍待测量。

## 解码流程

使用两次个人重复记录估计各目标的模板，并结合跨被试模板、区域内位置差异和空间滤波输出 200 个分数。完整版还在两块个人校准数据之间交叉预测，用带标签的预测拟合区域内五个位置的校正，强度固定为 0.5。消融对照复用相同电极、模板、来源被试和融合权重，只关闭这一步校正。[解码器](decoder.py) · [个人校正](correction.py) · [冻结权重](weights.json)

## 从官方 EEG 复现

从 Ming 等人发布的 `code&data.zip` 解压 `code&data/data/offline/S2.mat` 至 `S15.mat`。以下命令在仓库根目录、Python 3.13 环境中运行。第一条实验命令里，将 `../ming/code&data/data/offline` 换成实际 MAT 目录。工具核验官方 MAT 的 SHA-256，缓存只保存筛选的九行。[官方数据](https://figshare.com/s/c962d29d7752e27176be) · [数据许可 CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [源文件指纹](../ssvep200_validation/inputs.sha256)

```sh
python -m pip install -r s1_200/requirements.txt
python -m asymmetric_nine.cache --official "../ming/code&data/data/offline" --output "../asymmetric_cache" --subjects 2 3 4 5 6 7 8 9 10 11 12 13 14 15 --jobs 3
python -m asymmetric_nine.replay --cache "../asymmetric_cache" --jobs 4 --report "../asymmetric_replay.json"
python -m asymmetric_nine.report
```

`replay` 在每个测试块重新拟合，打乱校准与查询顺序，逐试次核对两种设置的 200 选一及给定区域的五选一，并抽查单个试次独立推理。`report` 可仅凭归档预测复算四行结果与配对统计。每个 NPZ 中，`rows` 是筛选九导的行号，`original_b` 和 `original_b_five` 来自上文列出的原九导。[逐试次预测](results/predictions/) · [发布版回放核验](results/replay.json)

## 对单个试次预测

`calibration_eeg` 的形状为 `[400, 9, 160]`，`target_ids` 取值为 0～199，`block_ids` 标记两个物理校准块，每块包含全部 200 个目标各一次。`query_eeg` 的形状为 `[1, 9, 160]`。三维 EEG 均按上文的电极顺序输入，并沿用官方数据的幅值单位与参考方式。独立使用解码器时，来源缓存只需 S2–S5。

```python
from asymmetric_nine import NineChannel400Decoder, ROWS
from asymmetric_nine.cache import preprocess

cal_raw, cal_bands = preprocess(calibration_eeg)
model = NineChannel400Decoder(
    cal_raw, cal_bands, target_ids,
    rows=ROWS, calibration_blocks=block_ids, donor_cache="../asymmetric_cache",
)
raw, bands = preprocess(query_eeg)
target = int(model.predict(raw, bands)[0])
region, position = divmod(target, 5)
```

位置编号 0～4 依次为右、下、左、上、中心。构造时传入 `personalize=False` 即可单独运行 68.73% 的对照。已拟合完整版时，`model.scores_both(raw, bands)` 依次返回关闭校正和开启校正的两组 200 类分数。
