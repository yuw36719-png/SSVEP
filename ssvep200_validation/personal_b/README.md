# 原版 B 的九导个人模板优化

使用 GitHub 主分支 `da763778` 发布的原版 B、原九导和两块校准协议。在 S2–S15 的 **50,400** 条离线测试记录上，优化版的 200 类准确率达到 **61.60%**，原版 B 为 **53.53%**。同一批试次多识别对 **4,066 条**，14 人全部提高。以被试为配对单位，平均提高 **8.07 个百分点**（95% t 区间 5.91 至 10.23）。[逐人结果](results/subjects.csv) · [配对差](results/paired.csv) · [GitHub 原版 B](https://github.com/yuw36719-png/SSVEP/blob/da763778beb468b6f180ff6573f089d60ded7681/s1_200/migration.py)

| S2–S15，相同的 400 条本人校准 | 最终 200 类 | 40 个区域 | 给定正确区域的五选一 |
|---|---:|---:|---:|
| FB-TDCA | 44.03% | 93.54% | 46.04% |
| GitHub 原版 B | 53.53% | 95.18% | 55.51% |
| **优化版 B** | **61.60%** | **95.18%** | **63.90%** |

两版 B 在每条试次上选中的闪烁区域完全相同。给定真实区域的五选一提升 **8.39 个百分点**（按未舍入的值计算，95% 配对区间 6.32 至 10.47）。五个位置均有提高。右侧由 54.91% 升至 65.85%，左侧由 55.52% 升至 66.13%。中心位置仍最难，由 45.70% 升至 49.06%。开发被试 S1 从 75.22% 到 83.56%，单列于开发表。[分位置结果](results/positions.csv) · [总体结果](results/group.csv)

固定 S1 选定的混合比例，在 S2–S15 上逐一移除分支。只给 B 加重复试次空间滤波时为 **59.64%**，只加谐波空间模板时为 **59.46%**，两者合用为 **61.60%**。[同参数消融](results/template_ablation.csv)

![14 人的配对增益及五个位置的准确率](results/paired_accuracy.png)

## 模型与判别流程

- **硬件和个人数据。** 使用原版官方 MAT 的一基电极行号 **22、28、29、30、32、33、34、60、64**。每人每折只用自己的两个物理块，每块包含 200 个目标各一次。三种方法在测试时都从全部 200 个候选中给出一个预测。优化模型使用本人重复试次建立模板，所有参与者共用同一条评分规则。[仓库原协议](../README.md) · [Ming 数据的原始研究](https://doi.org/10.34133/cbsystems.0555)
- **保留区域判断。** 原版 B 根据同一人的跨频谐波响应给 200 个目标打分。使用最高分目标所属的闪烁区域作为第一步预测。新模型用两种九导 EEG 证据补充 B 在每个候选区域内的五个位置分数。[推理实现](../../s1_200/personal_b.py)
- **估计哪些差异可以重复。** 先用同一目标两次反应的差估计时空噪声，再用两次反应都出现的块内差异拟合空间滤波器。减弱五个位置共有的波形后，将查询与各位置的模板做归一化相关。[重复试次空间滤波](../../s1_200/b_repeat_spatial.py)
- **提取导联间的谐波信息。** 比较各通道在前六次谐波上的幅度及通道间相位差。跨相邻闪烁区域合并同一位置的模板，降低仅两次观测造成的波动。评分完全来自当前查询与个人模板的匹配。程序不拟合类别截距、方向偏置或基于校准误判的分数修正。[谐波空间模板](../../s1_200/b_topography.py)
- **选择和冻结。** 只在 S1 的 18 个留块折上比较 3 种模板、7 个非空组合及 4 个混合比例，共 28 个候选加原版 B。在距最高开发成绩 9/3,600 条以内优先使用较少分支，再按固定候选顺序选择。选出的比例为原 B 块内证据 0.35、两种新模板各 0.325。这个比例和电极适用于全部测试被试。每位受测者的模型只从自己的 400 个校准试次拟合。[全部开发成绩](results/s1_candidates.csv) · [冻结配置](../../s1_200/personal_b_choice.json)
- **验证范围。** S1 用于开发，S2–S15 用于检验已冻结的方法。各人的 18 个块都轮流只测试一次，测试块 k 的两块训练数据固定为循环顺序的 k+1 和 k+2。S2–S15 在仓库中已有历史离线结果。统计区间按 14 个被试的配对差计算，自由度为 13。原协议先独立双向滤波整段 185 点试次，再取第 35 至 159 点（零基），即 250 Hz 下 0.5 秒的响应窗。整段滤波可利用该窗之后的 25 个采样点，主表属于离线结果。

## 严格截止到响应窗末端的复核

在同一批 S2–S15 试次上，另将每条原始 EEG 先截到刺激开始后 160 点，再独立滤波。两个校准块和测试查询都按这个时限重建，只使用前 140 ms 的延迟和接下来 500 ms 的响应。所有选择沿用 S1 冻结配置。最早可取得这些样本的时刻约为刺激后 640 ms，未测实机运算与显示延迟。

| 仅用截止前的数据 | 原版 B | 优化版 B | 被试配对提升 |
|---|---:|---:|---:|
| 最终 200 类 | 53.30% | **61.25%** | +7.95 个百分点，95% 区间 5.77 至 10.13 |
| 给定区域的五选一 | 55.32% | **63.57%** | +8.25 个百分点，95% 区间 6.16 至 10.34 |
| 40 区域 | 95.15% | 95.15% | 0.00 个百分点 |

严格截止后多识别对 4,008 条，14 人均提高。已独立从原始九导重建并核对 14 人的原始前缀与五个滤波子带。抽样将截止以后的所有输入置为 NaN，预处理结果保持一致。[严格截止汇总](results/prefix/group.csv) · [逐人结果](results/prefix/subjects.csv) · [处理与核验](prefix_check.py)

## 直接调用

在仓库根目录以下列接口传入自己的九导校准和无标签查询。校准 EEG 为 `[400,9,185]`，五个子带为 `[5,400,9,185]`。目标标签范围为 0 至 199，两块各包含所有目标一次。顺序可以打乱，标签与块编号需要跟随试次。

```python
from s1_200.personal_b import PersonalB

reader = PersonalB.from_labelled(
    calibration_raw, calibration_bands, target_ids, physical_block_ids,
    channel_rows=(22, 28, 29, 30, 32, 33, 34, 60, 64),
)
predicted_target = reader.predict(query_raw, query_bands)
```

查询为 `[N,9,185]` 和 `[5,N,9,185]`，输出 N 个目标编号。单条查询可直接令 N=1。对 S1、S6、S15 的三个物理测试块重新打乱校准和查询顺序，600 条判定全部复现；从中抽取 9 条逐条调用也得到相同判断。[重放记录](results/inference_replay.json)

## 复现

依赖与 [原版 S1 实验](../../s1_200/README.md) 相同。运行目录为仓库根。只核对已提交的全部预测、历史 B/FB-TDCA 一致性并重算各表，可直接执行 `python -B ssvep200_validation/personal_b/verify.py`。

从官方 MAT 重新生成所有成绩，可以用下列 PowerShell 命令。工作目录保存的是每折分数矩阵；换数据或时间协议时应另指定工作目录。

```powershell
$d = 'ssvep200_validation/personal_b'
$cache = '../personal_b_original_cache'
$work = '../personal_b_work'
$data = '../ming/code&data/data/offline'
foreach ($exp in 'baseline','field','spatial','topography') {
    python -B "$d/run.py" --expert $exp --stage development --data $data --cache $cache --work $work
}
python -B "$d/selection.py" --stage select --work $work
foreach ($exp in 'baseline','spatial','topography') {
    python -B "$d/run.py" --expert $exp --stage evaluation --data $data --cache $cache --work $work
}
python -B "$d/selection.py" --stage archive --work $work
python -B "$d/selection.py" --stage ablate --work $work
python -B "$d/verify.py" --cache $cache --mat-dir $data
python -B "$d/replay.py" --cache $cache
python -B "$d/prefix_check.py" --cache $cache --jobs 5
```

主实验已逐项核对 15 份官方 MAT 的 SHA-256、90 个缓存数组和 270 份原实验分数矩阵。两个原方法各 54,000 条联合预测以及已知区域下的五选一结果均与历史分数一致。若保留原校准曲线分数，可另给核验程序传入 `--scores <原实验的scores目录>`。[原始数据核验](results/source_audit.json) · [预测归档与历史对照](results/verification.json)

