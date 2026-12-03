# 200 目标 SSVEP 的单被试九导离线实验

双块校准下优化后的 B 可通过本目录的 [PersonalB 接口](personal_b.py) 调用。原九导、0.5 秒、每目标两次校准时，在 S2–S15 上最终 200 类准确率为 61.60%。[同协议比较及复算命令](../ssvep200_validation/personal_b/README.md)

本目录从 Ming 等人公开数据的离线 S1.mat 重建两档窗长的 28 行成绩。每个条件有 3,600 个物理测试试次、18 个物理测试块和 200 个候选类别。两档窗长分别为 0.5 秒和 0.2 秒。

## 数据和环境

从作者 Figshare 数据发布页取得 code&data.zip。压缩包中的输入位于 code&data/data/offline/S1.mat。完整文件的 SHA-256 为 c57b2c90eb6fefcaa9b57c899a9ef4e9d47ab2577c8cf2712ab31001f26d86da。程序会校验原始文件，并按作者的九导索引提取 EEG。本仓库通过 --source-mat 接收读者下载的官方文件。config.json 中的 optional_local_npy 仅供已有相同哈希九导切片的读者使用。[作者数据](https://figshare.com/s/c962d29d7752e27176be) · [输入说明](data/ORIGIN.json)

以下命令从本目录运行。使用 64 位 Python 3.13。Windows 的 PowerShell 命令如下。请将最后一行的路径换成已经下载的离线 S1.mat。

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B reproduce.py --source-mat "path/to/S1.mat"
~~~

Linux 和 macOS 可用 python3.13 创建虚拟环境，将后两行的解释器换成 .venv/bin/python。默认并行处理四个折，内存有限时可加 --jobs 1。--smoke 只重跑两个窗长的第一个物理测试块。全量运行在当前目录的 data_cache、runs 和 factorial 子目录写入约 0.4 GiB 的本机结果。

## 成绩与验收

| 实验 | 条件数 × 窗长数 | 结果 |
|---|---:|---|
| 17 次校准 FB-TDCA | 1 × 2 | runs/s1_v1/evaluation/metrics.csv |
| 2 次校准 FB-TDCA、自身回归、直接迁移 A、同位置迁移 B、固定 B 前端且末次仅用本类 | 5 × 2 | runs/s1_v1/evaluation/metrics.csv |
| 校准对齐 E、公共波 M、最终回归供体 K 的八种组合 | 8 × 2 | factorial/evaluation/cells.csv |
| 中文论文表及三因素逐试次判断、48 张混淆表 | 28 行 | runs/s1_v1/paper/全部条件成绩.csv |

完整入口从 EEG 重新拟合并评分，随后调用 export_results_zh.py 导出论文表，最后用 verify_results.py 执行验收。核验通过时 reproduction_check.json 的 passed 为 true。核验范围是 108 个折级分数文件、504 个 200×200 分数矩阵、100,800 条条件×试次判断、46 行英文指标或归因及另外 28 行中文论文表。中文表以实验阶段、方法和窗长为键，逐项对照归档表。实测耗时因设备而异，主实验检查正数，三因素组合保留空值。全部初始参考在 expected/ 中；它们用于核对，算法拟合及评分只访问本次实验数据。表内的成绩来源以本实验目录为起点，两条路径均可独立定位。本仓库只更新了历史表的成绩来源列；原始 CSV 的 SHA-256 为 fd2feb5b8a54ed6272356ff6f1039e500b67c5a73be03b8991a3737438eee602。[论文参考表](expected/全部条件成绩.csv)

E/M/K 的 000 和 111 两个端点分别重复主实验中的 A 和 B。准确率基于 S1 的 18 折留一物理块，使用其他 17 块或测试块之后循环的两块校准。程序先对完整 185 点试次双向滤波，再加 35 点延迟截取判别窗。位置诊断使用已知真方块，仅用于评分后的分析。ITR 是由准确率和时间公式换算的离线指标。基础结果、消融和窗长复用相同的 3,600 个试次。

## 归属

数据和原始 MATLAB 实现来自 Gege Ming、Weihua Pei、Sen Tian、Xiaogang Chen、Xiaorong Gao 和 Yijun Wang 的 *A High-Speed Visual BCI Based on Hybrid Frequency–Phase–Space Encoding and High-Density EEG Decoding*。归档来源记录标明数据许可为 CC BY 4.0。baseline.py 依据其固定窗 FB-TDCA 实现移植。data/reference_sha256.json 保存九个原作 MATLAB 文件的 SHA-256，供与作者发布内容核对。migration.py、source/ 与 factorial/ 提供本实验的个人回归和消融实现。[论文](https://doi.org/10.34133/cbsystems.0555) · [作者发布页](https://figshare.com/s/c962d29d7752e27176be) · [许可](https://creativecommons.org/licenses/by/4.0/)
