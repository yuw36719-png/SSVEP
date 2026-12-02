# 三通道无 G 与 OS-SSVEP 的主结果

本目录重建 0.5 秒、40 类、每类一次校准的 Wang 28 人和 BETA 70 人确认表。主比较的三导为 POz、PO6、Oz。Wang 的 7 名选导开发被试不进入确认表。

## 从两套解码输出生成主表

环境依赖为 Python 3.10+ 与 NumPy。进入本目录，在运行两种解码器后，将输出目录传给比较程序。

```sh
python replay_os.py --nog-dir path/to/nog_output --os-dir path/to/os_output --out main_results.json
```

两套目录都须含 `wang/Sxx.npz`、`beta/Sxx.npz`，每个文件记录 `dataset`、`subject`、`model_variant`（`B_noG` 或 `OS_selected`）、`calibration_blocks`、`query_blocks`、`true_keys`、`predicted_keys`。校准和测试块均按原物理次序，循环校准时排除该块，真实键从 0 到 39。程序检查参与者与轴顺序，再按受试者配对。此入口只需两套预测，使用已选的 L23 布局。选导环节的单独核验见下一节。

输出中 `paired_gain_pp` 是无 G 减 OS 的平均差，单位为百分点。每个队列独立按被试配对、有放回抽样 100,000 次，随机种子 20261201，取 2.5% 与 97.5% 分位数。两种方法在每次抽样中使用同一组被试。区间为逐项描述性 95% 区间，条件于已冻结的方法、布局和样本。参考值来自归档，完整精度见 `reference_main_results.json`。

| 确认队列 | 判决数 | 无 G 命中、准确率 | OS 命中、准确率 | 配对差 [95% 区间]，百分点 | 胜 / 平 / 负 |
|---|---:|---|---|---:|---|
| Wang 28 | 33,600 | 23,317，69.40% | 21,230，63.18% | +6.21 [5.02, 7.49] | 28 / 0 / 0 |
| BETA 70 | 33,600 | 20,446，60.85% | 17,759，52.85% | +8.00 [7.16, 8.84] | 70 / 0 / 0 |

## 从历史输入重放或与新预测逐键比对

持有三通道论文成绩包时，可以只用归档重建主表，也可以同时提供一套或两套实际解码输出。提供某套新预测时，统计使用新预测，并在对应的 `fresh_*_keys_different_from_archived` 字段报告与归档逐键比较的实际差异数。未进行的比较在 JSON 中为 `null`。`--out` 可省略，指定时须使用新的文件名。

```sh
python replay_os.py --scores-zip path/to/three_channel_results.zip
python replay_os.py --scores-zip path/to/three_channel_results.zip --nog-dir path/to/nog_output --os-dir path/to/os_output
```

归档输入先从 7 名 Wang 开发者的 84 套逐键预测重算布局排序与冻结哈希，确认最高分的 L23 为 4,890/8,400。随后逐人读取 L23 的神经网络、SAME-eTRCA、SAME-TDCA、stCCA 四个分支分数。对各分支沿候选键做 L2 归一化，按 1、0.5、0.5、1 加权融合，取最大分数对应的键。每个确认被试的来源名单、布局、窗长、分支哈希、冻结键位和另一份归档键位均参与检查，98 人合计 67,200 个确认键。无 G 对照取 `B_noG` 字段。该模式从已生成的分数和预测开始，运行过程不读取 EEG，也不训练分支。

## 缩小本地归档输入

```sh
python build_os_inputs.py --scores-zip path/to/three_channel_results.zip --out os_confirmation_inputs.zip
python replay_os.py --scores-zip os_confirmation_inputs.zip
```

构造器只保留本比较用到的选导锁、84 个开发布局结果、98 人所选布局的神经与经典分数、历史确认键和无 G 引用键，另生成逐成员 SHA-256 清单。构建结束前会重放全部确认键。精简输入约 49 MiB，仍含可按原数据集匿名编号对应的逐人记录及模型派生分数。分发这些外部输入须核对相关来源许可与再分发条件。本目录提供脚本与两行聚合参考结果。