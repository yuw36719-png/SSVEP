# 从 EEG 运行 OS-SSVEP 三通道确认对照

本入口在锁定的 L23 布局（POz、PO6、Oz）运行 Deng 等作者的 OS-SSVEP 对照。四个分支为神经网络、SAME-eTRCA、SAME-TDCA 和 stCCA。Wang 的 7 名开发被试用于选导，确认分析覆盖其余 28 人和全部 70 名 BETA 被试。84 个布局的历史排名可用对照目录的归档重放入口核查。[论文](https://doi.org/10.1016/j.neunet.2024.106734) · [作者固定版本](https://github.com/Sungden/One-shot-SSVEP-classification/tree/8b37f900c4218e7de98c8ee0049cf76544174927) · [选导验证](../comparison/README.md)

从仓库根目录运行以下命令。三通道实验的环境依赖见 `three_channel/requirements.txt`。请先取得冻结权重附件和两个数据集的 EEG。所有路径均可替换为本机位置。OS 使用附件中的 `os_weights/`。[下载冻结权重](https://github.com/yuw36719-png/SSVEP/releases/download/paper-results-v1.0.0/ssvep-three-channel-weights.zip)

~~~sh
python three_channel/os_eeg/prepare_author.py --download --out ../upstream/os_ssvep
python -B three_channel/os_eeg/from_eeg.py --data ../eeg --author ../upstream/os_ssvep --weights ../weights/os_weights --out ../os_output
~~~

`--device cpu` 为默认值，也支持 `--device cuda`。单人例为 `--dataset beta --subjects 1`；即使只评估一人，stCCA 也需要该折所有来源被试的 EEG。Wang 确认对象曾作为来源参与开发阶段的布局筛选，确认解码时则按折排除目标。每折重新构建来源模板库，校准与查询分属不同物理块。神经预测使用 9 个冻结的确认折权重。此入口重做锁定布局上的确认阶段，使用固定的滤波系数与初始状态。

`manifest.json` 记录第三方文件和权重的 SHA-256、滤波系数和归档预测摘要。每份权重在载入前检查指纹、折号、蒙太奇及留出/来源名单。程序在写出本次预测后核对其摘要；发现预测差异时保留已算输出并返回非零状态。`subjects.csv` 有每人的命中数，`verification.json` 汇总两队列。完整数据格式和数据下载见[三通道解码说明](../decoder/README.md)。

作者文件仅从指定提交获取。已有本地作者源码时，可以将 `--download` 替换为 `--from-dir <作者目录>`。固定版本取自零修改的上游字节，Git 自动转换换行时可改用下载工具。
