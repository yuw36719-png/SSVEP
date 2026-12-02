# 三通道跨频个人模板解码

这里实现论文精简版本，对应历史归档中的 `B_noG`。目标为 40 类，导联顺序为 POz、PO6、Oz，采样率 250 Hz。每类用一个带标签试次校准，按块轮换，用各查询试次自己的 125 个采样点作出判决。来源编码器使用外部提供的 40 个冻结权重，每个队列五折，每折四个种子。运行时仅用目标被试该轮校准块拟合个人模板、增广 TDCA 及来源读出。

## 输入与安装

以下命令从本目录执行。路径示例中的 `../assets` 和 `../eeg` 可替换为任意本地目录。Python 版本和实测库版本见 `requirements.txt` 与 `validation.json`。建议使用独立环境。

```sh
python -m pip install -r requirements.txt
python prepare_assets.py mssame --download --out ../assets/mssame
```

第二条从作者仓库的固定修订 `b1181ab33492ea70478a4e8b4947fb64f0d9f325` 取得 `toolbox1.py`、`demo_msSAME_Benchmark.ipynb`、`demo_msSAME_BETA.ipynb`。也可用 `--from-dir <三文件所在目录>` 或 `--from-zip <历史B版最小复现包.zip>` 代替 `--download`。每个文件保存前按 `assets.json` 的 SHA-256 校验，实际解码前再校验一次。三个文件的来源和使用条款请见[作者固定版本](https://github.com/RuixinLuo/Multi-Stimulus-SAME-DataAugmentation-SSVEP/tree/b1181ab33492ea70478a4e8b4947fb64f0d9f325)。

解码需要的 40 个冻结权重位于 Release 附件的 `nog_weights/` 目录。下载后可将该目录直接传给 `--weights`。持有原始 B 版最小复现 ZIP 时，也可以按下方命令导入。[下载冻结权重](https://github.com/yuw36719-png/SSVEP/releases/download/paper-results-v1.0.0/ssvep-three-channel-weights.zip)已持有相同权重目录的读者可用 `--from-dir`，或者在解码时将 `--weights` 直接指向该目录。目录结构为 `<weights>/{wang,beta}/fold{0..4}/{73591,73603,73617,73629}.pt`。代码只接受清单中记录的文件内容。外部读者需先取得这些权重才能从 EEG 运行此入口。这里的复现范围为冻结来源模型下的个人校准与推理。

```sh
python prepare_assets.py weights --from-zip "B版SSVEP_最小复现包.zip" --out ../assets/weights
```

获取官方原始 MAT 时，下面两条默认仅取 S01。全量运行将 `--people 1` 换为 `--people all`。Wang 需要 `wang/64-channels.loc`、`wang/Freq_Phase.mat` 和 `wang/S1.mat` 至 `S35.mat`。BETA 使用标准发布版的 `beta/S1.mat` 至 `S70.mat`。本地已有解压文件可以直接提供 `--data`。数据获取及使用条件见[清华原发布页](https://bci.med.tsinghua.edu.cn/download.html)。

```sh
python fetch_data.py wang --people 1 --data ../eeg
python fetch_data.py beta --people 1 --data ../eeg
```

## 运行

两名 S01 的原始 MAT 全轮验收共 1,680 个判决。Wang 应为 931/1,200，BETA 应为 388/480。每次使用新的输出目录。全量运行需要两套完整输入，将第二条中的 `--workers 4` 改为 `--workers 1` 可以减少内存占用。

```sh
python reproduce.py --data ../eeg --weights ../assets/weights --mssame ../assets/mssame --subjects 1 --out ../checks/s01
python reproduce.py --data ../eeg --weights ../assets/weights --mssame ../assets/mssame --workers 4 --out ../checks/full
```

输入适配器优先读取每个被试的官方 MAT，也接受研究归档的物理裁窗。两种途径均校验当前 EEG 三通道窗口、频率、相位的 SHA-256。查询窗在原始 MAT 时间轴上的 Python 下标为 Wang `160:285`、BETA `157:282`。每份冻结权重在载入时同时核对种子、队列以及所属折的供体与留出被试。

`decoder_nog.py` 对每个查询只接收一个 125 × 3 窗口。先对固定个人分支、四个来源分支、TDCA 分支按归档公式融合，再按候选类别标准化、跨来源平均、标准化。输出保留归档分数的 0.85 比例系数。每个被试的预测位于 `<输出>/{wang,beta}/Sxx.npz`，字段含 `model_variant=B_noG`、`calibration_blocks`、`query_blocks`、`true_keys`、`predicted_keys`。被试从 1 编号，键位与物理块从 0 编号。

| 统计范围 | 正确数 / 判决数 | 准确率 |
| --- | ---: | ---: |
| Wang 全 35 人 | 29,023 / 42,000 | 69.1024% |
| Wang 确认 28 人 | 23,317 / 33,600 | 69.3958% |
| BETA 70 人 | 20,446 / 33,600 | 60.8512% |

`subjects.csv`、`accuracy.csv` 分别提供逐人和按队列的正确数与准确率。每轮预测结束后，程序才读取 `expected_nog.json` 对比每个校准轮的完整预测字节摘要。差异会记入 `verification.json` 并返回非零退出码。Wang 的确认集已剔除 S01、S07、S12、S18、S23、S29、S34，为全 35 人的子集。

本次本机直接读取原始 MAT 的范围、基于同一物理窗口的全队列验收结果、与历史逐键一致的数量见 `validation.json`。以上为离线轮换判决；同一个物理试次可在不同校准轮重复成为查询。来源训练和线上系统测试超出本入口的范围。
