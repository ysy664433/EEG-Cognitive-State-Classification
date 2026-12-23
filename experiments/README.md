# 综合实验

从仓库根目录运行。重绘已有报告请看[绘图说明](plotting/README.md)，可直接使用仓库中的结果表。

## 三个主模型的五折补充实验

[ablations/](ablations/README.md) 用第一轮五折比较时间窗、电极组合和频带。时间窗和电极改变后重新训练，频带屏蔽只改变测试信号。运行 `python -m experiments.ablations plan all` 可先查看任务数量。[查看 33 组对照结果](../results/analysis/supplement.md)

## 三个主模型的内部消融

[internal_ablations/](internal_ablations/README.md) 固定 0–3 秒的输入，改变网络层或特征提取方法，按第一轮五折重新训练。Shallow 和 EEGNet 各 11 项，FBCSP + SVM 9 项，其中 7 组实验同时比较两处改动。[查看图 15–17 和结果解读](../results/analysis/internal.md)

```bash
python -m experiments.internal_ablations plan
python -m experiments.internal_ablations check
```

第一条列出模型数，第二条从逐人的混淆矩阵复算 BA 和配对分差。两条都无需下载权重。只看 Shallow 的固定权重干预，或需要三轮重训时，见下方 [Shallow](#shallow)。

## 单折实验

下面四项一次分析一折、一个种子。`bands/` 删除传统模型的频带功率特征，三个主模型的信号屏蔽实验请用上面的 `ablations/`。

从仓库根目录运行。分类性能、跨被试泛化和信号鲁棒性实验的 `config.yaml` 可以用 `models: core` 选择三个主模型，用 `models: all` 选择全部十个模型，也可填写列表，如 `[eegnet, cnn]`。频带消融仅适用于 `band_svm`、`random_forest` 和 `knn`。

如需运行以下脚本，先用 `python -m models test core` 生成三个主模型的结果，在分析配置中选 `models: core`。默认使用第一轮第一折和种子 113。测试全部模型可使用[主实验权重](../models/README.md#已有权重时怎样运行)和 `python -m models test all`。

| 实验 | 输入 | 运行与绘图 |
|---|---|---|
| [分类性能](#comparison) | metrics.json | `python experiments/comparison/run.py` 和 `python experiments/comparison/plot.py` |
| [跨被试泛化](#subjects) | predictions.npz | `python experiments/subjects/run.py` 和 `python experiments/subjects/plot.py` |
| [信号鲁棒性](#robustness) | 模型权重、测试信号 | `python experiments/robustness/run.py` 和 `python experiments/robustness/plot.py` |
| [频带消融](#bands) | 已选参数、训练与测试特征 | `python experiments/bands/run.py` 和 `python experiments/bands/plot.py` |

同一配置再次运行会覆盖之前的结果。`delta` 等于改变条件后的 BA 减去基线 BA。修改配置后，先重新生成结果，再绘图。

查看[三轮主实验](../results/analysis/README.md)。[此前十模型实验](../extended_experiments/README.md)的主表汇总三轮五折。复算该表请使用[对应的训练和复核程序](../extended_experiments/rebuild/README.md)。

## Shallow

从仓库根目录运行。默认读取 `models/core_shallow/weights/` 的 15 折 × 3 种子，按训练时的通道顺序和标准化参数回放外层测试集。无需另下载补充权重。

```bash
python -m experiments.shallow_study.run
python experiments/plotting/14_shallow.py
```

第一行汇总全部 45 份权重的测试结果，第二行生成图 14。每个变体均独立与完整网络 A0 配对。

| 编号 | 结构变化 |
|---|---|
| A1 | 保留平方和平均池化，去掉对数 |
| A2 | 用 ReLU 代替平方，保留平均池化，去掉对数 |
| A3 | 用电极等权平均替代可学习的空间卷积，保留时间滤波 |
| A4 | 训练时关闭 Dropout，仅重训模式可用 |

固定权重时，后续层和批归一化统计保持不变。分数变化包含特征分布偏移的影响。要比较网络重新适应后的表现，可单独执行以下命令。

```bash
python -m experiments.shallow_study.run --mode retrain
python experiments/plotting/14_shallow.py --mode retrain
```

重训复用原折的训练池、种子、入选参数和训练轮数，A0 直接读取原权重，A1～A4 从头训练，共 180 次拟合。各变体不重新选参，不保存新权重。固定权重与重训结果分开报告。

第一轮的 [A0 至 A4 逐人结果](../results/analysis/internal.md)已包含在三模型内部消融中。如果只想补齐第二、三轮，使用下面的命令代替上面的重训命令。它沿用第一轮的分数，少做 60 次拟合，剩余 120 次。只在重训模式下可用。

```bash
python -m experiments.shallow_study.run --mode retrain --reuse-first
python experiments/plotting/14_shallow.py --mode retrain
```

`scores.csv` 的 `source` 列用 `saved_r1` 标出沿用的第一轮，`current_run` 标出本次生成的记录。图 14 仍要求三轮数据齐全。

结果位于 `shallow_study/outputs/<模式>/all-all/`。同一设置再次运行更新同名表格。scores.csv 记录逐折逐种子个人 BA，subjects.csv 先在每人内平均，summary.csv 对人等权汇总。差值为变体减 A0，单位为百分点。A2 与 A1 的差值可单独观察无对数时激活函数变化的影响。


## comparison

十模型分类性能对比

### 实验原理

本实验比较不同分类方法识别未见被试左右手运动想象的能力。所有模型使用相同的外层训练池和测试被试，分别在训练池内部进行三折选参。选定参数后，在完整训练池上重新拟合，再对外层测试集做一次评估。比较时固定数据划分和随机种子，保留各模型自身的特征提取流程。

### 指标与计算方法

设 $S$ 为测试被试数，$R_{s,0}$ 和 $R_{s,1}$ 分别为被试 $s$ 的左手和右手召回率。平衡准确率先对每个人的左右手召回率取平均，再对所有被试取平均。

$$
\mathrm{BA}=\frac{1}{S}\sum_{s=1}^{S}\frac{R_{s,0}+R_{s,1}}{2}
$$

| 指标 | 汇总方式 | 回答的问题 |
|---|---|---|
| Accuracy | 正确试次数除以全部试次数 | 所有试次中有多少分类正确？ |
| BA | 每名被试和每个类别等权 | 平均到每个人后，左右手识别是否均衡？ |
| Macro-F1 | 合并试次，分别计算左右手 F1 后取平均 | 模型能否兼顾两类的精确率与召回率？ |
| ROC-AUC | 合并试次，用右手得分计算排序表现 | 随机抽取一个右手和一个左手试次，右手得分更高的可能性有多大？ |

### 如何解读

优先比较 BA，再结合其他三项指标。若 Accuracy 高于 BA，可检查样本较多的被试或类别是否拉高总体准确率。AUC 使用连续得分，允许使用 SVM 决策值。各模型的原始得分尺度不同，不宜直接比较得分大小。

一次运行只汇总配置指定的折和种子。已有指标必须来自同一批测试被试。微小的单折差异不足以证明某个模型稳定领先。

[实验参数](comparison/config.yaml) · [计算](comparison/run.py) · [绘图](comparison/plot.py)

## subjects

跨被试泛化

### 实验原理

同一模型在不同被试上的表现可能相差很大。把所有测试试次合并后计算一个准确率，会掩盖这种差异。本实验使用外层测试集中训练时未见过的被试，分别计算每个人的平衡准确率，观察模型在不同人之间的表现分布。

### 计算步骤

1. 从各模型的 `predictions.npz` 读取被试编号、真实标签和预测标签，按被试编号分组。
2. 在每个人的试次中分别计算左手和右手召回率，再将两者等权平均。每人每个模型得到一个分数。
3. 保存逐人得分和试次数，按模型绘制箱线图。每名被试贡献一个观测值。

$$
\mathrm{BA}_s=\frac{1}{2}\left(R_{s,0}+R_{s,1}\right)
$$

其中 $R_{s,0}$ 和 $R_{s,1}$ 分别表示左手和右手的召回率。例如，某被试的左手召回率为 90%，右手召回率为 60%，则其 BA 为 75%。两类试次数不同也不会改变各占一半的权重。计算时要求该被试两类试次均存在。

### 如何解读

箱内横线表示中位数，箱体覆盖第 25 至第 75 百分位。中位数较高表示典型被试表现较好，箱体较短表示中间一半被试的得分更集中。图中 0.5 虚线是二分类随机水平的参考，不能作为统计显著性阈值。

比较时同时观察低分被试，并用 CSV 中的被试编号做配对。相同测试数据下，逐人 BA 的算术平均应与性能对比实验中的 BA 一致，箱线图中位数则可能不同。

[实验参数](subjects/config.yaml) · [计算](subjects/run.py) · [绘图](subjects/plot.py)

## bands

频带消融

### 实验原理

本实验研究某一频带在其他频带已经可用时，还能为左右手分类提供多少额外信息。只比较直接使用频带功率的 Band SVM、随机森林和 KNN。通过逐次移除一个频带，并让分类器重新拟合剩余特征，观察外层测试 BA 的变化。

### 特征与对照设计

每个通道按 Theta、Alpha、Beta、低 Gamma 的顺序保存 4 个对数功率值。64 个通道共 256 维。移除一个频带时，从其对应列开始每隔 4 列删除一个特征，同时作用于训练集和测试集。例如移除 Alpha 时，删除从零开始计数的第 1、5、9…列。

| 条件 | 移除的频率范围 | 剩余特征数 |
|---|---|---:|
| full | 无 | 256 |
| omit_theta | 4–8 Hz | 192 |
| omit_alpha | 8–13 Hz | 192 |
| omit_beta | 13–30 Hz | 192 |
| omit_low_gamma | 30–40 Hz | 192 |

各条件沿用完整特征模型选出的超参数、相同的训练和测试被试以及同一随机种子。基线与四个消融条件都重新拟合，标准化参数也在对应训练特征上重新估计。原始 EEG 波形和已保存的模型权重保持不变。

### 如何解读

$$
\Delta\mathrm{BA}_b=\mathrm{BA}_{\mathrm{omit}(b)}-\mathrm{BA}_{\mathrm{full}}
$$

若完整特征 BA 为 0.74，移除 Beta 后为 0.68，则 `delta = -0.06`，表示下降 6 个百分点。负值说明当前模型在该划分下受益于这一频带。接近零可能意味着其他频带包含相似信息。正值可能与冗余、噪声或抽样波动有关。

该实验衡量固定超参数下移除一组特征的影响，不能据此推断某个频带单独使用时的准确率或生理因果关系。

[实验参数](bands/config.yaml) · [计算](bands/run.py) · [绘图](bands/plot.py)

## robustness

噪声和通道缺失

### 实验原理

固定已经训练好的模型、预处理参数、测试被试和标签，只改变测试信号。先在原始预处理信号上计算基线 BA，再分别模拟加性噪声和部分电极失效。两类扰动单独施加，便于判断性能下降来自哪种输入变化。

### 高斯噪声

对每个试次的每个通道生成标准高斯噪声 $n$，按该通道信号 $x$ 的均方根幅值缩放。给定目标信噪比 $r$（dB），扰动信号为

$$
x'=x+\frac{\mathrm{RMS}(x)}{10^{r/20}}\frac{n}{\mathrm{RMS}(n)}
$$

信噪比越低，扰动越强。默认 20 dB 时噪声均方根约为信号的 10%，10 dB 时约为 31.6%。

### 随机通道缺失

每个试次从 64 个电极中随机选取 1 个或 4 个，将整条通道的 480 个采样点置零。保留原有通道数量和顺序。每个试次独立选取缺失电极，因此该条件模拟随机掉线，不能据此定位某个特定电极的重要性。

### 对照与结果解读

每种扰动默认重复 3 次。相同测试顺序下，各模型使用相同的随机种子序列。频带模型从扰动信号重新提取功率，避免误用干净信号的缓存特征。所有模型都不在扰动数据上重新训练。

$$
\Delta\mathrm{BA}=\frac{1}{R}\sum_{j=1}^{R}\mathrm{BA}_{j,\mathrm{perturbed}}-\mathrm{BA}_{\mathrm{clean}}
$$

CSV 中的 `delta` 为上述差值。例如 −0.05 表示下降 5 个百分点。应同时比较扰动后的绝对 BA 和相对基线的降幅，基线很低的模型也可能只有很小的降幅。重复次数反映扰动抽样的变化，未覆盖训练随机性。

[实验参数](robustness/config.yaml) · [计算](robustness/run.py) · [绘图](robustness/plot.py)
