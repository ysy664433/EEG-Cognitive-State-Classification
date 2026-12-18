# 表格索引和复核方法

[十模型总表](../README.md) · [主要发现](../findings.md) · [分组和选参](../method.md) · [V2 补充实验](../supplement.md)

## 图表与 CSV 对照

图 01 至 06 汇总三轮结果。图 07 用第一轮、种子 113 的权重计时。图 10 至 12 只使用 V2 第一轮的数据。

| 图号 | 文件 | 每行内容 |
|---|---|---|
| 01、02、04、05、06 | [models.csv](models.csv) | 一个模型的完整汇总，按逐人平均 BA 排序，共 10 行 |
| 01、03、04、06 | [subjects.csv](subjects.csv) | 一种模型在一位被试上的多次测试均值，共 1,090 行 |
| 01、03 | [paired.csv](paired.csv) | 原始报告中的五组 BA 配对比较 |
| 01 至 04 | [comparisons.csv](comparisons.csv) | 八组模型配对，每组分别比较 BA、左右手召回率和宏 F1。共 32 行 |
| 03、04 | [paired_subjects.csv](paired_subjects.csv) | 配对差值的逐人明细，按每对模型的 BA 差值从小到大排列，共 872 行 |
| 01、02、05 | [outer_metrics.csv](outer_metrics.csv) | 一个模型在某一折、某一训练种子下的评分与混淆矩阵，共 330 行 |
| 复核 | [weight_replay.csv](weight_replay.csv) | 同一份外层权重用项目默认设备和纯 CPU 分别复算，与首次评分逐项比较，共 330 行 |
| 05 | [repeats.csv](repeats.csv) | 一个模型、一轮五折、一个训练种子的平均 BA，共 66 行 |
| 07 | [costs.csv](costs.csv) | 一个模型的推理耗时、文件大小、参数量和各设备上的训练耗时 |
| 07 | [cpu_samples.csv](cpu_samples.csv) | 一个试次在一种方法上的 CPU 推理毫秒数，共 1,750 行 |
| 07 | [cpu_folds.csv](cpu_folds.csv) | 第一轮五折、种子 113 的每折计时中位数、参数量和文件大小，共 50 行 |
| 07、08 | [refits.csv](refits.csv) | 一次外层重新拟合的设备、耗时、种子、训练轮数和文件字节数，共 330 行 |
| 08 | [choices.csv](choices.csv) | 一个模型在一个外层折选中的配置，共 150 行 |
| 09 | [roles.csv](roles.csv) | 一位被试在一个外层折和对应内层验证中的角色，共 1,635 行 |
| 10 至 12 | [v2_conditions.csv](v2_conditions.csv) | 一个 V2 模型在第一轮五折某个条件下的成绩和区间，共 34 行 |
| 10 至 12 | [v2_paired_conditions.csv](v2_paired_conditions.csv) | V2 同一个模型两个条件的配对差值，共 28 行 |

CSV 使用 UTF-8 编码。按 `model` 匹配模型。`source` 列的 `course_nested` 表示本次重训的三个核心模型，`V2` 表示沿用存档预测的七个对照。`r1f1` 表示第一轮第一折。

## 主表怎么算

在 [outer_metrics.csv](outer_metrics.csv) 中筛选 `model=ShallowFBCSPNet`、`split=r1f1`、`seed=113`。这一折有 22 人、987 个试次，逐人平均 BA（`subject_ba`）为 78.87%。另两个种子为 76.26% 和 80.55%，三个种子平均为 78.56%。汇总全部 15 折、每折三个种子后，Shallow 的平均 BA 为 77.62%。

每折有 21 或 22 人。复算总分时，筛选同一模型的所有行，分别求出 `people × subject_ba` 的总和与 `people` 的总和，再用前者除以后者。这样每名受试者的权重相同。`ba` 列把该折的试次合在一起计分。[第一折选参示例](../../course_three/README.md#第一轮第一折的选参示例)

### 指标与区间

- `mean` 是逐人平均 BA，`low` 和 `high` 是 95% 描述区间的端点。比例乘 100 得到百分数，比例之差乘 100 得到百分点。差值均按未舍入的数值计算。
- `left` 和 `right` 是左右手召回率，两者的平均值为 BA。`acc` 是准确率，`f1` 是两类 F1 的平均值。这些指标先在每个人的各轮和各训练种子间取平均，再对 109 人等权平均。`auc` 和 `ap` 分别为 ROC 曲线下面积和平均精确率，分折、分种子计算后按测试人数加权。
- `r1`、`r2`、`r3` 为三轮各自的平均 BA，`repeat_range` 为三者的极差。每轮先求不同训练种子间的 BA 极差，再对三轮取平均，得到 `mean_within_repeat_seed_range`。只有一个种子时留空。`n_eval` 和 `n_seeds` 分别为外层评估次数和每折训练种子数。
- `p10`、`p25`、`median`、`p75`、`p90` 是个人 BA 的百分位数。`between_people_sd` 是 109 人 BA 的样本标准差。`at_or_below_chance` 是 BA 不高于 0.5 的人数。`right_minus_left` 是右手召回率减去左手召回率。
- `comparisons.csv` 中的差值按 `first` 减 `second` 计算。`metric` 区分 BA、左右手召回率和宏 F1。`reported_in_primary` 为 1 的五项来自原始配对表，其余是整理时补算的探索性比较。`higher`、`same`、`lower` 分别为前者更高、持平、更低的人数，绝对差不超过 `1e-12` 计为持平。
- 计算 95% 描述区间时，将 109 人按编号排序，用 NumPy 的 `default_rng(6803)` 有放回抽样 20,000 次，每次抽 109 人，取样本均值的第 2.5 和第 97.5 百分位。配对比较先算每个人的分差，再对分差重采样。区间只反映固定模型下的受试者差异，未做多重比较校正。
- 图 06 展示个人 BA 的分布。图 07 的耗时范围取 175 次推理的第 10 和第 90 百分位。

## 权重复核

主表采用首次外层测试的成绩。三个核心模型有 105 份权重、103,257 条预测，七个对照有 225 份权重、221,265 条预测。4,917 个试次在不同模型、轮次和训练种子下共得到 324,522 条预测。

用[配套代码](https://github.com/ysy664433/EEG-Cognitive-State-Classification/tree/4c9346bca65a6a1e85e3e28bb971f0475c622c32)和同一份预处理数据运行 `python -m models test all --fold all --seed all`。传统模型用 CPU，神经网络用 CUDA。330 份权重的分类标签均与存档一致，个别连续得分的末位有差异。

改用纯 CPU 运行 `models.predict` 后，18 条预测的分类标签发生变化，各模型的平均 BA 变化均小于 0.004 个百分点。

| 模型 | 权重 | 预测条数 | CPU 标签变化数 | 首次平均 BA | CPU 平均 BA |
|---|---:|---:|---:|---:|---:|
| ShallowFBCSPNet | 45 | 44,253 | 9 | 77.6207% | 77.6188% |
| CNN-LSTM | 45 | 44,253 | 2 | 77.4460% | 77.4421% |
| EEGNet | 45 | 44,253 | 0 | 76.4467% | 76.4467% |
| CNN | 45 | 44,253 | 2 | 68.0445% | 68.0446% |
| FBCSP + SVM | 15 | 14,751 | 0 | 66.4639% | 66.4639% |
| LSTM | 45 | 44,253 | 5 | 63.6454% | 63.6433% |
| 切空间逻辑回归 | 15 | 14,751 | 0 | 61.9058% | 61.9058% |
| 频带 SVM | 15 | 14,751 | 0 | 56.2037% | 56.2037% |
| 随机森林 | 45 | 44,253 | 0 | 53.6922% | 53.6922% |
| KNN | 15 | 14,751 | 0 | 50.5888% | 50.5888% |
| 合计 | 330 | 324,522 | 18 | | |

这 18 条中，[三个核心模型的 9 条](../../course_three/README.md#统一接口的复核结果)均来自 Shallow。按右手概率看，17 条在两次计算中都落在 0.4995 至 0.5005 之间。另 1 条来自 LSTM。

<details>
<summary>LSTM 单个试次的复算记录与逐折复核表字段</summary>

第三轮第三折、种子 227 的 LSTM 有一个试次的右手得分从存档的 0.807 变为纯 CPU 下的 0.074。权重格式转换前后，网络参数、均值和标准差均相同。在相同设备和计算设置下，转换前后的模型在该折 1,002 个试次上的右手得分逐条一致。

固定模型和输入批次，在本机依次开启、关闭、开启、关闭 `torch.backends.cudnn.allow_tf32`。该试次的得分依次为 0.806614、0.073901、0.806614、0.073901。

[weight_replay.csv](weight_replay.csv) 和[外层评分表](outer_metrics.csv)可按 `model`、`split`、`seed` 对齐。`command` 对应[统一入口](../../../models/README.md#已有权重时怎样运行)的模型名，`release_bytes` 是权重包内的文件字节数。`reference_ba` 为首次评分，`cli_` 和 `cpu_predict_` 分别表示默认设备测试和纯 CPU 预测。`changed_labels` 统计分类变化条数，`max_score_delta` 是本折相对存档的最大绝对得分差。各模型输出的可能是决策值或概率，这一列只在同一模型内比较。

</details>

图 07 每折抽取 35 个试次供十个模型计时，共 1,750 次。这些试次的分类标签均与存档一致。[计时条件](../method.md#cost)

## V2 补充实验的条件代码

第一轮五折中，同一人、同一条件下的多个训练种子或扰动结果先取平均。`observations_per_person` 为每人的记录数。配对表中的差值按 `condition` 减 `reference` 计算。

| 代码 | 含义 |
|---|---|
| base | 64 通道、0–3 秒，第一轮按内层选参，等于该模型的 r1 |
| t0_2、t1_2、t1_3、t1_4 | 连续滤波后取 0–2、1–2、1–3、1–4 秒，各自重训 |
| pre、early、late | 分别独立截取 −1.25 至 −0.25、0 至 1、1 至 2 秒，再在各片段内滤波 |
| read_last、read_mean | 固定训练 50 轮，只用最后一步或取序列均值。CNN-LSTM 的均值读出用相同配置的 size_full |
| size10、size20、size40、size60、size_full | 改变训练人数，使用固定 50 轮。全部训练人员为 87 或 88 人 |
| omit0 至 omit3 | 频带 SVM 依次删去 4–8、8–13、13–30、30–40 Hz 的功率特征后重训 |
| noise20、noise10、drop1、drop4 | 测试时加噪声至 20 或 10 dB 信噪比，或随机将 1 或 4 个通道置零 |
| motor15、posterior15、central3 | 只保留运动区 15 个、后部 15 个或中央 3 个电极 |
| shuffle | 同人同记录段内打乱训练标签，不改变测试标签 |

## 数据来源

Schalk, G. (2009). [EEG Motor Movement/Imagery Dataset 1.0.0](https://doi.org/10.13026/C28G6P)。原始数据由 BCI2000 团队提供，收录于 [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/)，许可为 [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)。本实验选取 R04、R08、R12，完成重采样、滤波、截窗、特征计算和分类。表中沿用公开的受试者与试次编号。

七个对照的代码见 [V2 存档](../../../extended_experiments/README.md)。本次核心模型使用 FBCSP + SVM 和 Braindecode 1.2.0 的 ShallowFBCSPNet、EEGNet，未沿用 V2 的宽带 CSP-SVM 和两套自写网络。
