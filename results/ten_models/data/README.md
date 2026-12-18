# 表格索引和复核方法

[十模型总表](../README.md) · [关键结论](../findings.md) · [分组和选参](../method.md) · [V2 补充实验](../supplement.md)

## 各张图的数字在哪里

图 01 至 06 汇总三轮，图 07 的计时来自第一轮种子 113，图 08 和 09 介绍选参与分组，图 10 至 12 只涉及 V2 第一轮的部分对照模型。

| 图号 | 表 | 每行表示什么 |
|---|---|---|
| 01、02、04、05、06 | [models.csv](models.csv) | 一个模型的完整汇总，按逐人平均 BA 排序，共 10 行 |
| 01、03、04、06 | [subjects.csv](subjects.csv) | 一种模型在一位被试上的多次测试均值，共 1,090 行 |
| 01、03 | [paired.csv](paired.csv) | 训练端原始报告列出的五组 BA 配对比较 |
| 01 至 04 | [comparisons.csv](comparisons.csv) | 八组模型配对，每组分别比较 BA、左右手召回率和宏 F1。共 32 行 |
| 03、04 | [paired_subjects.csv](paired_subjects.csv) | 配对差值的逐人明细，按每对模型的 BA 差值从小到大排列，共 872 行 |
| 01、02、05 | [outer_metrics.csv](outer_metrics.csv) | 一个模型在某一折、某一训练种子下的评分与混淆矩阵，共 330 行 |
| 复核 | [weight_replay.csv](weight_replay.csv) | 同一份外层权重用项目默认设备和纯 CPU 分别复算，与首次评分逐项比较，共 330 行 |
| 05 | [repeats.csv](repeats.csv) | 一个模型、一轮五折、一个训练种子的平均 BA，共 66 行 |
| 07 | [costs.csv](costs.csv) | 每个模型推理、文件、参数和分设备的训练耗时统计 |
| 07 | [cpu_samples.csv](cpu_samples.csv) | 一个试次在一种方法上的 CPU 推理毫秒数，共 1,750 行 |
| 07 | [cpu_folds.csv](cpu_folds.csv) | 第一轮五折、种子 113 的每折计时中位数、参数量和文件大小，共 50 行 |
| 07、08 | [refits.csv](refits.csv) | 一次外层重新拟合的设备、耗时、种子、训练轮数和文件字节数，共 330 行 |
| 08 | [choices.csv](choices.csv) | 一个模型在一个外层折选中的配置，共 150 行 |
| 09 | [roles.csv](roles.csv) | 一位被试在一个外层折和对应内层验证中的角色，共 1,635 行 |
| 10 至 12 | [v2_conditions.csv](v2_conditions.csv) | 一个 V2 模型在第一轮五折某个条件下的成绩和区间，共 34 行 |
| 10 至 12 | [v2_paired_conditions.csv](v2_paired_conditions.csv) | V2 同一个模型两个条件的配对差值，共 28 行 |

CSV 文件以 UTF-8 编码。模型名称用 model 字段匹配。source 为 course_nested 表示本次重训的三种方法，V2 表示七个保存预测的对照。r1f1 代表第一轮第一折。

## 主表怎么算

**以 Shallow 为例。** 在 [outer_metrics.csv](outer_metrics.csv) 中查 `model=ShallowFBCSPNet`、`split=r1f1`、`seed=113`，可以看到 22 人、987 个试次，`subject_ba` 是 78.87%。同一折另外两个种子的结果是 76.26% 和 80.55%，该折三个种子的平均值为 78.56%。跨全部 15 折、每折三个种子汇总，得到首页的 77.62%。

复算任意一个模型的平均 BA，先筛选该模型，逐行把 `subject_ba` 乘以测试人数 `people`，求和后除以这些行的测试人数之和。21 人的折和 22 人的折权重不同。`ba` 是把单折试次合起来计分的结果，主表用 `subject_ba` 让每名受试者等权。[第一折选参示例](../../course_three/README.md#第一轮第一折的选参示例)

### 其余字段及区间

- mean、low 和 high 是逐人平均 BA 与其 95% 描述区间端点。比例乘 100 显示为百分数，两项比例的差乘 100 显示为百分点。所有差值都从未四舍五入的数计算。
- 对每个人单独计算。left、right 是左手、右手召回率，BA 为两者的算术平均。acc 是判对试次所占比例，f1 是先算两类各自的 F1 再取平均。同一人的多轮和多种子结果先取均值，再给 109 人等权。auc 和 ap 先分折、分种子算曲线下面积和平均精确率，再按折内测试人数加权。
- r1、r2、r3 为各轮五折的平均 BA。repeat_range 是这三个数的极差。同一轮内不同训练种子所得平均 BA 的极差再跨三轮平均，得到 mean_within_repeat_seed_range。种子只有一个时留空。n_eval 和 n_seeds 分别为外层评估次数和每折重训种子数。
- p10、p25、median、p75、p90 是个人 BA 的百分位。between_people_sd 使用 109 个个人分数的样本标准差。at_or_below_chance 统计个人 BA 不高于 0.5 的人数。right_minus_left 为右手召回率减左手召回率。
- comparisons 的方向为 first 减 second。metric 区分 BA、两侧召回率和宏 F1。reported_in_primary 为 1 的五项对应训练端的配对原表，其余为本次整理时补算的探索性比较。higher、same、lower 分别为前者更高、持平、更低的人数，绝对差不超过 1e-12 计为持平。
- 把 109 人按编号排序，用 NumPy 的 default_rng(6803) 有放回抽样 20,000 次，每次抽 109 人，再取均值的第 2.5 和 97.5 百分位。配对时先在同一人上算差值，再对差值重采样。区间描述这批人在已训练模型下的平均差异，未包括重新抽取训练人群、重复开发和硬件等全部不确定性，不当作多重比较后的显著性检验。
- 图 07 中的时间范围是 175 次推理本身的第 10 和 90 百分位。图 06 是个人 BA 的分布，两者都和均值的 95% 描述区间含义不同。

## 权重复核

十模型主表采用各模型首次外层测试的记录。三个核心模型有 105 份权重、103,257 条预测，七个对照有 225 份权重、221,265 条预测。合计 324,522 条预测，同一个试次可在不同模型、轮次和种子下出现，有效试次仍为 4,917 个。

使用[配套代码](https://github.com/ysy664433/EEG-Cognitive-State-Classification/tree/4c9346bca65a6a1e85e3e28bb971f0475c622c32)和同一份预处理数据，运行 `python -m models test all --fold all --seed all`。本机传统模型使用 CPU，神经网络使用 CUDA，330 份权重的分类标签与存档全部一致。个别连续得分有末位差异。

另用 CPU 调用 `models.predict`，有 18 条分类变化，各模型的逐人平均 BA 变化均小于 0.004 个百分点。表中的“变化”按分类标签计数。

| 模型 | 权重 | 预测条数 | CPU 变化 | 首次平均 BA | CPU 平均 BA |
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

[三个核心模型的 9 条变化](../../course_three/README.md#统一接口的复核结果)都出自 Shallow，已经计入这 18 条。17 条的两次右手概率都在 0.4995 至 0.5005 之间。另有 1 条 LSTM 预测对计算精度较敏感，见下方核对。

<details>
<summary>查看 LSTM 的一个例子和逐折复核表字段</summary>

第三轮第三折、种子 227 的 LSTM 有 1 条预测在存档中为 0.807，纯 CPU 得到 0.074。逐项对比格式转换前后的网络参数、均值和标准差，三者一致。固定运行设备和计算设置后，转换前后的模型在该折 1,002 个试次上的右手得分逐条相同。

保持模型和输入批次不变，在本机依次把 `torch.backends.cudnn.allow_tf32` 设为开启、关闭、开启、关闭，该试次的得分依次是 0.806614、0.073901、0.806614、0.073901。这项检查只针对这个试次和本机运行环境。

在 [weight_replay.csv](weight_replay.csv) 中，用 `model`、`split` 和 `seed` 对齐[外层评分](outer_metrics.csv)。`command` 对应[统一入口](../../../models/README.md#已有权重时怎样运行)的模型名，`release_bytes` 是统一格式后该文件的字节数。`reference_ba` 表示首次评分，`cli_` 是本机默认设备测试，`cpu_predict_` 是纯 CPU 预测。`changed_labels` 表示分类变化条数，`max_score_delta` 是这一折与存档相比的最大绝对得分差。不同类型的模型分别输出决策值或概率，不能横向比较这一列的大小。

</details>

图 07 只用于比较耗时。第一轮五折各抽取 35 个相同试次，十种方法共计时 1,750 次。这批样本的分类标签都与原记录一致。[查看计时范围](../method.md#cost)

## 怎样读 V2 条件表

第一轮五折中，每人先对同条件下的种子或扰动组合取平均。observations_per_person 是这个人的记录数。配对表中用 condition 减 reference。改变条件时要选用同一流程的基准。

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

Schalk, G. (2009). [EEG Motor Movement/Imagery Dataset 1.0.0](https://doi.org/10.13026/C28G6P)。原始数据由 BCI2000 团队提供，收录于 [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/)，数据页列明 [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)。本文选取 R04、R08、R12，完成重采样、滤波、截窗、特征计算和分类。表格保留公开被试与试次编号。没有包含原始脑电、模型权重或个人身份信息。

七种对照的原始实现见 [V2 存档](../../../extended_experiments/README.md)。该存档中的旧宽带 CSP-SVM 和两套自写网络不代表本次三个核心模型。这里的两个主网络使用 Braindecode 1.2.0。
