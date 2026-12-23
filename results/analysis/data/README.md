# 数据表怎么读

[主实验](../README.md) · [输入消融](../supplement.md) · [模型内部消融](../internal.md) · [统计方法](../method.md)

表中 BA、左右手召回率、分差和 95% 区间以比例保存，乘 100 得到百分数或百分点。图册各数独立舍入。每组比较按同一人配对，按模型先平均训练种子，再汇总 109 人。

[两个试次的原始预测分数](example_predictions.csv)和[模型判读示例](../example.md)取自第一轮第一折，训练种子为 113。

## 对照编号和方向

- 时间窗中，base、t1_4 分别指 0-3 秒和 1-4 秒。pre、early、late 分别为提示前 −1.25 至 −0.25 秒、提示后 0-1 秒、1-2 秒。两种三秒窗先滤波后截取，三种一秒窗先截取后独立滤波。
- 电极中，motor15、posterior15、central3 指运动区 15 个、后部 15 个、中央 3 个。FBCSP 的 base_c2、motor15_c2、posterior15_c2 表示每带两个分量，central3 也只用两个。原来有两折就选了两个分量，复用同一组结果。
- overview 和 by_fold 与图中方向一致。shift 为后移减原窗口，first 为第一秒减提示前，second 为第二秒减第一秒。central、motor、posterior 为子集减全通道，position 为运动区减后部。
- 底表里 condition 减 reference，原始 location 行是后部减运动区。overview 和 by_fold 中的 position 已调转方向，区间的上下界也随之调换并取负。报告使用 position。
- 频带的 replay 为完整输入，四个 stop 条件分别屏蔽 4-8、8-13、13-30、30-40 Hz。每段 480 点，160 Hz，频点间隔 1/3 Hz。包含下界、排除上界，分别为 12、15、51、30 个频点。
- r1f3 表示第一轮第三折。划分种子决定哪些人同组，训练种子影响网络的拟合。常规 FBCSP 的种子列记作 113，每折每个设置只拟合一次。内部消融另用三个种子生成随机投影。

## 用图册找数字

| 文件 | 含义 | 行数 |
| --- | --- | ---: |
| [overview.csv](overview.csv) | 三模型各 11 组对照，含平均 BA、左右手召回率、分差、区间和人数。图 2 至 8 直接查这张表。 | 33 |
| [by_fold.csv](by_fold.csv) | 同一条件在各折的平均分差。各折有 21 或 22 人，汇总用人数加权。 | 165 |
| [gaps.csv](gaps.csv) | 两个网络各自减 FBCSP。before 为原条件，after 为改变后，change 为两次分差之差。 | 12 |
| [weights.csv](weights.csv) | 三主模型新增权重索引。文件路径相对权重包，包含 SHA-256。 | 254 |

## 模型内部消融

图 14–16 用第一轮的五折。每个模型的 `base` 是它自己的完整模型。`initial` 表示最先做的 25 项改动，`followup` 是为比较空间处理方式补做的 6 项。[图表与解读](../internal.md) · [运行说明](../../../experiments/internal_ablations/README.md)

| 文件 | 含义 | 行数 |
| --- | --- | ---: |
| [summary.csv](internal/summary.csv) | 3 个基准和 31 个变体。图 14 的点为 delta，横线两端为 low 和 high。 | 34 |
| [subjects.csv](internal/subjects.csv) | 每人每项的成绩，同一人的各个种子已平均。 | 3,706 |
| [by_fold.csv](internal/by_fold.csv) · [by_seed.csv](internal/by_seed.csv) | 分别按折和种子汇总。 | 170、86 |
| [counts.csv](internal/counts.csv) | 逐人、逐折、逐种子的混淆矩阵。左手为 0，右手为 1。 | 9,374 |
| [interactions.csv](internal/interactions.csv) · [interaction_folds.csv](internal/interaction_folds.csv) | 图 15 的四种条件及交互量。按人计算 both − a − b + base，再求平均。 | 7、35 |
| [spatial_controls.csv](internal/spatial_controls.csv) | 图 16 控制可训练参数量或特征数后的配对分差。 | 4 |
| [shallow_followup.csv](internal/shallow_followup.csv) · [eegnet_followup.csv](internal/eegnet_followup.csv) | Shallow 的 `relu_mean` 减 `no_log`，EEGNet 的去逐通道卷积减去逐点卷积。 | 各 1 |
| [structure.csv](internal/structure.csv) | 每次运行的参数量、可训练参数量或 SVM 特征数。 | 430 |
| [weights.csv](internal/weights.csv) | 35 个原模型和 395 个重训变体的配置与文件指纹。目录见运行说明。 | 430 |

[input.json](internal/input.json) 记录输入信号和试次顺序的校验值。`counts.csv` 足以复算图里的 BA。ROC-AUC 需要逐试次的连续分数，在每折、每个种子内单独计算，再按该折测试人数加权平均。

## 三轮五折的主实验

| 文件 | 含义 | 行数 |
| --- | --- | ---: |
| [models.csv](main/models.csv) | 每个模型的主成绩、三轮平均值和逐人分布。 | 3 |
| [subjects.csv](main/subjects.csv) | 每位受试者按训练种子和轮次平均后的成绩。 | 327 |
| [paired.csv](main/paired.csv) | 两个主模型之间的逐人 BA 差、95% 描述区间和人数。 | 3 |
| [paired_subjects.csv](main/paired_subjects.csv) | 每个人的模型间 BA 和两类召回率之差。 | 327 |
| [comparisons.csv](main/comparisons.csv) | 两个主模型的 BA、左右手召回率、宏 F1 之差，按 first 减 second。 | 12 |
| [repeats.csv](main/repeats.csv) | 每一轮、每个训练种子的 109 人平均 BA。 | 21 |
| [outer_metrics.csv](main/outer_metrics.csv) | 外层测试记录，subject_ba 为逐人等权的 BA，ba 为合并试次后的 BA。 | 105 |
| [roles.csv](main/roles.csv) | 每折的训练组、测试组和内层三折角色。 | 1635 |
| [choices.csv](main/choices.csv) | 选定配置、训练轮数、内层验证 BA。 | 45 |
| [validation.csv](main/validation.csv) | 每个外层划分中，各候选配置的内层最佳验证分。以 pp 结尾的列直接用百分点。 | 15 |
| [refits.csv](main/refits.csv) | 各折选定配置后的重训时间和设备。 | 105 |
| [costs.csv](main/costs.csv) | 网络参数、文件大小、训练与 CPU 推理时间汇总。 | 3 |
| [cpu_samples.csv](main/cpu_samples.csv) | 逐试次推理毫秒数，每个模型 175 次。 | 525 |
| [cpu_folds.csv](main/cpu_folds.csv) | 每折的推理时间中位数和原文件大小。 | 15 |
| [weight_replay.csv](main/weight_replay.csv) | 外层权重重放。cli 为项目默认运行方式，cpu_predict 为纯 CPU 重放。 | 105 |

## 时间窗

| 文件 | 含义 | 行数 |
| --- | --- | ---: |
| [scores.csv](windows/scores.csv) | 五种时间窗各自的平均 BA 及区间。 | 15 |
| [subject_ba.csv](windows/subject_ba.csv) | 各人左右手召回率及 BA。 | 1635 |
| [contrasts.csv](windows/contrasts.csv) | 后移对原窗口、第一秒对提示前、第二秒对第一秒。 | 9 |
| [differences.csv](windows/differences.csv) | 一名受试者在同一折两种时间窗上的 BA 和分差。 | 981 |
| [fold_contrasts.csv](windows/fold_contrasts.csv) | 每折的时间窗分差和变化方向。 | 45 |
| [folds.csv](windows/folds.csv) | 各折、种子和时间窗的混淆矩阵。 | 175 |
| [precue_order.csv](windows/precue_order.csv) | 提示前结果，另列排除每段首次提示和均衡前后提示顺序的事后检查。 | 3 |

## 电极与频带

| 文件 | 含义 | 行数 |
| --- | --- | ---: |
| [electrodes.csv](effects/electrodes.csv) | 保留的电极及输入顺序，名称中的 Z 对应标准写法的小写 z。 | 97 |
| [scores.csv](effects/scores.csv) | 各条件的逐人平均 BA 和区间。 | 30 |
| [subject_ba.csv](effects/subject_ba.csv) | 每名受试者的 BA、左右手召回率。 | 3270 |
| [contrasts.csv](effects/contrasts.csv) | 电极删减、位置、分量数、屏蔽和重放的配对结果。 | 31 |
| [differences.csv](effects/differences.csv) | 逐人配对差。 | 3379 |
| [fold_contrasts.csv](effects/fold_contrasts.csv) | 各折的平均 BA 变化和人数。 | 155 |
| [fold_metrics.csv](effects/fold_metrics.csv) | 条件、模型、折号、种子、留出组预测和混淆矩阵。6 行 same-fit 复用原条件。 | 330 |
| [seed_deltas.csv](effects/seed_deltas.csv) | 时间窗、电极、频带三组结果按训练种子拆分。 | 77 |
| [band_pairs.csv](effects/band_pairs.csv) | 屏蔽不同频带的两两事后比较，first 减 second。 | 18 |
| [spectral_masks.csv](effects/spectral_masks.csv) | 频带上下界、屏蔽的频点数、残余及其他频点误差。 | 20 |
| [weight_replay.csv](effects/weight_replay.csv) | 原始 35 份权重在完整输入上的重放核对。 | 35 |
