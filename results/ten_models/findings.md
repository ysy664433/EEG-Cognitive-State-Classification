# 十模型对比的主要发现

[十模型总表](README.md) · [完整数值](data/models.csv) · [分组与计时](method.md) · [补充实验](supplement.md)

## Shallow 和 CNN-LSTM 的平均 BA 相差 0.17 个百分点

三轮五折中，ShallowFBCSPNet（Shallow）的平均 BA 分别比 CNN-LSTM 高 0.29、0.08 和 0.16 个百分点。按宏 F1 比较，CNN-LSTM 平均高 0.16 个百分点。

| 指标 | Shallow | CNN-LSTM | Shallow 减 CNN-LSTM | 配对 95% 描述区间 |
|---|---:|---:|---:|---:|
| 平均 BA | 77.62% | 77.45% | +0.17 | −1.10 至 1.42 |
| 宏 F1 | 76.41% | 76.57% | −0.16 | −1.54 至 1.20 |

表中分差和区间以百分点计，两项区间都跨过零。109 人中，有 18 人的 BA 相差超过 10 个百分点。这 18 人里，8 人用 Shallow 得分更高，10 人用 CNN-LSTM 得分更高。[逐人差值图](figures/03-subject-differences.png) · [配对数据](data/comparisons.csv)

## FBCSP + SVM 在五种传统方法中得分最高

FBCSP + SVM 的平均 BA 为 66.46%。与它相比，Shallow 平均高 11.16 个百分点，109 人中有 97 人得分更高。EEGNet 平均高 9.98 个百分点，95 人得分更高。[核心模型比较](figures/01-primary.png)

FBCSP + SVM 比频带 SVM 高 10.26 个百分点，比切空间逻辑回归高 4.56 个百分点。三种方法在频带处理、空间投影和选参范围上都有差别。

## Shallow 和 EEGNet 的差距主要来自左手

| 真实提示 | Shallow 召回率 | EEGNet 召回率 | 前者减后者（百分点） | 配对 95% 描述区间（百分点） |
|---|---:|---:|---:|---:|
| 左手 | 76.95% | 73.53% | +3.42 | 1.55 至 5.31 |
| 右手 | 78.29% | 79.36% | −1.07 | −2.65 至 0.50 |
| 两侧平均 BA | 77.62% | 76.45% | +1.17 | 0.25 至 2.10 |

Shallow 的左手召回率更高。右手试次中 EEGNet 得分略高，两者的差值区间跨过零。[左右手分类图](figures/04-left-right.png)

## 三轮平均分与个人成绩

Shallow 三轮平均 BA 的最大分差为 0.81 个百分点。各人的 BA 差异更大，第 10 和第 90 百分位分别为 64.34% 和 90.01%。109 人中有 40 人用 EEGNet 时 BA 更高。[个人成绩分布](figures/06-individuals.png)

## 模型大小与推理耗时

EEGNet 有 2,418 个参数，约为 Shallow（106,522 个）的 1/44。在同一台电脑上处理一条已滤波的脑电信号，EEGNet 和 Shallow 的 CPU 耗时中位数分别为 2.03 和 1.53 毫秒。CNN 最快，耗时 1.03 毫秒，平均 BA 为 68.04%。[计时条件和全部模型](method.md#cost)

[时间窗对照（待补）](supplement.md)
