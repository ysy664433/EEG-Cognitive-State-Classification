# 左右手运动想象分类实验

[主实验图册](experiment-results.pdf) · [调参与训练曲线](tuning/README.md) · [输入消融图册](ablations.pdf) · [输入消融交互图（下载 HTML 后打开）](ablations.html) · [模型内部消融](internal.md) · [两条实际预测](example.md)

我们用提示后的三秒脑电区分左手和右手运动想象。ShallowFBCSPNet（简称 Shallow）的平均平衡准确率最高。把这三秒往后移一秒，三个模型的成绩都落到 60% 左右。

## 为什么重点分析这三个模型？

换一位训练时没见过的人，怎样从三秒脑电里区分左手和右手？[项目最初的方案](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/990bdf1a3492ea8cf1f2367f399f8216bb2ee1c6/README.md#L25-L53)选了三种有联系的做法。

- **FBCSP + SVM** 在预设的频带内学习空间滤波器，用整段信号的对数方差分类，提供传统方法的基准。
- **ShallowFBCSPNet** 也利用功率特征，通过训练学习时间和空间滤波器，并保留不同时间段的局部功率。它让我们比较两种提取功率特征的做法。
- **EEGNet** 用紧凑的卷积结构检验参数量和分类表现的关系。它有 2,418 个可训练参数，约为 Shallow 的 1/44，两者平均平衡准确率（BA）相差 1.17 个百分点。

[另七个模型](comparison/README.md)用相同的受试者划分，帮助判断三种方法在更广范围内的表现。三个主模型分列第 1、3、5 名。排名第 2 的 CNN-LSTM 为 77.45%，只比 Shallow 低 0.17 个百分点，逐人配对分差的 95% 描述区间包含零，两者难分高下。

每个主模型都在训练人员中做了[三折调参](tuning/README.md)。得到留出人员的测试成绩后，我们继续比较时间窗、电极和频带，考察哪些输入变化会削弱两个网络相对传统方法的优势。

## 三个主模型的成绩

| 模型 | BA | BA 的 95% 描述区间 | 准确率 | 宏 F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| ShallowFBCSPNet | 77.62% | 75.72% 至 79.52% | 77.56% | 76.41% | 0.8634 |
| EEGNet | 76.45% | 74.43% 至 78.49% | 76.36% | 74.95% | 0.8446 |
| FBCSP + SVM | 66.46% | 64.52% 至 68.46% | 66.26% | 63.68% | 0.7236 |

BA 是平衡准确率。比如某个人左手识别率为 80%，右手为 60%，他的 BA 就是 70%。我们先算每个人的成绩，再给 109 人相同的权重。

![三轮五折的主实验成绩，以及同一个人使用不同模型时的 BA 分差](figures/01-primary.png)

Shallow 和 EEGNet 的平均 BA 相差 1.17 个百分点。逐人比较，68 人用 Shallow 得分更高，40 人用 EEGNet 更高，1 人持平。

## 改变哪些输入，成绩会下降？

![三种输入变化下各模型的平均 BA 分差，时间窗和电极重训，频带测试固定权重](figures/02-ablation-map.png)

- **时间窗**　晚一秒开始取信号，三个模型都下降。Shallow 从 78.06% 降至 60.24%。只取一秒重新训练，提示后第一秒得分最高。
- **电极**　只保留 C3、Cz、C4，两个网络的 BA 均降至约 61%。同样保留 15 个电极，FBCSP 在运动区比在后部平均高 4.82 个百分点。
- **频带**　固定模型权重后，屏蔽 8-13 Hz 时，FBCSP 和 EEGNet 的平均降幅最大。Shallow 在屏蔽 13-30 Hz 时平均降幅最大。

主实验汇总三轮五折。消融和频带测试只用第一轮五折，所以 Shallow 的起点是 78.06%，主实验三轮平均为 77.62%。所有分差都在舍入前计算。

[逐项查看消融结果](supplement.md) · [分组、选参与计算开销](method.md) · [查数据表](data/README.md) · [训练与测试代码](../../experiments/ablations/README.md) · [补充权重与预测记录](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/tag/three-models-ablations-254)

## 模型如何利用不同电极的信号？

保留全部 64 个电极，把空间卷积换成电极等权平均，Shallow 和 EEGNet 的 BA 都降到 52% 左右。让空间卷积保留随机初值、训练其他层，两者分别能达到 69.36% 和 61.87%。两组对照中，同一网络可训练的参数一样多，成绩却相差约 18 和 10 个百分点。

[查看三模型的 31 项内部消融和 7 组联合对照](internal.md) · [逐折成绩](data/internal/by_fold.csv) · [实验代码](../../experiments/internal_ablations/README.md)

## 数据与附录

数据来自 Schalk（2009）的 [EEGMMIDB 1.0.0](https://doi.org/10.13026/C28G6P)。选取 R04、R08、R12 三组记录，共 109 名受试者、4,917 个有效试次。

[逐折选参记录](../course_three/README.md) · [模型原理与运行方法](../../models/README.md) · [附录　十模型横向对比](comparison/README.md)
