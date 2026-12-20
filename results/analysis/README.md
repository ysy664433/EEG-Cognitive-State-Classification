# 左右手运动想象分类实验

[完整图册](experiment-results.pdf) · [消融图册](ablations.pdf) · [交互图（下载 HTML 后打开）](ablations.html) · [两条实际预测](example.md)

我们用提示后的三秒脑电区分左手和右手运动想象。ShallowFBCSPNet（简称 Shallow）的平均平衡准确率最高。把这三秒往后移一秒，三个模型的成绩都落到 60% 左右。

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

## 数据与附录

数据来自 Schalk（2009）的 [EEGMMIDB 1.0.0](https://doi.org/10.13026/C28G6P)。选取 R04、R08、R12 三组记录，共 109 名受试者、4,917 个有效试次。

[逐折选参记录](../course_three/README.md) · [模型原理与运行方法](../../models/README.md) · [附录　十模型横向对比](comparison/README.md)
