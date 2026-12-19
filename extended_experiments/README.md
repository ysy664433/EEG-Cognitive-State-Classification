# 左右手运动想象分类的十模型实验记录

[结果解读](reports/v2/READOUT.md) · [汇总 CSV](reports/v2/model_comparison.csv) · [逐折指标](reports/v2/outer_metrics.csv) · [实验设计](rebuild/PROTOCOL.md) · [复核与重跑](rebuild/README.md) · [数据和引用](NOTICE.md)

如果训练时没有见过某位被试，模型还能分清左手和右手提示吗？我们在 EEGMMIDB 的 **109 名被试、4,917 个试次**上比较了五种传统方法和五种神经网络。CNN-LSTM 和 Shallow 的平均平衡准确率都约为 77%，两者的差距不足以支持稳定排名。

本目录保留了最初十个模型的训练和测试结果。项目首页的十模型对比沿用了其中七个模型的测试集预测。FBCSP + SVM、ShallowFBCSPNet 和 EEGNet 使用相同的受试者划分重新训练，具体实现见下文。

![十种方法的逐人平衡准确率、95% 描述区间与个体差异](reports/v2/overview.png)

## 怎么查看

- **模型结构与诊断**　点击模型名称查看结构图，点击“诊断”查看混淆矩阵、ROC 和 PR 曲线。各模型的图采用第一轮五折、训练种子 113 的结果。下表汇总三轮五折。
- **逐试次查看**　下载并解压整个目录，在浏览器中打开[离线交互报告](reports/v2/index.html)，可查看 4,917 个试次及十个模型的预测。页面使用存档记录，不加载权重或接收新信号。
- **复核结果**　当前目录只保留报告、配置和说明。校验和训练脚本在[完整实验归档](https://github.com/ysy664433/EEG-Cognitive-State-Classification/tree/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments)中，运行方法见[复核说明](rebuild/README.md)。

## 主结果

每位被试的平衡准确率（BA）＝（左手召回率＋右手召回率）÷ 2。先在同一被试内平均划分和训练种子，再给 109 人相同权重。表中宏 F1 也先按被试计算。区间来自 20,000 次按被试重采样，描述已完成拟合下的个体差异。

| 模型与结构图 | 平均 BA | 95% 描述区间 | 宏 F1 | 训练与诊断 |
|---|---:|---:|---:|---|
| [CNN-LSTM](reports/v2/models/cnn_lstm/architecture.png) | 77.45% | 75.48–79.42% | 76.57% | [训练](reports/v2/models/cnn_lstm/learning.png) · [诊断](reports/v2/models/cnn_lstm/diagnostics.png) |
| [Shallow](reports/v2/models/shallow/architecture.png) | 77.35% | 75.47–79.26% | 76.12% | [训练](reports/v2/models/shallow/learning.png) · [诊断](reports/v2/models/shallow/diagnostics.png) |
| [EEGNet](reports/v2/models/eegnet/architecture.png) | 76.23% | 74.36–78.15% | 74.98% | [训练](reports/v2/models/eegnet/learning.png) · [诊断](reports/v2/models/eegnet/diagnostics.png) |
| [CNN](reports/v2/models/cnn/architecture.png) | 68.04% | 66.26–69.88% | 64.93% | [训练](reports/v2/models/cnn/learning.png) · [诊断](reports/v2/models/cnn/diagnostics.png) |
| [LSTM](reports/v2/models/lstm/architecture.png) | 63.65% | 61.95–65.35% | 60.91% | [训练](reports/v2/models/lstm/learning.png) · [诊断](reports/v2/models/lstm/diagnostics.png) |
| [切空间逻辑回归](reports/v2/models/ts_lr/architecture.png) | 61.91% | 60.28–63.61% | 58.91% | [选参](reports/v2/models/ts_lr/learning.png) · [诊断](reports/v2/models/ts_lr/diagnostics.png) |
| [CSP-SVM](reports/v2/models/csp_svm/architecture.png) | 61.26% | 59.44–63.14% | 56.49% | [选参](reports/v2/models/csp_svm/learning.png) · [诊断](reports/v2/models/csp_svm/diagnostics.png) |
| [频带 SVM](reports/v2/models/band_svm/architecture.png) | 56.20% | 54.80–57.66% | 52.09% | [选参](reports/v2/models/band_svm/learning.png) · [诊断](reports/v2/models/band_svm/diagnostics.png) |
| [随机森林](reports/v2/models/random_forest/architecture.png) | 53.69% | 52.66–54.75% | 50.93% | [选参](reports/v2/models/random_forest/learning.png) · [诊断](reports/v2/models/random_forest/diagnostics.png) |
| [KNN](reports/v2/models/knn/architecture.png) | 50.59% | 49.65–51.54% | 49.20% | [选参](reports/v2/models/knn/learning.png) · [诊断](reports/v2/models/knn/diagnostics.png) |

### 哪些差异值得关注？

- **前两种方法很接近。** 在同一被试上做差，CNN-LSTM 比 Shallow 平均高 0.09 个百分点，95% 配对区间为 −1.19 至 +1.39。差值按未四舍五入的数据计算。[配对图](reports/v2/paired.png) · [配对数据](reports/v2/paired_models.csv)
- **怎样读取时间序列很重要。** 同一 CNN-LSTM 在固定预算下，用时间均值替代末时刻读出，逐人 BA 提高 12.76 个百分点。不能把 CNN-LSTM 与 CNN 的全部差距归因于循环层。[读出与时窗对照](reports/v2/paired_conditions.csv)
- **结果不等于识别出纯运动想象。** 同样用 3 秒输入，起点从提示时刻后移 1 秒，CNN-LSTM 的 BA 下降 18.04 个百分点。窗口两端的内容都变了，现有数据不能排除视觉提示、注意或眼动的影响。连续双向滤波也不代表实时处理。[通道与时窗](reports/v2/controls.png) · [其余对照](reports/v2/effects.png)

## 实验是怎样划分的？

1. 使用 R04、R08、R12 的左右手运动想象提示，左为 0、右为 1。统一到 160 Hz，4–40 Hz 连续双向滤波，主输入为提示起 3 秒的 64 通道信号。原始任务中一条不足 3 秒的记录不计入。
2. **按人分组**：三次独立打乱被试名单（`61031 / 61033 / 61051`），每次做五折。每折保留 21 或 22 人用于外层测试，剩余 87 或 88 人内部再做三折选参。同一人的所有试次始终同组。每人每次划分恰好外测一次。
3. **训练和选模**：只在相应训练组拟合标准化、空间滤波器及分类器。内层验证选择超参数与轮次后，用全部外层训练人群从头拟合。神经网络和随机森林用 `113 / 227 / 349` 三个训练种子，确定性方法每折拟合一次。没有按测试分数挑种子。
4. **统计范围**　主表包含 330 次外层评价。多数消融只使用第一轮五折。加上其他对照共 1,830 次评价，其中 600 次使用已训练的模型测试输入扰动。

[划分与候选](reports/v2/design.json) · [选参记录](reports/v2/selections.csv) · [各次重拟合](reports/v2/refits.csv) · [逐人结果](reports/v2/subject_scores.csv) · [重复与种子](reports/v2/repeats.csv) · [成本记录](reports/v2/latency.csv)

## 为什么有些模型的分数与项目首页不同？

| 实验 | 训练与评价 | 适合回答的问题 |
|---|---|---|
| [十模型固定测试组](reports/final_v1/comparison.csv) | 92 人用于开发和重训，17 人用于测试 | 固定测试组上各模型的成绩 |
| **十模型三轮五折（上表）** | 109 人按人分组，外层五折重复三次，内层三折选参 | 更换训练组和测试组后，各模型的表现和个体差异 |
| 三模型早期实验 | 76 人训练、16 人验证、17 人测试，另做过一次按人五折 | 固定测试组和单轮五折的成绩 |
| 项目首页的三个主模型 | 和上表使用相同的 109 人、4,917 个试次及三轮五折划分 | 三个主模型的平均成绩，以及改变时间窗、电极或频带的影响 |

上表中的 CSP-SVM 在整个频带内学习一组空间投影，频带 SVM 使用各通道的频带功率。项目首页的 FBCSP + SVM 在每个子频带分别学习空间投影。上表中的 Shallow 和 EEGNet 由我们用 PyTorch 实现，项目首页的两个网络使用 Braindecode。两张表保留了各自训练得到的分数。

[网络和传统模型的定义](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments/experiments/models.py) · [候选参数和训练实现](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments/experiments/study_models.py) · [方法出处](NOTICE.md)

本目录保留[逐折指标](reports/v2/outer_metrics.csv)、[选参记录](reports/v2/selections.csv)和[实验设置](rebuild/PROTOCOL.md)。原始脑电、训练缓存和权重另行存放。
