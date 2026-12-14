# 左右手运动想象 EEG 分类：十种方法的跨被试比较

[结果解读](reports/v2/READOUT.md) · [汇总 CSV](reports/v2/model_comparison.csv) · [逐折指标](reports/v2/outer_metrics.csv) · [实验设计](rebuild/PROTOCOL.md) · [复核与重跑](rebuild/README.md) · [数据和引用](NOTICE.md)

如果训练时没有见过某位被试，模型还能分清左手和右手提示吗？我们在 EEGMMIDB 的 **109 名被试、4,917 个试次**上比较了五种传统方法和五种神经网络。CNN-LSTM 和 Shallow 的平均平衡准确率都约为 77%，两者的差距不足以支持稳定排名。

本目录保存的是**十模型 V2 扩展实验**，不替代小组的 FBCSP + SVM、ShallowFBCSPNet、EEGNet 三模型主实验。两组使用同一公开数据源，但训练人数、模型实现和选模规则不同，不能把两张表拼成一张排行榜。

![十种方法的逐人平衡准确率、95% 描述区间与个体差异](reports/v2/overview.png)

## 怎么查看

- **在 GitHub 上**：点击下表模型名看结构图，点击“诊断”看混淆矩阵、ROC 和 PR 曲线。各模型的图展示第一次五折、固定种子 113 的结果，不是主表的多次平均。
- **离线交互**：下载并解压整个目录，双击 [reports/v2/index.html](reports/v2/index.html)。可逐条查看 4,917 个试次及十种方法的已存预测。页面不联网、不加载权重，也不接收新的脑电信号。不要只下载 HTML。
- **独立复核**：在本目录运行 `python -B verify.py`（Python 3.11 或以上，仅标准库）。无需 EDF、GPU 或训练环境。重跑训练另见[复现说明](rebuild/README.md)。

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
4. **统计范围**：主表有 330 次外层评价。多数消融仅使用第一次五折；加上对照共 1,830 次评价，其中 600 次是复用已训练模型的扰动测试，并非 1,830 次独立训练。历史上使用过这些数据，所有分数都是回顾性评价，不是新招募人群的盲测。

[划分与候选](reports/v2/design.json) · [选参记录](reports/v2/selections.csv) · [各次重拟合](reports/v2/refits.csv) · [逐人结果](reports/v2/subject_scores.csv) · [重复与种子](reports/v2/repeats.csv) · [成本记录](reports/v2/latency.csv)

## 和其他实验的关系

| 实验 | 训练与评价 | 适合回答的问题 |
|---|---|---|
| [十模型 V1 历史表](reports/final_v1/comparison.csv) | 92 人开发后重训，在固定 17 人上评价 | 旧版在固定测试组的表现 |
| **十模型 V2（本目录主表）** | 109 人，三次外层五折，每折内层三折选参 | 变更训练、测试人群时，十种方法的表现和个体差异 |
| 小组三模型 | 主实验固定 76 人训练、16 人验证、17 人复测；另一次按人五折 | 在小组规定的三条建模路线下进行比较 |

旧版 CSP-SVM 只在宽带上学一组空间投影；频带 SVM 用各通道频带功率，二者都不是逐带学习空间投影的 FBCSP。V2 的 Shallow 和 EEGNet 使用本项目的 PyTorch 实现，不是直接调用 Braindecode。见[基础结构](experiments/models.py)、[正式候选与实现](experiments/study_models.py)和[方法出处](NOTICE.md)。

`reports/v2/` 保存原始发布结果；`rebuild/` 包含嵌套交叉验证、拟合、统计和复核代码；`experiments/` 与 `configs/` 保留方法定义和历史流程。原始脑电、训练缓存和模型权重均不随仓库分发。
