# 综合实验

这些脚本每次只分析一个外层折、一个训练种子的结果。三轮五折的成绩见[十模型汇总](../results/ten_models/README.md)和[逐折记录](../results/ten_models/data/outer_metrics.csv)。

从仓库根目录运行。分类性能、跨被试泛化和信号鲁棒性实验的 `config.yaml` 可以用 `models: core` 选择三个核心模型，用 `models: all` 选择全部十个模型，也可填写列表，如 `[eegnet, cnn]`。频带消融仅适用于 `band_svm`、`random_forest` 和 `knn`。

默认测试第一轮第一折，种子为 113。只有三个核心模型的权重时，在配置中填 `models: core`，运行 `python -m models test core`。使用[十模型权重](../models/README.md#已有权重时怎样运行)时，运行 `python -m models test all`。

| 实验 | 输入 | 运行与绘图 |
|---|---|---|
| [分类性能](comparison/README.md) | metrics.json | `python experiments/comparison/run.py` 和 `python experiments/comparison/plot.py` |
| [跨被试泛化](subjects/README.md) | predictions.npz | `python experiments/subjects/run.py` 和 `python experiments/subjects/plot.py` |
| [信号鲁棒性](robustness/README.md) | 模型权重、测试信号 | `python experiments/robustness/run.py` 和 `python experiments/robustness/plot.py` |
| [频带消融](bands/README.md) | 已选参数、训练与测试特征 | `python experiments/bands/run.py` 和 `python experiments/bands/plot.py` |

重复运行同一配置会覆盖原结果。delta 是当前条件的 BA 减去基线 BA。更改配置后重新生成结果再绘图。历史 V2 报告使用不同的汇总范围，完整复现需要恢复旧源码。
