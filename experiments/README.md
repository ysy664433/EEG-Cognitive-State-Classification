# 综合实验

从仓库根目录运行。分类性能、跨被试泛化和信号鲁棒性实验的 `config.yaml` 可以用 `models: core` 选择三个核心模型，用 `models: all` 选择全部十个模型，也可填写列表，如 `[eegnet, cnn]`。频带消融仅适用于 `band_svm`、`random_forest` 和 `knn`。

只有核心模型权重时，先执行 `python -m models test core`，并把要运行的实验配置改为 `models: core`。默认使用第一轮第一折和种子 113。全量十模型比较需要另外七个对照的权重和相应输出。

| 实验 | 输入 | 运行与绘图 |
|---|---|---|
| [分类性能](comparison/README.md) | metrics.json | `python experiments/comparison/run.py` 和 `python experiments/comparison/plot.py` |
| [跨被试泛化](subjects/README.md) | predictions.npz | `python experiments/subjects/run.py` 和 `python experiments/subjects/plot.py` |
| [信号鲁棒性](robustness/README.md) | 模型权重、测试信号 | `python experiments/robustness/run.py` 和 `python experiments/robustness/plot.py` |
| [频带消融](bands/README.md) | 已选参数、训练与测试特征 | `python experiments/bands/run.py` 和 `python experiments/bands/plot.py` |

每次运行分析一个折和一个种子。同一配置的结果会覆盖。delta 是当前条件的 BA 减去基线 BA。更改配置后重新生成结果再绘图。历史 V2 报告使用不同的汇总范围，完整复现需要恢复旧源码。
