# 综合实验

从仓库根目录运行。先用 `python -m models train` 训练，再用 `python -m models test` 生成测试结果。默认使用 r1f1 和种子 113。只训练部分模型时，将对应实验 config.yaml 的 models 改为列表，如 `[eegnet, cnn]`。频带消融只支持 band_svm、random_forest 和 knn。

| 实验 | 输入 | 运行与绘图 |
|---|---|---|
| [分类性能](comparison/README.md) | metrics.json | `python experiments/comparison/run.py` 和 `python experiments/comparison/plot.py` |
| [跨被试泛化](subjects/README.md) | predictions.npz | `python experiments/subjects/run.py` 和 `python experiments/subjects/plot.py` |
| [信号鲁棒性](robustness/README.md) | 模型权重、测试信号 | `python experiments/robustness/run.py` 和 `python experiments/robustness/plot.py` |
| [频带消融](bands/README.md) | 已选参数、训练与测试特征 | `python experiments/bands/run.py` 和 `python experiments/bands/plot.py` |

每次运行分析一个折和一个种子。同一配置的结果会覆盖。delta 是当前条件的 BA 减去基线 BA。更改配置后重新生成结果再绘图。历史 V2 报告使用不同的汇总范围，完整复现需要恢复旧源码。
