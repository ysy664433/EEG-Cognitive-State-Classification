# 综合实验

本目录的脚本一次分析一折、一个种子。查看已完成的[三主模型五折消融与频带屏蔽](../results/analysis/supplement.md)或[三轮主实验](../results/analysis/README.md)。这里的 `bands/` 脚本研究传统模型的频带特征，和三主模型测试时屏蔽信号频带的做法不同。

从仓库根目录运行。分类性能、跨被试泛化和信号鲁棒性实验的 `config.yaml` 可以用 `models: core` 选择三个主模型，用 `models: all` 选择全部十个模型，也可填写列表，如 `[eegnet, cnn]`。频带消融仅适用于 `band_svm`、`random_forest` 和 `knn`。

如需运行以下脚本，先用 `python -m models test core` 生成三个主模型的结果，在分析配置中选 `models: core`。默认使用第一轮第一折和种子 113。测试全部模型可使用[主实验权重](../models/README.md#已有权重时怎样运行)和 `python -m models test all`。

| 实验 | 输入 | 运行与绘图 |
|---|---|---|
| [分类性能](comparison/README.md) | metrics.json | `python experiments/comparison/run.py` 和 `python experiments/comparison/plot.py` |
| [跨被试泛化](subjects/README.md) | predictions.npz | `python experiments/subjects/run.py` 和 `python experiments/subjects/plot.py` |
| [信号鲁棒性](robustness/README.md) | 模型权重、测试信号 | `python experiments/robustness/run.py` 和 `python experiments/robustness/plot.py` |
| [频带消融](bands/README.md) | 已选参数、训练与测试特征 | `python experiments/bands/run.py` 和 `python experiments/bands/plot.py` |

同一配置再次运行会覆盖之前的结果。`delta` 等于改变条件后的 BA 减去基线 BA。修改配置后，先重新生成结果，再绘图。

本目录每次分析一折、一个种子。[此前十模型实验](../extended_experiments/README.md)的主表汇总三轮五折。复算该表请使用[对应的训练和复核程序](../extended_experiments/rebuild/README.md)。
