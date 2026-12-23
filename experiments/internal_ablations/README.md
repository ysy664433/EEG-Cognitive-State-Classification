# 复现三个主模型的内部消融

[查看图 14–16 和结论](../../results/analysis/internal.md) · [参数与结果表](../../results/analysis/data/README.md#模型内部消融) · [输入消融](../ablations/README.md)

输入固定为提示后 0–3 秒、64 个电极。第一轮外层五折按人划分，变体沿用完整模型在各折选定的超参数和训练轮数。改动一个组件后重新训练，比较同一批测试人员的平衡准确率。

## 只看成绩或重画图

在仓库根目录执行。查看计划只需要 Python，复算成绩用 NumPy 和 pandas。绘图环境见[绘图说明](../plotting/README.md)。

```bash
python -m experiments.internal_ablations plan
python -m experiments.internal_ablations check
python experiments/plotting/14_internal.py --all
python experiments/plotting/15_grids.py
python experiments/plotting/16_spatial.py
```

`check` 从 [9,374 行逐人计数](../../results/analysis/data/internal/counts.csv)复算分差、配对区间和联合消融。上面的命令不读取脑电或权重。图片写入 `experiments/plotting/outputs/`，`--all` 额外生成三个模型的单图。批量命令 `python experiments/plotting/plot.py` 也包含这三张组合图。

## 实验清单

| 模型 | 改动 | 基准权重 | 新增权重 | 比较内容 |
| --- | ---: | ---: | ---: | --- |
| Shallow | 11 | 15 | 165 | 平方、对数、池化、批归一化、Dropout 和时空卷积 |
| EEGNet | 11 | 15 | 165 | 两段卷积、批归一化、ELU、Dropout 和空间平均 |
| FBCSP + SVM | 9 | 5 | 65 | 频带、CSP、方差变换、标准化、协方差和随机投影 |
| 合计 | 31 | 35 | 395 | 7 组联合对照共用上面的单项与基准 |

两个网络每折用 113、227、349 三个种子。常规 SVM 每折拟合一次，随机投影的两个对照每折各用三个种子。条件名见[汇总表](../../results/analysis/data/internal/summary.csv)的 `condition` 列，中文含义在 `label` 列。

| 图表 | 绘图脚本 | 数据来源 |
| --- | --- | --- |
| [14 三模型内部消融](../../results/analysis/figures/14-internal.png) | [14_internal.py](../plotting/14_internal.py) | [各变体 BA 与配对分差](../../results/analysis/data/internal/summary.csv) |
| [15 联合消融](../../results/analysis/figures/15-grids.png) | [15_grids.py](../plotting/15_grids.py) | [七组交互量](../../results/analysis/data/internal/interactions.csv) |
| [16 空间处理对照](../../results/analysis/figures/16-spatial.png) | [16_spatial.py](../plotting/16_spatial.py) | [各条件 BA](../../results/analysis/data/internal/summary.csv) 与 [配对比较](../../results/analysis/data/internal/spatial_controls.csv) |

## 用已有权重重新预测

1. 按[数据说明](../../data/README.md)生成 109 份预处理文件，默认放在 `data/processed/eegmmidb/subjects/`。已有同一批 NPZ 时可用 `--subjects` 指向该目录。
2. 将[主实验权重包](../../README.md#下载)里的 `models/` 放到仓库根目录。也可以用 `--models` 指向解压后的 `models/`，只需其中第一轮的 35 份基准权重。
3. 将内部消融的 `EEG-internal-weights-395.zip` 单独解压。例如解压到仓库旁的 `internal-weights/`，里面应直接包含 `weights/`。时间窗和电极实验的 254 份权重不参与本组计算。

先用一折、一个种子检查目录。这个例子会加载 Shallow 完整模型和电极平均变体各一份。

```bash
python -m experiments.internal_ablations run --replay ../internal-weights --model shallow --condition mean_space --fold r1f1 --seed 113
```

全量回放和核对用下面两条命令。程序先核对输入信号、标签顺序、人员划分和权重文件的 SHA-256，再做预测。只加载来源可信的权重。

```bash
python -m experiments.internal_ablations run --replay ../internal-weights
python -m experiments.internal_ablations check --counts experiments/internal_ablations/outputs/replay/counts.csv
```

`--counts` 用于全量结果，逐人比较每次预测的混淆矩阵。要查某个试次的连续分数，可直接使用记录包 `EEG-internal-records.zip` 中的 `records/predictions.csv.gz`。该包不参与训练或绘图。

## 只训练指定变体

保留预处理数据和主实验权重。下例只训练 EEGNet 去掉两处 ELU 后的第一折、种子 113，基准仍从主实验读取。

```bash
python -m experiments.internal_ablations plan --model eegnet --condition no_elu --fold r1f1 --seed 113
python -m experiments.internal_ablations run --fit --model eegnet --condition no_elu --fold r1f1 --seed 113
```

省略四个筛选参数会运行全部 395 份变体。`--fit` 将训练结果保存在 `outputs/weights/`，再次运行时优先使用相同数据、人员和配置的已完成权重。要从头重跑某项，可先把那一项的本地权重移到其他目录。

本次的逐试次预测、逐人计数和平均成绩分别写入 `predictions.npz`、`counts.csv` 和 `overview.csv`。全量输出在本目录的 `outputs/replay/` 或 `outputs/fit/`，筛选后的结果在对应的 `subsets/` 内。同一选择会更新同名文件。绘图读取仓库中保存的结果表，本地运行不会覆盖报告。

## 代码入口

| 文件 | 职责 |
| --- | --- |
| [protocol.py](protocol.py) | 31 项改动、7 组联合比较、各条件的种子和任务清单 |
| [run.py](run.py) | 检查输入，根据主实验选参记录训练或加载模型，输出测试结果 |
| [features.py](features.py) | FBCSP 的 9 项变体，调用主模型的滤波、CSP 和 SVM |
| [Shallow](../../models/core_shallow/model.py) · [EEGNet](../../models/core_eegnet/model.py) | 在完整网络上替换或冻结指定层，两个网络共用 [训练函数](../../models/api.py) |
| [check.py](check.py) | 按人配对，核对各折、种子、平均 BA 和交互量 |

在项目环境内运行 `python -m unittest discover -s experiments/internal_ablations/tests` 即可测试实验清单、网络结构和结果配对。测试使用构造数据及仓库里的表格。
