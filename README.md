# EEG Cognitive State Classification

利用 EEGMMIDB 的 109 名被试、4,917 个试次识别左手与右手运动想象。外层按被试分五折，重复三次，内层三折选参。每个人在每次重复中只进入一次外层测试集。

[数据准备](data/README.md) · [模型与命令](models/README.md) · [实验设计](experiments/README.md) · [结果分析](results/analysis/README.md) · [绘图](experiments/plotting/README.md) · [EEG Live](gui/README.md)

## 主实验

| 模型 | 逐人平均 BA | 逐人宏 F1 |
|---|---:|---:|
| [ShallowFBCSPNet](models/principles.md#shallow) | **77.62%** | **76.41%** |
| [EEGNet](models/principles.md#eegnet) | 76.45% | 74.95% |
| [FBCSP + SVM](models/principles.md#fbcsp-svm) | 66.46% | 63.68% |

先在每位被试内平均各次重复和种子，再对 109 人等权平均。[逐折选参](results/course_three/README.md) · [十模型比较](results/analysis/comparison/README.md) · [时间窗、电极和频带消融](results/analysis/supplement.md)

## 快速开始

建议使用 Python 3.12，在仓库根目录执行。已有环境、预处理数据和划分时，可跳过相应步骤。

```bash
python -m pip install -r requirements.txt
python data/download.py
python data/preprocess.py
python data/split.py
```

将[主实验权重](#下载)按原目录解压到仓库。以下命令分别测试默认折、预测一名被试、启动本地演示。

```bash
python -m models test core
python -m models predict shallow S004
python -m uvicorn gui.app:app --host 127.0.0.1 --port 8000
```

## 模型内部消融

把空间卷积换成 64 个电极的等权平均，再训练网络，Shallow 的 BA 从 78.06% 降到 51.82%，EEGNet 从 75.61% 降到 51.97%。这组实验用第一轮的全部五折，比较同一批被试换用不同结构后的成绩。

安装依赖后，在仓库根目录运行以下命令，先核对 31 项消融和 7 组联合对照，再重画[图 15](results/analysis/figures/15-internal.png)。无需下载脑电数据或模型权重。

```bash
python -m experiments.internal_ablations check
python experiments/plotting/15_internal.py
```

图片保存在 `experiments/plotting/outputs/combined/15-internal.png`。

[三模型的 31 项改动和 7 组联合消融](results/analysis/internal.md) · [训练与绘图](experiments/internal_ablations/README.md) · [Shallow 三轮实验的固定权重与重训方法](experiments/README.md#shallow)

另见[早期十模型实验](extended_experiments/README.md)，其分数不参与上表汇总。

## 下载

| 想做什么 | 下载文件 | 使用方法 |
| --- | --- | --- |
| 测试三个主模型或全部十个模型 | [主实验权重，330 份](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/download/ten-models-nested-330/EEG-ten-models-weights-330.zip) | 把压缩包里的 `models/` 放在仓库根目录。[测试步骤](models/README.md#已有权重时怎样运行) |
| 用已有权重重跑时间窗、电极和频带对照 | [补充权重，254 份](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/download/three-models-ablations-254/EEG-ablation-weights-254.zip) | 同时需要上面的主实验权重。补充包单独解压，按[运行说明](experiments/ablations/README.md)指定目录。 |
| 直接分析每个试次的预测和 33 组对照 | [三个主模型的预测记录](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/download/three-models-ablations-254/EEG-three-models-records.zip) | 只下载这个包即可。解压后可用 `check_results.py` 复算，无需原始脑电或权重。 |

文件校验值和使用说明见[主实验发布页](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/tag/ten-models-nested-330)和[补充实验发布页](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/tag/three-models-ablations-254)。
