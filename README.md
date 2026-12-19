# EEG Cognitive State Classification

[实验结果](results/analysis/README.md) · [三主模型消融](results/analysis/supplement.md) · [十模型横向比较](results/analysis/comparison/README.md) · [补充实验代码](experiments/ablations/README.md)

## 下载

| 想做什么 | 下载文件 | 使用方法 |
| --- | --- | --- |
| 测试三个主模型或全部十个模型 | [主实验权重，330 份](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/download/ten-models-nested-330/EEG-ten-models-weights-330.zip) | 把压缩包里的 `models/` 放在仓库根目录。[测试步骤](models/README.md#已有权重时怎样运行) |
| 用已有权重重跑时间窗、电极和频带对照 | [补充权重，254 份](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/download/three-models-ablations-254/EEG-ablation-weights-254.zip) | 同时需要上面的主实验权重。补充包单独解压，按[运行说明](experiments/ablations/README.md)指定目录。 |
| 直接分析每个试次的预测和 33 组对照 | [三个主模型的预测记录](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/download/three-models-ablations-254/EEG-three-models-records.zip) | 只下载这个包即可。解压后可用 `check_results.py` 复算，无需原始脑电或权重。 |

文件校验值和使用说明见[主实验发布页](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/tag/ten-models-nested-330)和[补充实验发布页](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/tag/three-models-ablations-254)。

## 三个主模型的跨被试表现

换一个训练时没见过的人，模型还能分清左手和右手运动想象吗？我们用 EEGMMIDB 的 109 名受试者、4,917 个试次做分类。每折留出一组受试者测试，另外四组用于训练和选参。外层五折重复三次，内层三折选参。每个人的平衡准确率（BA）是左右手召回率的平均值，最后对 109 人等权平均。

| 主模型 | 提取特征的方法 | 逐人平均 BA | 逐人宏 F1 |
|---|---|---:|---:|
| [FBCSP + SVM](models/core_fbcsp_svm/README.md) | 分频带学习空间滤波器，再用 SVM 分类 | 66.46% | 63.68% |
| [ShallowFBCSPNet](models/core_shallow/README.md) | 时间和空间卷积后估计局部功率 | **77.62%** | **76.41%** |
| [EEGNet](models/core_eegnet/README.md) | 深度空间卷积和可分离卷积 | 76.45% | 74.95% |

ShallowFBCSPNet 的平均 BA 比 EEGNet 高 1.17 个百分点，比 FBCSP + SVM 高 11.16 个百分点。逐人比较两个网络，68 人用 ShallowFBCSPNet 时得分更高，40 人用 EEGNet 时更高，1 人持平。

## 输入变化会怎样影响分类？

主实验截取提示后 0 到 3 秒。我们在第一轮五折中把时间窗后移一秒，三个模型的 BA 都降到 60% 左右。ShallowFBCSPNet 和 FBCSP + SVM 的差距从 11.57 个百分点缩小到 0.63 个百分点。下图的基准是第一轮五折，上表是三轮平均。

[![时间窗变化、电极删减和频带屏蔽对三个主模型的影响](results/analysis/figures/02-ablation-map.png)](results/analysis/supplement.md)

更换时间窗和电极后重新训练。屏蔽频带时保持权重不变，只改变测试信号。单独比较提示后的前两秒，三个模型都在第一秒得分更高。视觉提示和运动准备也可能影响这一秒的信号。

[消融与频带敏感性](results/analysis/supplement.md) · [逐折数据](results/course_three/README.md) · [参数与计算开销](results/analysis/method.md) · [同一试次的三种判断](results/analysis/example.md)

## 从哪里开始看

- **模型原理**　上表中的模型名称链接到公式和计算示例。三种方法在同一批人上的表现见[逐人对比图](results/course_three/main.png)。
- **查参数和成绩**　先看[结果文件说明](results/course_three/README.md#每个文件看什么)。[Shallow 第一折示例](results/course_three/README.md#第一轮第一折的选参示例)演示怎样从 4 组候选找到入选参数、测试分数和总成绩。
- **读代码或复现**　[模型文件说明](models/README.md#每个文件看什么)列出模型结构、参数配置和运行入口。[数据说明](data/README.md)介绍试次预处理和人员划分。

## 当前项目结构

| 目录 | 内容 |
|---|---|
| [data](data/README.md) | 下载、预处理、按被试生成嵌套交叉验证划分 |
| [models](models/README.md) | 三个主模型和七个参考模型的训练、测试和预测接口 |
| [results/course_three](results/course_three/README.md) | 三个主模型的汇总图、选参记录和逐折指标 |
| [results/analysis](results/analysis/README.md) | 时间窗、电极和频带实验，逐人结果及十模型横向对比附录 |
| [experiments](experiments/README.md) | [三个主模型的五折补充实验](experiments/ablations/README.md)，以及单折性能、泛化和鲁棒性分析 |
| [extended_experiments](extended_experiments/README.md) | 此前十模型实验的图表、逐折成绩和复核方法 |

## 运行主模型

在仓库根目录运行 `python -m pip install -r requirements-course.txt` 安装实验所用依赖。从零准备数据时，依次执行 `python data/download.py`、`python data/preprocess.py`、`python data/split.py`。

准备好预处理数据、划分和配套权重后，可以一次测试三个主模型，也可以单独运行 ShallowFBCSPNet。默认使用第一轮第一折、种子 113。

```bash
python -m models test core
python -m models predict shallow S004
```

[主实验权重包](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/tag/ten-models-nested-330)包含三个主模型的 105 份权重和七个参考模型的 225 份权重。运行 `python -m models test core --fold all --seed all` 可测试三个主模型的全部外层权重。单折结果和三轮平均的区别见[汇总方法](results/analysis/method.md)。

从头训练默认折用 `python -m models train core`，会覆盖同名权重。详见[模型目录与命令](models/README.md)。

<details>
<summary>早期三模型项目方案（历史记录，路径和命令已过时）</summary>

**基于传统机器学习与 EEG 专用深度学习的左右手运动想象分类系统**

## 1. 项目简介

本项目旨在利用 Motor Movement/Imagery Dataset（EEGMMIDB），结合传统机器学习与深度学习方法，实现对左右手运动想象的脑电分类。

项目选取三种具有代表性的分类模型，从传统人工特征提取到深度学习自动特征学习，逐步研究不同特征提取方法和网络结构对 EEG 分类性能的影响。

项目主要分为三个部分：

1. **数据集管理**：统一完成 EEG 数据集的下载、读取、预处理和数据划分，为所有模型提供统一的数据接口。
2. **模型训练与测试**：分别实现三种具有不同特征学习机制的分类模型，完成模型训练、测试、预测及实验分析。
3. **结果可视化**：对模型结构、训练过程、分类结果及模型性能进行可视化，最终形成完整的 EEG 分类演示系统。

### 1.1 项目目标

- 建立完整的 EEG 数据处理与分类流程。
- 比较传统人工特征提取与深度学习自动特征提取的分类效果。
- 研究不同 EEG 专用网络结构对运动想象分类性能的影响。
- 分析不同脑电频段及电极通道对分类结果的贡献。
- 探索不同模型在跨被试场景下的泛化能力。
- 建立 EEG 信号分类的可视化演示系统。

### 1.2 模型列表

本项目采用以下三种模型：

| 模型阶段 | 模型名称 | 模型类别 | 核心方法 |
|---|---|---|---|
| 第一阶段 | FBCSP + SVM | 传统机器学习 | 滤波器组、共同空间模式、支持向量机 |
| 第二阶段 | ShallowFBCSPNet | EEG 专用深度学习 | 时间卷积、空间卷积、功率特征学习 |
| 第三阶段 | EEGNet | EEG 专用深度学习 | 时间卷积、深度卷积、深度可分离卷积 |

三个模型形成以下研究思路：

**FBCSP + SVM**

通过人工设计的频率和空间特征完成 EEG 分类，建立传统机器学习基准。

↓

**ShallowFBCSPNet**

借鉴传统 FBCSP 的特征提取思想，利用神经网络自动学习 EEG 特征。

↓

**EEGNet**

采用紧凑型卷积网络结构，进一步研究不同 EEG 专用网络架构的分类性能和参数效率。

---

## 2. 项目目录结构

```text
EEG-Cognitive-State-Classification/
│
├── data/
|   |                        # 统一数据集管理
│   ├── download.py               # 数据集下载
│   ├── preprocess.py             # 数据预处理
│   ├── split.py                  # 数据集划分
│   └── README.md                 # 数据集说明
│
├── models/                       # 三种分类模型
│   │
│   ├── FBCSP_SVM/
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── test.py
│   │   ├── predict.py
│   │   ├── config.yaml
│   │   ├── README.md
│   │   ├── weights/
│   │   └── outputs/
│   │
│   ├── ShallowFBCSPNet/
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── test.py
│   │   ├── predict.py
│   │   ├── config.yaml
│   │   ├── README.md
│   │   ├── weights/
│   │   └── outputs/
│   │
│   └── EEGNet/
│       ├── model.py
│       ├── train.py
│       ├── test.py
│       ├── predict.py
│       ├── config.yaml
│       ├── README.md
│       ├── weights/
│       └── outputs/
│
├── gui/                          # GUI 演示系统
│   ├── app.py                    # GUI 主程序
│   ├── components.py             # 界面组件
│   ├── visualization.py          # 可视化组件
│   ├── model_loader.py           # 模型加载
│   └── README.md                 # GUI 使用说明
│
├── README.md                     # 项目总说明
├── requirements.txt              # 项目依赖
└── .gitignore                    # Git 忽略文件
```
---

## 3. 数据集管理

数据集的下载、预处理和划分统一由 `data/` 文件夹负责。

具体数据集介绍、下载方法、预处理流程和划分结果，请参考 `data/README.md`。

### 3.1 数据集统一管理

本项目使用 PhysioNet 提供的 EEGMMIDB 数据集，主要使用其中的 R04、R08、R12 三轮左右手运动想象实验。

数据集基本信息：

| 项目 | 内容 |
|---|---|
| 受试者 | 109 人 |
| EEG 通道 | 64 个 |
| 采样率 | 160 Hz |
| 数据格式 | EDF+ |
| 使用轮次 | R04、R08、R12 |
| 分类任务 | 左手、右手运动想象 |
| 分类类别 | 2 类 |


### 3.2 数据预处理

主要处理内容：

1. 使用 MNE 读取 EDF 数据。
2. 提取 EEG 通道，统一采样率为 160 Hz。
3. 将 EEG 信号单位从 V 转换为 μV。
4. 使用四阶 Butterworth 滤波器进行 4–40 Hz 带通滤波。
5. 根据 T1、T2 事件提取左右手运动想象数据。
6. 从动作提示开始截取 3 秒 EEG 信号。
7. 使用 Welch 方法提取 Theta、Alpha、Beta 和低 Gamma 四个频段的对数功率特征。
8. 按受试者分别保存预处理结果。

最终提供两种数据：

| 数据 | 形状 | 主要用途 |
|---|---|---|
| `X` | N × 64 × 480 | EEG 深度学习模型及 FBCSP 特征提取 |
| `features` | N × 256 | 频带功率特征分析及其他对照实验 |

注意：`features` 是预处理阶段计算的频带功率特征，并不等同于 FBCSP 特征。FBCSP + SVM 需要根据训练集 EEG 数据进一步完成滤波器组和 CSP 特征提取。

### 3.3 数据集划分

本项目采用按受试者身份划分的方式，将数据分为训练集、验证集和测试集。

使用固定随机种子 `42`，划分比例约为：

- Train：70%
- Validation：15%
- Test：15%

实际划分结果：

| 数据集 | 受试者数量 | EEG 试次数量 |
|---|---:|---:|
| Train | 76 | 3432 |
| Validation | 16 | 720 |
| Test | 17 | 765 |
| Total | 109 | 4917 |


## 4. 模型开发规范

### 4.1 个人负责模块

每个模型基础文件夹包含以下内容，可按照自己的需要进行删减：

| 文件/目录 | 具体要求 |
|---|---|
| `model.py` | 定义模型结构或分类算法 |
| `train.py` | 实现模型训练、验证及权重保存 |
| `test.py` | 加载模型，在测试集上进行评价 |
| `predict.py` | 实现单个样本或一批样本的预测 |
| `config.yaml` | 保存模型超参数和实验配置 |
| `README.md` | 介绍模型原理、训练方法及实验结果 |
| `weights/` | 保存训练完成的模型权重 |
| `outputs/` | 保存模型架构图、训练结果及可视化图表 |
**三个模型默认使用自己的数据从头训练，使用预训练的权重需要说明**。

### 4.2 模型一：FBCSP + SVM

**模型定位：传统机器学习基准模型。**

该模型采用传统 EEG 特征提取方法，通过人工设计的频率和空间特征完成分类。

主要流程：

```text
EEG Signal
    ↓
Filter Bank
    ↓
Common Spatial Pattern (CSP)
    ↓
Log-Variance Features
    ↓
SVM Classifier
    ↓
Prediction
```

主要工作：

1. 使用滤波器组将 EEG 信号分解为不同频率子带。
2. 使用 CSP 提取不同类别之间具有区分能力的空间特征。
3. 计算空间滤波后信号的对数方差。
4. 将提取的特征输入 SVM 完成分类。
5. 对滤波频段、CSP 参数及 SVM 超参数进行实验分析。

需要记录：

- 滤波器组的频率范围。
- CSP 空间滤波器数量。
- 特征维度。
- SVM 核函数。
- SVM 主要超参数。
- 不同参数组合下的分类结果。

### 4.3 模型二：ShallowFBCSPNet

**模型定位：借鉴传统 FBCSP 特征提取思想的 EEG 专用深度学习网络。**

该模型通过神经网络学习与 EEG 频率和空间特征相关的表示，实现端到端分类。

主要特点：

- 时间卷积：提取 EEG 时间特征。
- 空间卷积：学习不同电极通道之间的空间关系。
- Square：对特征进行平方运算。
- Average Pooling：提取局部功率特征。
- Log：进行对数变换。
- Classification Layer：完成最终分类。

主要工作：

1. 使用 Braindecode 提供的 ShallowFBCSPNet 网络结构。
2. 根据数据集确定输入通道数、时间点数量和分类类别数。
3. 使用训练集进行网络训练。
4. 使用验证集调整参数和选择最优模型。
5. 保存模型权重。
6. 在测试集上完成分类评价。

需要记录：

- 网络结构及各层参数。
- 输入输出维度。
- 损失函数。
- 优化器。
- 学习率。
- Batch Size。
- Epoch。
- Dropout 等主要参数。

重点研究 ShallowFBCSPNet 与传统 FBCSP 在特征提取机制上的联系与区别。

### 4.4 模型三：EEGNet

**模型定位：针对 EEG 信号设计的紧凑型深度学习网络。**

EEGNet 采用专门设计的卷积结构，学习 EEG 信号中的时间特征和空间特征，并通过深度可分离卷积减少模型参数量。

主要特点：

- 时间卷积：提取不同时间尺度的特征。
- 深度空间卷积：学习不同 EEG 电极通道之间的空间特征。
- 深度可分离卷积：进一步提取和组合特征，减少网络参数量。
- 分类层：完成左右手运动想象分类。

主要工作：

1. 使用 Braindecode 提供的 EEGNet 网络结构，或根据原始论文实现。
2. 根据数据集确定输入维度。
3. 使用训练集进行网络训练。
4. 使用验证集调整参数和选择最优模型。
5. 保存模型权重。
6. 在测试集上完成分类评价。

需要记录：

- 时间卷积核大小。
- 空间卷积参数。
- 深度卷积参数。
- 网络参数量。
- 损失函数。
- 优化器及学习率。
- Batch Size。
- Epoch。

重点研究 EEGNet 与 ShallowFBCSPNet 在网络结构和特征学习方式上的差异。

### 4.5 模型训练要求

所有模型都需要完成以下工作：

1. 从统一的 `data/` 中读取数据。
2. 根据模型特点完成必要的输入转换或特征提取。
3. 使用训练集进行模型训练。
4. 使用验证集进行模型选择或参数调整。
5. 在独立测试集上完成最终评价。
6. 保存训练完成的模型及相关实验结果。
7. 对实验结果进行分析。

其中：

- FBCSP + SVM 需要完成特征提取、分类器训练及参数调优。
- ShallowFBCSPNet 和 EEGNet 需要完成网络训练、反向传播和权重保存。


### 4.6 模型测试要求

每个模型都必须独立完成测试，并输出统一的评价指标：

- Accuracy
- Precision
- Recall
- F1-score
- Balanced Accuracy
- ROC-AUC

同时记录：

- Training Time
- Inference Time
- Model Size
- Number of Parameters

其中 FBCSP + SVM 不适用统一的神经网络参数量统计，可以记录 CSP 特征维度、支持向量数量和模型文件大小。

---

## 5. 实验结果可视化规范

对模型结构、训练过程和最终分类结果进行可视化。

### 5.1 模型架构可视化

每个模型都需要提供一张模型结构图。

具体要求：

- 展示模型的主要组成部分。
- 标注各层的名称和连接关系。
- 对深度学习模型，标注输入输出维度、卷积层、池化层及分类层等。
- 对传统机器学习模型，展示从 EEG 信号到特征提取、分类器输出的整体流程。

建议文件名：

```text
outputs/
└── model_architecture.png
```

### 5.2 训练过程可视化

针对 ShallowFBCSPNet 和 EEGNet，需要绘制：

1. Training Loss Curve
2. Validation Loss Curve
3. Training Accuracy Curve
4. Validation Accuracy Curve

通过训练曲线分析：

- 模型是否收敛。
- 训练过程是否稳定。
- 是否出现过拟合或欠拟合。
- 训练集和验证集的性能是否存在明显差异。

对于 FBCSP + SVM，根据算法特点展示参数调优过程，例如不同频段、C 值及 CSP 参数下的分类结果。

### 5.3 分类结果可视化

所有模型至少完成以下图表：

**（1）混淆矩阵**

展示模型对左右手运动想象的预测情况。

**（2）ROC 曲线**

展示不同分类阈值下 TPR 和 FPR 的变化，并计算 AUC。

**（3）Precision-Recall 曲线**

展示不同阈值下 Precision 与 Recall 的关系。

**（4）分类指标对比图**

使用柱状图展示 Accuracy、Precision、Recall、F1-score 等指标。

最终需要制作三种模型的统一性能对比图。

### 5.4 EEG 信号与特征可视化

为了体现 EEG 信号处理的特点，建议完成以下可视化：

1. **原始 EEG 波形图**：展示不同电极通道的原始脑电信号。
2. **预处理后 EEG 波形图**：对比滤波前后的信号变化。
3. **功率谱密度图（PSD）**：比较左右手运动想象状态下的频率成分。
4. **脑电频段功率图**：分析 Mu 和 Beta 等运动相关节律。
5. **时频图（Spectrogram）**：展示脑电信号随时间变化的频率特征。
6. **脑电地形图（Topomap）**：展示不同电极位置的空间特征分布。

其中，数据模块可以提供统一的基础 EEG 信号可视化，各模型可以根据自己的研究方向进一步展示特征。

### 5.5 特征重要性与模型可解释性

根据不同模型的特点进行相应分析：

**FBCSP + SVM：**

- 不同频段的分类性能。
- CSP 空间模式可视化。
- 不同 CSP 特征的分类贡献。
- 不同频段组合的消融实验。

**ShallowFBCSPNet：**

- 时间卷积滤波器的频率响应。
- 网络学习到的空间特征。
- 不同 EEG 通道的消融实验。
- 不同频段的输入扰动分析。

**EEGNet：**

- 时间卷积核的频率响应。
- 深度空间卷积的特征分析。
- 不同 EEG 通道的贡献分析。
- 特征响应或显著性图。

**看各自模型需要进行调整

---

## 6. 模型实验结果保存规范

每位组员需要妥善保存自己的模型权重和实验结果。

### 6.1 模型权重

统一存放于：

```text
models/模型名称/weights/
```

传统机器学习模型可以保存为 `.joblib` 或 `.pkl` 文件。

深度学习模型可以保存为 `.pth` 文件。

### 6.2 实验结果

统一存放于：

```text
models/模型名称/outputs/
```

建议保存：

- 模型架构图。
- 训练过程曲线。
- 混淆矩阵。
- ROC 和 PR 曲线。
- EEG 信号及特征分析图。
- 评价指标。
- 实验配置及训练日志。

建议使用 JSON 或 CSV 保存具体的评价指标和实验参数，方便后续汇总比较。

---

## 7. 模型 README 编写要求

每位组员需要完善自己模型文件夹中的 `README.md`。

要求内容简洁清晰，重点介绍模型原理、实现过程和实验结果。
---

## 8. 拓展实验

在完成三个模型的基础训练和测试后，可以进一步开展以下实验。

### 8.1 不同 EEG 频段对分类结果的影响

研究不同频段对左右手运动想象分类的贡献。

可以开展：

- 不同频段的单独分类实验。
- 不同频段组合的分类实验。
- 不同频段的消融实验。

### 8.2 不同 EEG 通道对分类结果的影响

研究不同电极通道对运动想象分类的贡献。

可以开展：

- 全部 EEG 通道的分类实验。
- 选择部分运动相关电极的分类实验。
- 不同通道组合的消融实验。

---

</details>
