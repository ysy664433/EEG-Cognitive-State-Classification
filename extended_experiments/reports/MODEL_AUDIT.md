# 固定 17 人测试的十模型实验采用了哪些设置？

这次实验先用 92 人的数据选参和训练，留出 17 人测试。下文比较初次试跑和正式实验的设置。三轮五折的选参和训练方法见[实验设计](../rebuild/PROTOCOL.md)。

## 参考实现与实验设计

- EEGNet作者实现：https://github.com/vlawhern/arl-eegmodels/blob/master/EEGModels.py
- Braindecode v1.2.0 Shallow：https://github.com/braindecode/braindecode/blob/v1.2.0/braindecode/models/shallow_fbcsp.py
- 跨被试协议参考：https://moabb.neurotechx.com/docs/generated/moabb.evaluations.CrossSubjectEvaluation.html

## 论文方法与实际实现

- EEGNet：Lawhern等，2018，*EEGNet: A Compact Convolutional Network for EEG-based Brain-Computer Interfaces*，[论文](https://arxiv.org/abs/1611.08024)。我们沿用深度卷积和可分离卷积，使用 160 Hz 的输入和本项目的训练设置。
- Shallow：Schirrmeister等，2017，*Deep learning with convolutional neural networks for EEG decoding and visualization*，[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5655781/)。网络通过平方、均值池化和对数提取功率特征。卷积核和池化窗口的长度见下文。
- 切空间：Barachant等，2012，*Multi-class Brain Computer Interface Classification by Riemannian Geometry*，[作者说明](https://alexandre.barachant.org/papers/journals/IEEE-TBME-2012/)。论文中的 TSLDA 将协方差映射到切空间，再做变量选择和线性判别分析。我们的 `ts_lr` 用 OAS 估计协方差，将切空间特征标准化后交给逻辑回归分类，省去了变量选择。

本页引用的论文用于介绍模型原理，项目中的成绩均来自我们自己的实验。

## EEGNet

时间卷积—分组空间卷积—可分离时间卷积—池化—分类的拓扑、F1=8/D=2/F2=16与作者实现对应。
保持普通Dropout=0.5；空间滤波器最大范数1，分类权重最大范数0.25。
固定测试组实验的批归一化层取 `eps=0.001`，PyTorch 中的 `momentum=0.01` 对应 Keras 中旧统计量的权重 0.99。
卷积层和线性层使用 Xavier 初始化，偏置设为零。初次试跑时，批归一化和初始化均采用 PyTorch 的默认设置。
针对 160 Hz 的采样率，第一层时间卷积核在 40 和 80 个采样点之间选取，第二层固定为 16 个采样点，两个池化窗口分别为 4 和 8 个采样点。
作者使用 128 Hz 输入。这里的初始化、优化器、数据和受试者划分也有差别。

## ShallowFBCSPNet

原有结构对应时间/空间线性卷积、BN、平方、平均池化、对数、Dropout与全窗口分类。
160Hz下卷积16样本、池化48样本、步长10；对应约100ms、300ms、62.5ms。
固定测试组实验采用参考实现的 Xavier 初始化，SafeLog 的下限仍为 `1e-6`。
前两层之间没有非线性，代数上可合并为一个卷积核：
`W[o,c,t] = sum_f W_spatial[o,f,c] * W_temporal[f,t]`，偏置也按空间权重求和。
保留两个原始可训练权重，通过张量收缩计算组合核，梯度仍回传到原始参数。
已在双精度下比较合并前后输出、输入梯度和每个参数梯度，全部通过。
合并卷积只改变计算顺序。CUDA 的浮点求和顺序可能造成训练结果的微小差异。

## LSTM/CNN-LSTM

初次试跑时，分类器只读取最后一个时刻的输出。
固定测试组实验在内层验证中比较两种读出方式，分别取末时刻输出和全部时刻输出的平均值。选定后再测试。
CNN 与 CNN-LSTM 的卷积前端相同，读出结构、参数量和分类头的 Dropout 设置也会影响成绩。
这些设置在外层测试前已经确定，两种模型的分差不能全部归因于循环层。

## 各模型的训练与选参

深度模型最多训练 100 轮，训练满 30 轮后允许早停，耐心值为 20 轮。候选配置和保留哪一轮权重都由内层验证集决定。
外层评价被试绝不参与归一化、特征学习、调参、选轮数。每个外层折各方法使用相同的内层训练被试。
全部输入可放入本地GPU以降低反复CPU/GPU复制成本；没有远程训练或日志服务。
