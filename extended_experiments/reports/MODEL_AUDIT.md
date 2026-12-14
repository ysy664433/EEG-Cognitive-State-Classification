# 模型实现核对与 study_v1 变更

核对来源：
- EEGNet作者实现：https://github.com/vlawhern/arl-eegmodels/blob/master/EEGModels.py
- Braindecode v1.2.0 Shallow：https://github.com/braindecode/braindecode/blob/v1.2.0/braindecode/models/shallow_fbcsp.py
- 跨被试协议参考：https://moabb.neurotechx.com/docs/generated/moabb.evaluations.CrossSubjectEvaluation.html

## 论文依据与本地方法身份

- EEGNet：Lawhern等，2018，*EEGNet: A Compact Convolutional Network for EEG-based Brain-Computer Interfaces*，[论文](https://arxiv.org/abs/1611.08024)。本地保留深度/可分离卷积的架构思路，但使用本项目数据划分、160Hz输入及训练设置。
- Shallow：Schirrmeister等，2017，*Deep learning with convolutional neural networks for EEG decoding and visualization*，[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5655781/)。浅层网络的平方、均值池化、对数对应对功率特征的建模；本地时间尺度与训练协议有适配。
- 切空间：Barachant等，2012，*Multi-class Brain Computer Interface Classification by Riemannian Geometry*，[作者说明](https://alexandre.barachant.org/papers/journals/IEEE-TBME-2012/)。该文包含TSLDA：协方差映射到切空间后进行变量选择和LDA分类。本地 `ts_lr` 使用OAS协方差、切空间、标准化和逻辑回归，没有实现该文的变量选择/TSLDA完整流程。因此应称“基于既有黎曼切空间思想的LR基线”，不称原论文精确复现或本项目新算法。

这些来源支持方法原理和来源，不支持把原论文的实验成绩移用到本项目。

## EEGNet

时间卷积—分组空间卷积—可分离时间卷积—池化—分类的拓扑、F1=8/D=2/F2=16与作者实现对应。
保持普通Dropout=0.5；空间滤波器最大范数1，分类权重最大范数0.25。
study_v1显式采用BN eps=0.001、PyTorch momentum=0.01（对应Keras旧统计量权重0.99），
卷积/线性层使用Xavier初始化，偏置归零。pilot使用的是PyTorch默认BN和初始化，历史结果仍保留。
时间卷积核40/80样本列入内层搜索；第二时间卷积16样本及4/8池化保留，是160Hz适配，
不声称和作者128Hz或论文实验逐数值相同。框架初始权重、优化器、数据和划分均不同。

## ShallowFBCSPNet

原有结构对应时间/空间线性卷积、BN、平方、平均池化、对数、Dropout与全窗口分类。
160Hz下卷积16样本、池化48样本、步长10；对应约100ms、300ms、62.5ms。
study_v1改为Xavier初始化以对齐参考实现约定；SafeLog仍使用1e-6下限。
前两层之间没有非线性，代数上可合并为一个卷积核：
`W[o,c,t] = sum_f W_spatial[o,f,c] * W_temporal[f,t]`，偏置也按空间权重求和。
保留两个原始可训练权重，通过张量收缩计算组合核，梯度仍回传到原始参数。
已在双精度下比较合并前后输出、输入梯度和每个参数梯度，全部通过。
这是计算等价优化，不是新增模型或创新方法。CUDA浮点求和顺序可能导致训练轨迹微小差异。

## LSTM/CNN-LSTM

pilot的末时刻读出并不是接口错误，但未验证是否适合当前任务。
study_v1将末时刻/时间平均两种读出作为内层候选，避免看到外层成绩后改网络。
CNN与CNN-LSTM继续共用CNN前端定义；比较仍含读出结构、参数量和分类头Dropout差异。
因此它是结构对照，不能把分数差异严格归因于单独增加循环层；没有据外层成绩临时修改这些因素。

## 共同训练改变

深度模型最多100轮，至少30轮后允许耐心20轮的早停；仅内层验证集决定候选与checkpoint。
外层评价被试绝不参与归一化、特征学习、调参、选轮数。每个外层折各方法使用相同的内层训练被试。
全部输入可放入本地GPU以降低反复CPU/GPU复制成本；没有远程训练或日志服务。
