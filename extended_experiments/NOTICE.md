# 数据、方法与许可

## 数据来源

本扩展使用 PhysioNet 的 [EEG Motor Movement/Imagery Dataset 1.0.0](https://physionet.org/content/eegmmidb/1.0.0/)（RRID: SCR_007345）。原始数据由 BCI2000 团队提供，数据页列明 [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/)。

1. Schalk, G. (2009). [EEG Motor Movement/Imagery Dataset, v1.0.0](https://doi.org/10.13026/C28G6P). PhysioNet.
2. Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). [BCI2000](https://pubmed.ncbi.nlm.nih.gov/15188875/). IEEE Transactions on Biomedical Engineering, 51(6), 1034–1043.
3. Pollard, T. et al. (2026). [PhysioNet as a global platform for biomedical research](https://doi.org/10.1038/s44360-026-00096-z). Nature Health.

选用 R04、R08、R12，转换为微伏，按需重采样、带通滤波、截窗，计算特征和分类结果。发布物包含基于上述数据库的派生图表、公开被试/试次编号、预测、汇总指标及文件摘要，不含原始 EDF、训练数组、模型权重或新增采集数据。请保留来源与处理说明。

## 方法与实现

- Shallow：Schirrmeister et al. (2017)，[EEG 卷积解码与可视化](https://doi.org/10.1002/hbm.23730)。采用时间卷积、空间卷积、平方、平均池化与对数变换。
- EEGNet：Lawhern et al. (2018)，[EEGNet](https://arxiv.org/abs/1611.08024) 与[作者实现](https://github.com/vlawhern/arl-eegmodels/blob/master/EEGModels.py)。按 160 Hz、480 点输入适配时间核和池化。
- 切空间逻辑回归：参考 [Barachant et al. (2012)](https://alexandre.barachant.org/papers/journals/IEEE-TBME-2012/) 的黎曼几何方法。这里使用 OAS 协方差、切空间映射与逻辑回归，不是原论文完整的 TSLDA 实现。
- 传统实现使用 scikit-learn、MNE 与 pyRiemann，神经网络使用 PyTorch。模型实现来源见[历史核对记录](reports/MODEL_AUDIT.md)，该记录描述 V1；V2 的选模规则以[实验设计](rebuild/PROTOCOL.md)为准。

这些工作是既有方法在同一数据集上的实现与比较。表中数值来自项目实验，不是引用论文中的准确率。软件沿用项目的 [MIT 许可](LICENSE)，数据许可与依赖库各自的许可另计。
