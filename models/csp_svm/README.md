# CSP + SVM

## 模型原理

共同空间模式（CSP）利用左右手试次在多通道信号方差上的差异学习空间滤波器。设 $X$ 为一个试次，$w$ 为一组电极权重，$w^T X$ 就是多个通道加权得到的一条信号。一个典型的优化目标是

$$
\max_w\frac{w^T\Sigma_1 w}{w^T(\Sigma_0+\Sigma_1)w}
$$

其中 $\Sigma_0$ 和 $\Sigma_1$ 分别为左右手类别协方差矩阵。比值的两个极端对应偏向不同类别的空间方向。模型在训练集上估计这些方向，使用 0.1 的协方差收缩系数，并提取投影信号的对数平均功率。

随后对功率特征做标准化，交给带类别平衡权重的 RBF 核 SVM。内层验证联合选择 4 或 8 个空间分量，以及 C 为 0.1、1 或 10 的组合。测试时沿用训练好的空间滤波器。这里对整个 4–40 Hz 信号执行一次 CSP，没有按多个子频带分别拟合。

## 输入与处理

输入为一个经过 4–40 Hz 带通滤波的 3 秒试次，包含 64 个电极、每个电极 480 个采样点。

## 运行方法

对 EEG 时序信号提取 CSP 特征，标准化后输入 SVM。 候选超参数见 [config.yaml](config.yaml)。在项目根目录按顺序执行。

```bash
python models/csp_svm/train.py
python models/csp_svm/test.py
python models/csp_svm/predict.py S004
```

默认权重为 `weights/r1f1/s113/model.joblib`。测试输出见 `outputs/r1f1/s113/`。其他折、种子和输入格式见[统一接口](../README.md)。
