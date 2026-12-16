# Band Power SVM

## 模型原理

同一频带在不同电极上的功率分布，可以提供区分左右手运动想象的线索。模型先用训练集各特征的均值和标准差做标准化，再用径向基函数（RBF）核比较样本之间的相似度。

$$
K(x,z)=\exp(-\gamma\lVert x-z\rVert^2)
$$

特征向量越接近，核值越大。支持向量机通过靠近分类边界的样本确定分界面，在允许部分训练样本误分类的同时扩大分类间隔。RBF 核使模型可以在原始特征空间中形成非线性边界。

内层验证比较 `C = 0.1、1、10、100`。C 越大，模型对训练误差的惩罚越重。类别权重按训练样本频率反向调整。预测返回的右手得分是决策函数值，零是分类边界，不能按概率解读。

## 输入与处理

每个试次含 64 个通道、480 个采样点。先用 Welch 方法估计功率谱密度，再对 Theta（4–8 Hz）、Alpha（8–13 Hz）、Beta（13–30 Hz）、低 Gamma（30–40 Hz）分别积分并取常用对数。每个通道得到 4 个值，共 256 维。

## 运行方法

256 维对数频带功率，标准化后使用 RBF 核 SVM。 候选超参数见 [config.yaml](config.yaml)。在项目根目录按顺序执行。

```bash
python models/band_svm/train.py
python models/band_svm/test.py
python models/band_svm/predict.py S004
```

默认权重为 `weights/r1f1/s113/model.joblib`。测试输出见 `outputs/r1f1/s113/`。其他折、种子和输入格式见[统一接口](../README.md)。
