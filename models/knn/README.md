# KNN

## 模型原理

K 近邻假设频带功率分布相似的试次更可能属于同一类别。训练阶段保存标准化后的特征和标签。预测时，先用训练集的均值和标准差处理新试次，再按欧氏距离找到最近的 K 个训练样本。

本项目采用距离加权投票。当邻居距离均大于零时，右手得分为

$$
s(x)=\frac{\sum_{i\in N_K(x)}\mathbf{1}(y_i=1)/d_i}
{\sum_{i\in N_K(x)}1/d_i}
$$

其中 $d_i$ 为新试次与邻居的距离。若有距离为零的邻居，只由这些完全重合的邻居投票。标准化能避免数值波动较大的特征主导距离。

内层验证比较 K 为 5、15、31 的表现。较小的 K 更容易受个别试次影响，较大的 K 会平滑局部差异。

## 输入与处理

每个试次含 64 个通道、480 个采样点。先用 Welch 方法估计功率谱密度，再对 Theta（4–8 Hz）、Alpha（8–13 Hz）、Beta（13–30 Hz）、低 Gamma（30–40 Hz）分别积分并取常用对数。每个通道得到 4 个值，共 256 维。

## 运行方法

标准化 256 维频带功率后，根据距离加权投票。 候选超参数见 [config.yaml](config.yaml)。在项目根目录按顺序执行。

```bash
python models/knn/train.py
python models/knn/test.py
python models/knn/predict.py S004
```

默认权重为 `weights/r1f1/s113/model.joblib`。测试输出见 `outputs/r1f1/s113/`。其他折、种子和输入格式见[统一接口](../README.md)。
