# ShallowFBCSPNet 结构消融初筛

固定 02 组参数与第 1 次重复、第 1 外层折、第 1 内层划分。58 人 2,601 段训练，29 人 1,329 段验证。A0 复用原交叉验证内层权重，四个变体各从头训练一次。未使用外层测试集。

Adam，学习率 0.0005，权重衰减 0.0001，批量 64，核长 25，种子 42。最多 100 轮，连续 15 轮未改善则停止。取验证平衡准确率（BA）首次最高时的权重，重新加载复算。

|组别|参数量|最佳轮/总轮|准确率|BA|相对 A0（百分点）|宏 F1|AUC|
|---|---:|---:|---:|---:|---:|---:|---:|
|[A0 完整模型](A0_full/figures/val_classification.png)|105,602|[47/62](A0_full/figures/training.png)|75.70%|75.73%|+0.00|75.60%|0.8114|
|[A1 去掉 Log](A1_no_log/figures/val_classification.png)|105,602|[49/64](A1_no_log/figures/training.png)|72.39%|72.38%|-3.35|72.38%|0.7604|
|[A2 ReLU + 平均池化](A2_relu_mean/figures/val_classification.png)|105,602|[47/62](A2_relu_mean/figures/training.png)|71.86%|71.90%|-3.83|71.69%|0.7828|
|[A3 电极等权平均](A3_channel_mean/figures/val_classification.png)|3,202|[22/37](A3_channel_mean/figures/training.png)|51.54%|51.53%|-24.20|51.49%|0.5120|
|[A4 关闭 Dropout](A4_no_dropout/figures/val_classification.png)|105,602|[52/67](A4_no_dropout/figures/training.png)|74.57%|74.58%|-1.15|74.56%|0.8060|

![验证结果](figures/comparison.png)

A1 保留平方与平均池化。A2 同时替换平方并去掉对数，可与 A1 对比激活方式。A3 各电极共享时间核，固定等权平均，同时取消了时间滤波器间的可学习混合，参数量随之下降。A4 仅将 Dropout 设为 0。

同一验证集用于选轮和比较，差值只描述这一次初筛。训练准确率为训练模式下整轮在线统计，受到 Dropout 等影响。没有重复训练，无法估计跨种子波动。

在项目根目录运行 python ablation.py 训练缺失组并生成结果。运行 python -m tools.plot_ablation 可单独复算并绘图。
