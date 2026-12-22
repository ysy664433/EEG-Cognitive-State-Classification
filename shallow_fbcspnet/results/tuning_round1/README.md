# ShallowFBCSPNet · 第一轮单因素调优

已完成 9/9 组。当前验证集平衡准确率最高的是 [02_lr_0.0005](02_lr_0.0005/figures/training.png)，为 75.73%。

所有实验使用 r1f1 的第一个内层划分，训练 58 人、验证 29 人，随机种子 42。00 复用基准，其他组每次只改变加粗的一项。按验证集平衡准确率选轮次，连续 15 轮未提升时停止，最多 100 轮。各组可能并行运行，耗时不作速度基准。

点击编号查看训练曲线，点击分数查看验证集混淆矩阵及 ROC、PR 曲线。差值以基准为参照，单位为百分点。

|编号|学习率|批量|Dropout|核长|最佳轮/总轮|训练准确率|验证准确率|验证平衡准确率|差值|宏 F1|ROC-AUC|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[00](00_baseline/figures/training.png)|0.001|64|0.5|25|28/43|86.27%|74.27%|[74.25%](00_baseline/figures/val_classification.png)|+0.00|0.7422|0.8068|
|[01](01_lr_0.0001/figures/training.png)|**0.0001**|64|0.5|25|67/82|85.08%|72.91%|[72.90%](01_lr_0.0001/figures/val_classification.png)|-1.35|0.7289|0.7925|
|[02](02_lr_0.0005/figures/training.png)|**0.0005**|64|0.5|25|47/62|89.20%|75.70%|[75.73%](02_lr_0.0005/figures/val_classification.png)|+1.48|0.7560|0.8114|
|[03](03_batch_16/figures/training.png)|0.001|**16**|0.5|25|31/46|83.43%|74.34%|[74.36%](03_batch_16/figures/val_classification.png)|+0.11|0.7432|0.8082|
|[04](04_batch_32/figures/training.png)|0.001|**32**|0.5|25|21/36|83.31%|75.02%|[75.05%](04_batch_32/figures/val_classification.png)|+0.80|0.7496|0.8115|
|[05](05_dropout_0.25/figures/training.png)|0.001|64|**0.25**|25|24/39|92.16%|73.81%|[73.83%](05_dropout_0.25/figures/val_classification.png)|-0.42|0.7380|0.8048|
|[06](06_dropout_0.75/figures/training.png)|0.001|64|**0.75**|25|29/44|76.05%|73.89%|[73.89%](06_dropout_0.75/figures/val_classification.png)|-0.36|0.7389|0.7929|
|[07](07_kernel_15/figures/training.png)|0.001|64|0.5|**15**|33/48|83.85%|75.09%|[75.12%](07_kernel_15/figures/val_classification.png)|+0.87|0.7506|0.8101|
|[08](08_kernel_50/figures/training.png)|0.001|64|0.5|**50**|23/38|87.31%|71.56%|[71.58%](08_kernel_50/figures/val_classification.png)|-2.67|0.7152|0.7804|

结果仅用于内层初筛。单折、单种子结果不能代表跨折泛化表现，也不能据此断定不同参数的最佳值组合后仍然最优。

每个子目录含最优权重 best.pth、逐轮 history.csv、完整参数 run.json、验证指标 val_metrics.json、逐段预测 val_predictions.npz 和 figures 下的四组 PNG/PDF。

![单因素对比](comparison.png)
