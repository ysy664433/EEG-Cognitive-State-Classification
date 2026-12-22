# 02 组 · 跨被试交叉验证

已完成 **45/45** 组内层验证、**15/15** 折外层测试。

固定学习率 0.0005、批量 64、Dropout 0.5、时间核长 25、种子 42。每折内层三组均独立从头训练，以验证平衡准确率选轮次。三个最佳轮次的中位数用于全部训练池重训，外层测试仅在重训完成后执行。

表中分数均为平衡准确率。点击查看该组的混淆矩阵、ROC、PR 与分类指标。编号从 1 开始，目录 repeat_01/fold_01/inner_02 对应第 1 次重复、第 1 折、第 2 组内层验证。outer_test/refit.pth 是该折重训模型。

|重复|外层折|内层 1|内层 2|内层 3|重训轮数|外层测试|
|---:|---:|---:|---:|---:|---:|---:|
|1|1|[75.73%](repeat_01/fold_01/inner_01/figures/val_classification.png)|[79.07%](repeat_01/fold_01/inner_02/figures/val_classification.png)|[73.98%](repeat_01/fold_01/inner_03/figures/val_classification.png)|47|[76.92%](repeat_01/fold_01/outer_test/figures/classification.png)|
|1|2|[77.66%](repeat_01/fold_02/inner_01/figures/val_classification.png)|[72.93%](repeat_01/fold_02/inner_02/figures/val_classification.png)|[77.34%](repeat_01/fold_02/inner_03/figures/val_classification.png)|32|[80.60%](repeat_01/fold_02/outer_test/figures/classification.png)|
|1|3|[76.30%](repeat_01/fold_03/inner_01/figures/val_classification.png)|[79.37%](repeat_01/fold_03/inner_02/figures/val_classification.png)|[74.95%](repeat_01/fold_03/inner_03/figures/val_classification.png)|28|[74.64%](repeat_01/fold_03/outer_test/figures/classification.png)|
|1|4|[78.17%](repeat_01/fold_04/inner_01/figures/val_classification.png)|[78.73%](repeat_01/fold_04/inner_02/figures/val_classification.png)|[74.53%](repeat_01/fold_04/inner_03/figures/val_classification.png)|40|[75.15%](repeat_01/fold_04/outer_test/figures/classification.png)|
|1|5|[74.70%](repeat_01/fold_05/inner_01/figures/val_classification.png)|[78.17%](repeat_01/fold_05/inner_02/figures/val_classification.png)|[75.30%](repeat_01/fold_05/inner_03/figures/val_classification.png)|48|[77.62%](repeat_01/fold_05/outer_test/figures/classification.png)|
|2|1|[75.39%](repeat_02/fold_01/inner_01/figures/val_classification.png)|[77.18%](repeat_02/fold_01/inner_02/figures/val_classification.png)|[79.56%](repeat_02/fold_01/inner_03/figures/val_classification.png)|45|[69.77%](repeat_02/fold_01/outer_test/figures/classification.png)|
|2|2|[78.40%](repeat_02/fold_02/inner_01/figures/val_classification.png)|[75.56%](repeat_02/fold_02/inner_02/figures/val_classification.png)|[74.95%](repeat_02/fold_02/inner_03/figures/val_classification.png)|32|[77.46%](repeat_02/fold_02/outer_test/figures/classification.png)|
|2|3|[74.33%](repeat_02/fold_03/inner_01/figures/val_classification.png)|[77.87%](repeat_02/fold_03/inner_02/figures/val_classification.png)|[76.96%](repeat_02/fold_03/inner_03/figures/val_classification.png)|56|[72.10%](repeat_02/fold_03/outer_test/figures/classification.png)|
|2|4|[77.14%](repeat_02/fold_04/inner_01/figures/val_classification.png)|[76.61%](repeat_02/fold_04/inner_02/figures/val_classification.png)|[73.84%](repeat_02/fold_04/inner_03/figures/val_classification.png)|44|[78.37%](repeat_02/fold_04/outer_test/figures/classification.png)|
|2|5|[76.60%](repeat_02/fold_05/inner_01/figures/val_classification.png)|[76.00%](repeat_02/fold_05/inner_02/figures/val_classification.png)|[76.74%](repeat_02/fold_05/inner_03/figures/val_classification.png)|32|[75.34%](repeat_02/fold_05/outer_test/figures/classification.png)|
|3|1|[76.91%](repeat_03/fold_01/inner_01/figures/val_classification.png)|[74.69%](repeat_03/fold_01/inner_02/figures/val_classification.png)|[76.29%](repeat_03/fold_01/inner_03/figures/val_classification.png)|35|[78.84%](repeat_03/fold_01/outer_test/figures/classification.png)|
|3|2|[74.57%](repeat_03/fold_02/inner_01/figures/val_classification.png)|[78.07%](repeat_03/fold_02/inner_02/figures/val_classification.png)|[74.47%](repeat_03/fold_02/inner_03/figures/val_classification.png)|38|[78.31%](repeat_03/fold_02/outer_test/figures/classification.png)|
|3|3|[78.43%](repeat_03/fold_03/inner_01/figures/val_classification.png)|[71.91%](repeat_03/fold_03/inner_02/figures/val_classification.png)|[77.17%](repeat_03/fold_03/inner_03/figures/val_classification.png)|41|[77.75%](repeat_03/fold_03/outer_test/figures/classification.png)|
|3|4|[76.30%](repeat_03/fold_04/inner_01/figures/val_classification.png)|[77.95%](repeat_03/fold_04/inner_02/figures/val_classification.png)|[76.07%](repeat_03/fold_04/inner_03/figures/val_classification.png)|41|[76.22%](repeat_03/fold_04/outer_test/figures/classification.png)|
|3|5|[73.24%](repeat_03/fold_05/inner_01/figures/val_classification.png)|[77.87%](repeat_03/fold_05/inner_02/figures/val_classification.png)|[76.69%](repeat_03/fold_05/inner_03/figures/val_classification.png)|35|[78.43%](repeat_03/fold_05/outer_test/figures/classification.png)|

inner_validation.csv 和 outer_test.csv 分开记录各组指标。repeat_oof.csv 将一次重复的 5 折测试预测合并，每段信号在每次重复中仅统计一次。三次重复使用相同被试，不能看作三份独立数据。

02 组来自先前单折初筛。部分外层测试被试曾参与初筛，因此这份结果用于评估固定配置在不同划分下的表现，存在选参偏差。

## 15 个外层折的等权均值与样本标准差

|指标|均值|标准差|
|---|---:|---:|
|accuracy|0.7650|0.0271|
|balanced_accuracy|0.7650|0.0278|
|precision|0.7732|0.0205|
|recall|0.7650|0.0278|
|f1|0.7628|0.0310|
|roc_auc|0.8531|0.0231|

![外层测试汇总](outer_comparison.png)
