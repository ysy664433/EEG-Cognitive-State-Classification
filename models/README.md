# EEG 十模型统一接口

在仓库根目录执行。依赖见根目录 requirements.txt。训练和测试使用 data/split.py 生成的 data/splits/eegmmidb/binary/nested_cv.json，以及 data/processed/eegmmidb/subjects 下的逐被试 NPZ。

首次配置环境执行 `python -m pip install -r requirements.txt`。如果从零准备数据，依次执行 `python data/download.py`、`python data/preprocess.py`、`python data/split.py`。已有数据和划分可跳过。

只跑 EEGNet，使用当前第一折测试被试 S004 演示预测。

```bash
python -m models train eegnet
python -m models test eegnet
python -m models predict eegnet S004
```

省略模型名时依次处理十个模型。测试和预测需要对应模型已经训练完成。

```bash
python -m models train
python -m models test
python -m models predict S004
```

预测示例仅演示输入格式。评估未见被试请用 test。命令默认选第一轮第一折 r1f1、种子 113。train 默认最多 100 轮，可用 --epochs 调整神经网络的选参范围。

| 模型 | 名称 |
|---|---|
| 传统分类器 | band_svm、random_forest、knn、csp_svm、ts_lr |
| 神经网络 | cnn、eegnet、shallow、lstm、cnn_lstm |

模型名换成 all 可依次处理全部模型。--fold all 遍历 15 个外层折。--seed all 对神经网络和随机森林使用 113、227、349，其余模型仅使用 113。全量训练耗时较长。

```bash
python -m models train all --fold all --seed all
python -m models test all --fold all --seed all
```

- train 在内层三折按被试平均平衡准确率选参，再使用完整外层训练池拟合。权重和预处理参数写入 `models/<模型>/weights/<折>/s<种子>/`。神经网络保存 model.pt，传统分类器保存 model.joblib。未找到新权重时读取旧 models/runs 路径。重复训练后请重新执行 test，指标和预测写入 `models/<模型>/outputs/<折>/s<种子>/`。
- test 读取训练时随权重保存的外层测试名单，生成 metrics.json 和 predictions.npz。修改划分后需重新训练才能使用新名单。BA 按被试等权，Accuracy、Macro-F1 和 AUC 在当前折按试次计算。
- predict 读取 NPZ 的 X，可含 channels。输入为微伏单位、160 Hz、4–40 Hz 带通处理的 (64, 480) 或 (N, 64, 480) 数组，通道顺序与训练一致。输出 pred 为左手 0 或右手 1，score 为右手得分。带 decision_function 的分类器返回决策值，不能当成概率。

```python
from models import train, test, predict

spec = train("cnn_lstm")
metrics = test("cnn_lstm")
labels, scores = predict("cnn_lstm", "S004")
```

可将 S004 换成 NPZ 路径，Python 中还可直接传入预处理数组。提供 channels 时自动按训练顺序排列。三个函数都接受 key 和 seed 参数。

## 模型目录

每个模型有 README.md、config.yaml、model.py、train.py、test.py 和 predict.py。模型结构及构建函数位于 model.py，内层搜索范围来自 config.yaml。api.py 共用选参、训练、保存、测试和预测逻辑，__main__.py 负责命令行解析。只加载自己生成的本地模型。

```bash
python models/eegnet/train.py --epochs 30
python models/eegnet/test.py
python models/eegnet/predict.py S004
```

以上脚本与统一入口共用同一组权重。原 V2 报告没有附带训练权重。综合分析见[实验目录](../experiments/README.md)。
