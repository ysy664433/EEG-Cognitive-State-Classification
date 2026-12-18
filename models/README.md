# EEG 十模型统一接口

## 三个核心模型

| 核心模型 | 命令用名 | 候选配置 | 逐人平均 BA | 逐人宏 F1 |
|---|---|---|---:|---:|
| [FBCSP + SVM](core_fbcsp_svm/README.md) | `fbcsp_svm` | [120 组](core_fbcsp_svm/config.yaml) | 66.46% | 63.68% |
| [ShallowFBCSPNet](core_shallow/README.md) | `shallow` | [4 组](core_shallow/config.yaml) | **77.62%** | **76.41%** |
| [EEGNet](core_eegnet/README.md) | `eegnet` | [4 组](core_eegnet/config.yaml) | 76.45% | 74.95% |

目录名以 `core_` 开头的三个模型是本次汇报的重点。FBCSP 分频带拟合空间滤波器，两个神经网络使用 Braindecode 1.2.0。用 `core` 可一起运行这三个模型。[查看核心模型结果和逐折选参](../results/course_three/README.md)

## 七个对照模型

| 对照模型 | 命令用名 | 逐人平均 BA | 逐人宏 F1 |
|---|---|---:|---:|
| [CNN-LSTM](cnn_lstm/README.md) | `cnn_lstm` | 77.45% | 76.57% |
| [CNN](cnn/README.md) | `cnn` | 68.04% | 64.93% |
| [LSTM](lstm/README.md) | `lstm` | 63.65% | 60.91% |
| [切空间逻辑回归](ts_lr/README.md) | `ts_lr` | 61.91% | 58.91% |
| [频带 SVM](band_svm/README.md) | `band_svm` | 56.20% | 52.09% |
| [随机森林](random_forest/README.md) | `random_forest` | 53.69% | 50.93% |
| [KNN](knn/README.md) | `knn` | 50.59% | 49.20% |

两张表采用相同的 109 人分组，外层五折重复三次，内层三折选参。三个核心模型重新训练，七个对照由 [V2 保存的折外预测](../extended_experiments/README.md)复算。V2 的宽带 CSP 和两套自写网络只保留在历史资料中。参见[十模型对比、个人差异与测试记录](../results/ten_models/README.md)。

## 每个文件看什么

十个模型的目录结构相同。下表以 `core_shallow/` 为例，点击文件名即可查看对应内容。

| 模型目录中的文件 | 适合查什么 |
|---|---|
| [README.md](core_shallow/README.md) | 先看模型怎样处理一个试次、公式中的符号、输入尺寸和实验结果。 |
| [config.yaml](core_shallow/config.yaml) | 训练前允许尝试哪些参数。Shallow 的两套 `window` 配合两个学习率，共 4 组。 |
| [model.py](core_shallow/model.py) | 模型怎样搭建。看 `build()` 如何把参数传给网络，或查看传统方法的特征提取与分类实现。 |
| [train.py](core_shallow/train.py) | 从头训练单个模型的入口。先用内层验证选参，再用整个外层训练池拟合并保存权重。 |
| [test.py](core_shallow/test.py) | 复核已有权重的入口。使用该折留出的人员，保存指标和逐试次预测。 |
| [predict.py](core_shallow/predict.py) | 给指定受试者或预处理好的 NPZ 文件做预测，返回左右手标签和分数。 |

**想看参数是怎么选的**，可直接读 [api.py](api.py)。`candidates_for()` 从各模型的 `config.yaml` 展开候选组合，`select()` 在内层三折比较逐人平均 BA，`train()` 用入选配置重新拟合。实际每折选了什么，查 [choices.csv](../results/course_three/choices.csv)。各个结果文件的含义见[结果目录说明](../results/course_three/README.md#每个文件看什么)。

**想看程序从哪里开始运行**，命令行参数由 [`__main__.py`](__main__.py) 解析，Python 导入入口在 [`__init__.py`](__init__.py)。三个单模型脚本都调用同一套接口。人员分组由 [data/split.py](../data/split.py) 生成。

**想找运行后生成的文件**，到模型自己的 `weights/` 查权重，到 `outputs/` 查测试结果。两者都按折号和种子分目录。例如 `r1f1/s113/` 表示第一轮第一折、种子 113。`metrics.json` 保存该次测试指标，`predictions.npz` 保存真实标签、预测标签、分数、受试者和采集任务编号。

## 安装和准备数据

在仓库根目录运行。建议使用 Python 3.12，确保 PyTorch 和 torchaudio 采用匹配的 CPU 或 CUDA 版本。[实验版本](../requirements-course.txt)包含[通用依赖](../requirements.txt)。已有预处理数据和划分时可跳过后三行。

```bash
python -m pip install -r requirements-course.txt
python data/download.py
python data/preprocess.py
python data/split.py
```

输入数据为 `data/processed/eegmmidb/subjects/` 的逐人 NPZ。划分名单在 `data/splits/eegmmidb/binary/nested_cv.json`。同一人的所有试次同组。

## 已有权重时怎样运行

在 [项目 Releases](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases) 中查找 `EEG-ten-models-weights-330.zip`，对应版本名 `ten-models-nested-330`。完整包有三个核心模型的 105 份权重和七个对照的 225 份权重。如果只看到 `ten-models-v2-r1-s113`，它只覆盖第一轮的种子 113，其中的旧版三个模型和当前实现不同。

只加载可信来源的文件。用 `SHA256SUMS.txt` 核对压缩包，`model_index.csv` 可以查每个模型的折号、种子和路径。解压到仓库根目录，确保能看到 `models/core_shallow/weights/r1f1/s113/model.pt`。解压前请备份已有的同名权重。

数据和划分准备好后，按需要运行。

| 要做什么 | 命令 |
|---|---|
| 只测三个核心模型的第一轮第一折 | `python -m models test core` |
| 预测一名受试者的试次 | `python -m models predict shallow S004` |
| 测试三个核心模型的全部 105 份权重 | `python -m models test core --fold all --seed all` |
| 先测十个模型的默认折 | `python -m models test all` |
| 测试十个模型的全部 330 份权重 | `python -m models test all --fold all --seed all` |

默认用第一轮第一折 `r1f1` 和种子 113。以 Shallow 为例，该次测试的 BA 为 78.87%，汇总三轮和各训练种子后，逐人平均 BA 为 77.62%。[从一次测试算到总分](../results/ten_models/data/README.md#主表怎么算) · [核对不同设备上的预测](../results/ten_models/data/README.md#权重复核)

单次 `test` 的 BA 按人平均，其余指标按本折试次计算。单人预测只演示输入，评估时应使用该折留出的测试组。

## 如何从头训练

下面的命令分别训练单个核心模型、全部核心模型和全体十个模型，按需选择。训练会覆盖相同目录、折号和种子的权重。重训后要重新运行 `test`。两个核心网络默认搜索 100 轮，可用 `--epochs` 修改上限。

```bash
python -m models train shallow
python -m models train core --fold all --seed all
python -m models train all --fold all --seed all
```

- `core` 选择三个核心模型，兼容别名 `course`。旧版宽带 CSP 的 `csp_svm` 已换为 `fbcsp_svm`。
- `all` 或省略模型名选择全部十个模型。只有三模型权重时请显式选择 `core`。
- `--fold all` 遍历 15 个外层折。`--seed all` 对神经网络和随机森林使用 113、227、349，其他模型只用 113。

## 模型目录与 Python 接口

单独运行 ShallowFBCSPNet 时，可按需选择下列命令。单模型脚本和统一入口共用相同的配置、选参逻辑和权重。

```bash
python models/core_shallow/train.py
python models/core_shallow/test.py
python models/core_shallow/predict.py S004
```

```python
from models import test, predict

metrics = test("shallow", key="r1f1", seed=113)
labels, scores = predict("shallow", "S004")
```

- `train` 在内层三折选择配置，随后在整个外层训练池重新拟合。权重保存在各自目录的 `weights/<折>/s<种子>/`。网络保存 model.pt，传统方法保存 model.joblib。核心模型只读取新目录里的对应权重。
- `test` 按权重记录的外层测试名单计算指标，写入 `outputs/<折>/s<种子>/metrics.json` 和同目录的 predictions.npz。更换分组后需重新训练。
- `predict` 接受受试者编号或 NPZ 文件，Python 接口也接受形状为 (64, 480) 或 (N, 64, 480) 的数组。输入单位为微伏，采样率 160 Hz，已做 4–40 Hz 带通滤波。提供 channels 时会按训练顺序重排电极。
- 标签 0 表示左手，1 表示右手。SVM 输出右手决策值，阈值为 0。两个核心网络输出右手概率，阈值为 0.5。

[综合实验](../experiments/README.md) · [数据说明](../data/README.md) · [返回首页](../README.md)
