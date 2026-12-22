# ShallowFBCSPNet 左右手运动想象分类

本项目是脑电分类项目的第二阶段，使用 [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/) 中 109 名被试的 4,917 段运动想象信号。模型接收 64 个电极连续 3 秒的脑电数据，学习哪些频率和电极组合有助于区分左手与右手运动想象。

从团队仓库根目录执行 `cd shallow_fbcspnet`。以下命令均在该模块目录运行，公共数据位于同级的 `../data/`。GUI 联调见第 3 节，环境安装见第 5 节。

## 1. 目录与文件职责

```text
shallow_fbcspnet/
├─ README.md                    项目入口、模型结构、GUI 接口与实验结果
├─ mermaid-diagram (1).png      ShallowFBCSPNet 模型流程图
├─ config.py                    数据路径、类别顺序、网络与单次训练默认参数
├─ dataset.py                   读取数据、检查被试重叠、组织训练批次
├─ model.py                     构建网络，定义本地实现和消融变体
├─ train.py                     训练、验证、早停和最佳权重保存
├─ test.py                      用独立测试集评估指定模型
├─ predict.py                   GUI 调用入口，加载权重并返回类别与概率
├─ demo.py                      模拟数据端到端演示
├─ tune.py                      单因素调参，比较 00–08 组
├─ cross_validate.py            固定 02 组配置，执行跨被试交叉验证
├─ ablation.py                  训练 A1–A4，与完整模型 A0 比较
├─ multiseed.py                 固定人员划分，分别训练种子 42–46
├─ ../data/                        数据准备与人员划分
│  ├─ README.md                 数据来源、处理规则和文件格式
│  ├─ download.py               下载 R04、R08、R12 运动想象记录
│  ├─ preprocess.py             重采样、滤波、截取试次并保存标签
│  ├─ split.py                  按被试生成外层和内层名单
│  ├─ raw/eegmmidb/            109 人的 327 个原始 EDF 文件
│  ├─ processed/eegmmidb/subjects/  每人一个 NPZ，含信号、标签和通道顺序
│  ├─ splits/eegmmidb/binary/   nested_cv.json 保存全部人员划分
│  └─ r1f1/inner1/              固定划分的 train.npz 和 val.npz
├─ checkpoints/                 GUI 权重 best.pth 和 channels.json 电极顺序
├─ results/                     已提交的实验报告、图表和统计数据
├─ outputs/                     模型、指标、预测与图表，详见下方实验目录
├─ tools/                       分析与绘图脚本
│  ├─ __init__.py               Python 包入口
│  ├─ style.py                  统一配色、尺寸和 PNG/PDF 导出
│  ├─ plot.py                   单次实验的结构图、训练曲线和分类图
│  ├─ tuning_report.py          汇总 9 组调参结果
│  ├─ cv_report.py              汇总内层验证和外层测试
│  ├─ cv_probe.py               测试频带和局部电极扰动对预测的影响
│  ├─ cv_memory.py              测量 Windows 推理进程内存
│  ├─ cv_analysis.py            分析个体差异、频率响应、空间权重与推理成本
│  ├─ plot_ablation.py          复核消融结果并绘图
│  └─ plot_multiseed.py         复核多种子结果，计算置信区间并绘图
├─ requirements.txt             核心 Python 依赖
├─ .gitignore                   版本控制忽略规则
├─ .venv/                       本机虚拟环境
├─ .demo_data/                  Demo 生成的模拟输入
└─ __pycache__/                 Python 自动生成的缓存
```

### 1.1 已有结果与复现实验目录

[基准](results/r1f1_inner1/) · [调参](results/tuning_round1/README.md) · [交叉验证](results/cv_02/README.md) · [可解释性](results/cv_02_analysis/README.md) · [消融](results/ablation_screen/README.md) · [多种子](results/multiseed_02/README.md)

提交版在 **results/** 下保留报告、配图、配置和训练记录。以下目录树说明重新运行后生成的 **outputs/**，不包含在提交中。原始信号、逐折模型、推理缓存和临时文件均未上传。

**查看跨被试测试成绩**请打开 `cv_02/README.md`，**比较不同种子的稳定性**请打开 `multiseed_02/README.md`，**查看模型学到了什么**请打开 `cv_02_analysis/README.md`。以下路径都从模块目录的 `outputs/` 开始，重复结构只展开一例。

```text
outputs/
├─ r1f1_inner1/                 实验一：默认参数基准，固定第 1 次重复、第 1 折、内层第 1 组
│  ├─ best.pth                  验证集平衡准确率最高的模型，学习率 0.001
│  ├─ run.json                  配置、人员名单、样本数、最佳轮次与耗时
│  ├─ history.csv               每轮训练和验证记录
│  └─ figures/                  网络结构、训练曲线和滤波器图
├─ tuning_round1/               实验二：单因素调参，固定同一批训练和验证被试
│  ├─ 00_baseline/              复用实验一的基准结果
│  ├─ 01_lr_0.0001/             学习率 0.0001
│  ├─ 02_lr_0.0005/             学习率 0.0005，后续实验采用的配置
│  │  └─ best.pth               02 组最佳验证权重，已复制到 checkpoints/
│  ├─ 03_batch_16/              每批 16 段
│  ├─ 04_batch_32/              每批 32 段
│  ├─ 05_dropout_0.25/          随机失活概率 0.25
│  ├─ 06_dropout_0.75/          随机失活概率 0.75
│  ├─ 07_kernel_15/             时间卷积核长度 15
│  ├─ 08_kernel_50/             时间卷积核长度 50
│  ├─ summary.csv               各配置的验证指标及相对基准的变化
│  └─ comparison.png            9 组参数对比图
├─ cv_02/                       实验三：跨被试交叉验证，3 次重复 × 5 个外层折
│  ├─ plan.json                 固定配置、人员划分与重训轮次规则
│  ├─ repeat_01/                第 1 次重复，另有 repeat_02、repeat_03
│  │  └─ fold_01/               第 1 个外层折，每次重复有 fold_01 至 fold_05
│  │     ├─ inner_01/           内层第 1 组，保存 best.pth 和验证预测
│  │     ├─ inner_02/           内层第 2 组，换一批验证被试
│  │     ├─ inner_03/           内层第 3 组，三个最佳轮次的中位数用于重训
│  │     └─ outer_test/         在完整训练池重训后，对留出被试测试
│  │        ├─ refit.pth        本折重训后的模型
│  │        ├─ metrics.json     外层测试指标
│  │        ├─ predictions.npz  真实标签、预测类别和两类概率
│  │        └─ figures/         混淆矩阵、ROC、PR 等测试图表
│  ├─ inner_validation.csv      45 次内层验证结果
│  ├─ outer_test.csv            15 次外层测试结果
│  ├─ repeat_oof.csv            每次重复合并所有折外预测后的指标
│  ├─ summary.csv               15 个外层折的均值与标准差
│  └─ outer_comparison.png      各折测试表现对比
├─ cv_02_analysis/              实验三的扩展分析：复用 15 个外层模型，无需再训练
│  ├─ figures/                  个体差异、频响、空间组合、扰动和推理成本图
│  ├─ tables/                   各图对应的数值与统计表
│  ├─ filter_bank.npz           全部时间卷积核的频率响应
│  └─ probes/                   频带及电极扰动的推理缓存
├─ ablation_screen/             实验四：固定划分，比较网络各部分的作用
│  ├─ A0_full/                  完整模型，复用交叉验证首个内层模型
│  ├─ A1_no_log/                去掉对数变换
│  ├─ A2_relu_mean/             用 ReLU 替代平方，并去掉对数
│  ├─ A3_channel_mean/          用电极等权平均替代空间卷积
│  ├─ A4_no_dropout/            关闭 Dropout
│  ├─ summary.csv               各变体指标与相对 A0 的变化
│  └─ figures/                  消融对比图
├─ multiseed_02/                实验五：固定 02 组参数及人员划分，检验训练稳定性
│  ├─ seed_42/                  重跑原种子，核对能否复现
│  ├─ seed_43/                  独立训练，保存 best.pth、run.json、history.csv
│  ├─ seed_44/                  同上，种子 44
│  ├─ seed_45/                  同上，种子 45
│  ├─ seed_46/                  同上，种子 46
│  ├─ results.csv               每个种子的最佳轮次与验证指标
│  ├─ summary.csv               均值、样本标准差和 95% t 置信区间
│  ├─ validation_predictions.csv  同一验证样本在五个模型上的预测
│  └─ seed_stability.png        五次最佳分数与完整验证曲线
├─ demo_时间戳/                 模拟数据流程检查，不计入正式结果
└─ *.log                        训练与断点续跑日志
```

### 1.2 如何选择模型文件

| 使用场景 | 文件 | 选取依据 |
|---|---|---|
| GUI 联调或复现 02 组单折结果 | `checkpoints/best.pth` | 固定划分下验证 BA 最高的轮次 |
| 复现某个外层折的测试结果 | `outputs/cv_02/repeat_01/fold_01/outer_test/refit.pth` | 示例为第 1 次重复第 1 折，其他折需替换对应编号 |
| 对比不同随机初始化的预测 | `outputs/multiseed_02/seed_43/best.pth` | 替换种子编号即可切换到该次训练的最佳轮次 |

每个训练目录中的 `run.json` 记录实际配置和被试名单。调参和内层验证的 `val_metrics.json`、`val_predictions.npz` 对应验证集。跨被试测试成绩取自各折 `outer_test/`，15 折平均分不对应某一个权重文件。

GUI 直接使用 `checkpoints/best.pth`。表中其余 outputs 路径在复现实验后生成。

## 2. 模型结构与信号处理流程

[model.py](model.py) 中的 `build()` 负责构建模型。正式实验使用 Braindecode 的 `ShallowFBCSPNet`，本地 `ShallowNet.forward()` 展示每一步的计算。前两层先学习频率和电极组合，随后计算各时间窗的对数功率，最后将这些特征转换成左右手两个类别的分数。

<p align="center">
  <img src="mermaid-diagram%20%281%29.png" width="420" alt="ShallowFBCSPNet 从脑电输入到左右手分类的模型流程图">
</p>


### 2.1 输入与前向传播

预处理将信号统一至 160 Hz、μV，进行 4–40 Hz 带通滤波，从提示开始截取 3 秒。每段含 64 个电极、每个电极 480 个采样点。T1 对应左手（0），T2 对应右手（1），休息事件不参与分类。模型直接读取时域信号 `X`，无需把预处理阶段保存的频带特征拼入输入。

下表按信号含义排列维度，省略批量维度和长度为 1 的轴。Braindecode 和本地实现内部的时间轴、电极轴顺序不同。

| 处理步骤 | 单段输出 | 学习或计算的内容 |
|---|---|---|
| 输入 | 64 电极 × 480 点 | 同一时段各电极的电位变化 |
| 时间卷积 | 40 个滤波器 × 64 电极 × 456 点 | 所有电极共享 40 个长度为 25 的卷积核。每个核沿时间滑动，学习对不同频率成分的响应 |
| 空间卷积 | 40 路 × 456 点 | 每一路综合 64 个电极和 40 个时间滤波器的输出，学习电极间的加权组合 |
| 批归一化 | 40 路 × 456 点 | 训练时按批次调整各路特征的尺度，推理时使用训练期间保存的统计量 |
| 逐点平方 | 40 路 × 456 点 | 正负波动都转为非负值，为计算局部功率做准备 |
| 平均池化 | 40 路 × 26 窗 | 每 75 点求一次均方值，窗口每次移动 15 点，保留功率随时间的变化 |
| 安全对数 | 40 路 × 26 窗 | 对功率取对数，压缩数值范围并避免对零取对数。 |
| Dropout | 40 路 × 26 窗 | 训练时以 0.5 的概率随机置零，验证和预测时关闭 Dropout |
| 分类卷积 | 2 个分数 | 综合 40 路、26 个时间窗的特征，输出左、右手的原始分数（logits） |
| Softmax 与类别选择 | 2 个概率、1 个类别 | 预测接口将两个分数转换成概率，选择概率较大的类别。训练时直接把原始分数交给交叉熵 |

例如，一路空间特征在某个窗口内的 75 个值记作 `z₁ … z₇₅`，该窗口送入分类层前的对数功率为 `log(max(ε, (z₁² + … + z₇₅²) / 75))`。全段共有 `⌊(456 − 75) / 15⌋ + 1 = 26` 个窗口。完整模型共有 **105,602 个可训练参数**。

### 2.2 训练、选模与预测

1. **按人划分。** 同一被试的所有片段留在同一子集。固定划分实验使用第 1 次重复、第 1 个外层折的第 1 个内层划分（`r1f1/inner1`），训练 58 人、2,601 段，验证 29 人、1,329 段。
2. **更新参数。** 每轮打乱训练样本，每批最多 64 段。交叉熵直接接收两个原始分数和真实标签，反向传播后由 Adam 更新权重。
3. **选择轮次。** 每轮结束后计算验证集平衡准确率（BA），即左右手召回率的平均值。仅在 BA 严格提高时更新 `best.pth`，连续 15 轮未提高则早停，最多训练 100 轮。
4. **跨被试测试。** 交叉验证共 3 次重复，每次 5 个外层折。每折先在训练池内做 3 次内层验证，再按最佳轮次的中位数从头重训，最后评估该折留出的被试。共完成 45 次内层验证和 15 次外层测试。
5. **新信号预测。** `Predictor` 加载指定权重并切换到评估模式，对两个分数做 Softmax，按 `[左手, 右手]` 返回概率，取较大的类别作为预测。

### 2.3 默认配置与 02 组

| 参数 | 默认基准（00） | 02 组 |
|---|---:|---:|
| Adam 学习率 | 0.001 | **0.0005** |
| 权重衰减 | 0.0001 | 0.0001 |
| 批量大小 | 64 | 64 |
| Dropout | 0.5 | 0.5 |
| 时间核长度 | 25 | 25 |
| 训练种子 | 42 | 42，多种子实验另用 43–46 |

单次训练读取 `config.py`。调参以保存的基准配置为起点，交叉验证与消融使用 `cross_validate.py` 中的 `MODEL`、`PARAMS`，多种子实验读取 02 组的 `run.json`。修改默认配置前请先确认实验入口。

## 3. GUI 预测接口

GUI 通过 [predict.py](predict.py) 的 `Predictor` 调用模型。界面启动时加载一次权重。用户点击“预测”后，读取模块准备好脑电片段，后台线程调用 `predict()`，界面主线程收到结果后更新类别和两条概率条。切换模型时再重新加载权重。

### 3.1 输入与返回值

| 接口或字段 | 数据类型与形状 | 用途 |
|---|---|---|
| `Predictor(checkpoint, device="cpu")` | 权重文件路径和计算设备 | 支持直接加载 `best.pth` 或 `refit.pth`，自动恢复模型结构并切换到评估模式 |
| `predictor.predict(x)` | 单段 `(64, 480)` 或批量 `(N, 64, 480)` | 传入数值数组，建议使用 NumPy 的 `float32`，最后一维为时间 |
| `classes` | 整数数组 `(N,)` | `classes[i]` 为第 i 段的类别，0 为左手运动想象，1 为右手运动想象 |
| `probabilities` | 浮点数组 `(N, 2)` | `[i, 0]` 为左手概率，`[i, 1]` 为右手概率，范围均为 0–1 |

**单段输入也保留批量维度**，第一段结果取 `classes[0]` 和 `probabilities[0]`。预测无需真实标签。模型只区分左右手，休息或无效片段也会得到二分类结果，接口没有内置拒判逻辑。

### 3.2 GUI 需要准备的信号

- **采样和单位**。参照 [../data/preprocess.py](../data/preprocess.py)，将连续脑电统一到 160 Hz 和 μV，进行 4–40 Hz 带通滤波，从提示开始截取 3 秒。已经预处理的 `X` 可直接使用。
- **电极顺序**。以随权重提供的 [channels.json](checkpoints/channels.json) 为参考，按通道名对齐外部设备。若输入为时间在前的 `(480, 64)`，确认轴含义后转置。
- **输入检查**。接口会检查形状、NaN 和 Inf，无法识别单位错误或电极错序。原始 EDF 文件、设备数据流及文件路径需要先由读取模块转换为预处理好的数组。

### 3.3 启动时加载模型，预测时调用函数

以下示例可放在与 `predict.py` 同级的 GUI 模块中。示例使用 02 组的最佳验证权重联调。若 GUI 位于其他目录，请让 Python 能导入项目模块，并将 `ROOT` 指向本模块目录。

```python
from pathlib import Path
import numpy as np
from predict import Predictor

ROOT = Path(__file__).resolve().parent
checkpoint = ROOT / "checkpoints/best.pth"
predictor = Predictor(checkpoint, device="cpu")  # 启动时加载一次

def classify_segment(segment):
    # 在后台任务中调用，将两组数组整理为界面字段
    x = np.asarray(segment, dtype=np.float32)
    if x.shape != (64, 480):
        raise ValueError(f"需要 64 个电极 × 480 个采样点，收到 {x.shape}")
    classes, probabilities = predictor.predict(x)
    index = int(classes[0])
    return {
        "class_id": index,
        "label": ("左手运动想象", "右手运动想象")[index],
        "left_prob": float(probabilities[0, 0]),
        "right_prob": float(probabilities[0, 1]),
    }
```

上面的字典由示例函数 `classify_segment()` 封装，原始接口返回两个数组。结果栏显示 `label`，两条概率条分别绑定 `left_prob` 和 `right_prob`。若控件范围为 0–100，左手概率条可使用 `round(100 * result["left_prob"])`。单次预测概率与第 4 节的实验准确率含义不同。

权重加载失败时，提示检查文件路径和依赖，并禁用预测按钮。输入不合格时，清空上一次预测，显示错误信息。

### 3.4 用真实样本联调

把下面的代码接在上例后面，用固定验证集的前三段检查单段显示、批量返回和概率之和。

```python
if __name__ == "__main__":
    with np.load(ROOT / "../data/r1f1/inner1/val.npz", allow_pickle=False) as data:
        segments = data["X"][:3]

    result = classify_segment(segments[0])
    print(result["label"], f"左手 {result['left_prob']:.2%}",
          f"右手 {result['right_prob']:.2%}")

    classes, probabilities = predictor.predict(segments)
    assert classes.shape == (3,) and probabilities.shape == (3, 2)
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert int(classes[0]) == result["class_id"]
```

已有预处理好的 `../data/one.npy` 时，也可在模块目录通过命令行检查相同权重。

```shell
python predict.py ../data/one.npy --checkpoint checkpoints/best.pth
```

`--checkpoint` 直接指定权重文件。命令行的 `--run` 接收相对 `outputs/` 的实验目录并自动追加 `best.pth`。使用外层的 `refit.pth` 时，将第 3.3 节的 `checkpoint` 换成对应文件路径。

## 4. 实验结果

| 实验 | 数据范围 | 主要结果 |
|---|---|---|
| 单因素调参 | 固定内层划分，9 组配置 | 基准验证 BA 为 74.25%，02 组为 75.73%，提高 1.48 个百分点 |
| 跨被试交叉验证 | 15 个外层测试折等权平均 | **测试 BA 76.50%**，折间标准差 2.78 个百分点，Macro F1 为 0.7628，ROC-AUC 为 0.8531 |
| 多种子实验 | 固定内层划分，5 次独立训练 | **验证 BA 74.65%**，样本标准差 0.79 个百分点，均值的近似 95% t 置信区间为 73.67%–75.64% |
| 消融实验 | 固定内层划分，种子 42 | 完整模型验证 BA 为 75.73%，电极等权平均变体降至 51.53% |

交叉验证改变被试划分，多种子实验只改变初始化、样本打乱和 Dropout 等训练随机因素。两者的标准差回答不同问题。02 组在首个内层划分上筛选后用于所有折，其他折未重新搜索超参数，外层汇总可能受到选参偏差影响。

### 4.1 多种子与消融明细

| 种子 | 最佳轮次 | 验证 BA | 验证准确率 | Macro F1 |
|---:|---:|---:|---:|---:|
| 42 | 47 | 75.73% | 75.70% | 0.7560 |
| 43 | 36 | 74.26% | 74.27% | 0.7426 |
| 44 | 46 | 74.34% | 74.34% | 0.7434 |
| 45 | 21 | 73.75% | 73.74% | 0.7374 |
| 46 | 50 | 75.18% | 75.17% | 0.7515 |

五次验证 BA 的极差为 1.98 个百分点。五个模型在 1,329 段验证样本中对 935 段给出了相同预测，其中也包含共同误判。

| 消融组 | 结构变化 | 验证 BA | 相对 A0（百分点） |
|---|---|---:|---:|
| A0 | 完整模型 | 75.73% | 0.00 |
| A1 | 去掉对数，保留平方和均值池化 | 72.38% | −3.35 |
| A2 | 用 ReLU 替代平方，同时去掉对数 | 71.90% | −3.83 |
| A3 | 用电极等权平均替代可学习的空间卷积 | 51.53% | −24.20 |
| A4 | 关闭 Dropout | 74.58% | −1.15 |

A3 的降幅最大。它同时取消了时间滤波器之间的可学习混合，参数量从 105,602 降至 3,202，因此不能将全部降幅归因于电极权重。以上消融结果仅来自单次划分和单个种子。

### 4.2 模型对哪些频率和电极组合敏感

在 `outputs/cv_02_analysis/figures/` 中，按以下顺序查看图表。

- `03_filter_bank.png` 展示 15 个外层模型共 600 个时间卷积核的幅频响应。各核在 4–40 Hz 内归一化后，平均相对增益在 **21.9 Hz** 达到峰值。
- `04_joint_response.png` 加入空间卷积和批归一化的缩放，平均响应峰值为 **22.5 Hz**。这两张图描述网络前端，未包含平方、池化、对数和分类层。
- `05_spatial.png` 展示电极组合权重。`06_perturbations.png` 展示改变特定频带或局部电极信号后预测如何变化。权重大小不能直接解释为某个脑区的生理贡献。

## 5. 环境与数据准备

以下命令均在**模块目录**执行，即包含 `train.py` 和 `requirements.txt` 的目录。已有可用环境时可直接激活，无需重复创建。

```shell
conda create -n eeg python=3.11 -y
conda activate eeg
python -m pip install -r requirements.txt "numpy>=2.0" mne scipy
```

预处理使用 NumPy 2.0 起提供的 `np.trapezoid`。训练时自动检测 CUDA，没有可用 GPU 时使用 CPU。

### 5.1 下载、预处理与被试划分

已有完整数据和划分名单时可跳过本步。

```shell
python ../data/download.py
python ../data/preprocess.py
python ../data/split.py
```

| 步骤 | 处理内容 | 完整数据集的预期输出 |
|---|---|---|
| 下载 | 获取 109 名被试的 R04、R08、R12 三轮记录，跳过已存在的文件 | `../data/raw/eegmmidb/` 下共 327 个 EDF 文件 |
| 预处理 | 统一至 160 Hz 和 μV，进行 4–40 Hz 带通滤波，从提示开始截取 3 秒 | `../data/processed/eegmmidb/subjects/` 下共 109 个 NPZ 文件 |
| 划分 | 按被试进行 3 次重复、外层 5 折、内层 3 折的嵌套交叉验证 | `../data/splits/eegmmidb/binary/nested_cv.json`，共 15 个外层折 |

每个被试文件包含时域信号 `X`、标签 `y`、被试编号 `subjects`、轮次、通道名称和频带特征等。ShallowFBCSPNet 使用形状为 `(N, 64, 480)` 的 `X`。标签 `0` 表示左手运动想象（T1），`1` 表示右手运动想象（T2），休息事件不参与分类。

**划分脚本只保存被试名单。** 完整数据应显示 109 名被试、15 个外层折，每折含 3 个内层划分。若人数不足，先检查下载和预处理是否完整，再重新生成名单。详细说明见 [数据文档](../data/README.md)。

### 5.2 导出固定划分

单折训练、调参和多种子实验使用此步骤。如果已有对应的两个 NPZ 文件，可直接使用。

在模块目录运行 `python` 进入交互环境，粘贴以下代码。代码复用 [split.py](../data/split.py) 的读取函数，将每段对应的被试编号转为训练入口识别的 `subject_ids`。

```python
import json
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, str(Path.cwd().parent))
from data.split import OUTPUT_FILE, load_subjects

fold = json.loads(OUTPUT_FILE.read_text(encoding="utf-8"))[0]
inner = fold["inner"][0]
folder = Path("../data") / fold["key"] / "inner1"
folder.mkdir(parents=True, exist_ok=True)

for name in ("train", "val"):
    batch = load_subjects(inner[name])
    np.savez(folder / f"{name}.npz", X=batch["X"], y=batch["y"],
             subject_ids=batch["subjects"])
    print(name, len(inner[name]), batch["X"].shape)

exit()
```

## 6. 复现实验

### 6.1 单折基准与调参

回到终端执行以下命令。第一条命令训练官方模型，第二条命令根据保存的权重和日志生成图表。

```shell
python train.py --data ../data/r1f1/inner1 --run r1f1_inner1 --backend braindecode
python -m tools.plot --run r1f1_inner1
```

单次训练使用新的 `--run` 名称以避免覆盖已有目录。可追加 `--lr 0.0005` 单独训练 02 组配置。

运行调参脚本前需已有 `outputs/r1f1_inner1/run.json`、`best.pth` 和 `history.csv`。00 组复用基准，其余组分别改变学习率、批量大小、Dropout 或时间核长度。

```shell
python tune.py --workers 2
python -m tools.tuning_report
```

### 6.2 多种子实验

准备好固定划分的两个 NPZ 文件及 `outputs/tuning_round1/02_lr_0.0005/run.json` 后执行以下命令。训练完成后自动生成图表。仅需重新统计和绘图时，单独运行第二条命令。

```shell
python multiseed.py
python -m tools.plot_multiseed
```

### 6.3 交叉验证与消融

交叉验证直接按名单读取每人的 NPZ，无需导出固定划分。消融实验复用第 1 次重复、第 1 折、第 1 组内层验证的权重作为 A0，因此要先完成该组训练。

```shell
python cross_validate.py --workers 2
python -m tools.cv_report
python ablation.py
```

单独重绘消融图使用 `python -m tools.plot_ablation`。交叉验证、消融和多种子脚本会复用已完成的结果。更换数据或配置前应先另存相应输出目录，避免混用旧结果。

### 6.4 用已有模型生成解释性分析

准备好 15 个外层模型及其预测文件后，依次执行以下命令。第二条仅适用于 Windows，可跳过。第一条会缓存扰动推理结果，更换预处理数据后应先移走旧的 `probes/` 缓存。

```shell
python -m tools.cv_probe
python -m tools.cv_memory
python -m tools.cv_analysis
```

### 6.5 评估另行准备的测试集

对于已有独立 `test.npz` 和对应模型的实验，可使用以下命令。将占位符替换为实际目录与实验名。测试文件需包含 `X` 和 `y`，建议同时提供 `subject_ids` 以检查被试重叠。

```shell
python test.py --data "<测试文件所在目录>" --run "<实验名>"
python -m tools.plot --run "<实验名>"
```

结果保存在 `outputs/<实验名>/`。

| 文件 | 内容 |
|---|---|
| `best.pth`、`run.json` | 最优权重、模型配置、样本数、训练耗时和最佳轮次 |
| `history.csv` | 每轮训练与验证的损失、准确率、平衡准确率 |
| `metrics.json` | Accuracy、Precision、Recall、F1、Balanced Accuracy、ROC-AUC、耗时、模型大小和参数量 |
| `predictions.npz` | 测试标签、预测类别和两类概率 |
| `figures/` | 网络结构、学习曲线、滤波器响应，以及测试后的混淆矩阵、ROC、PR 和指标对比图 |

Precision、Recall、F1 采用宏平均，ROC 和 PR 以右手为正类。图表同时导出为 PNG 和 PDF，可独立重绘。

## 7. 模拟数据 Demo

如需先检查运行环境，安装依赖后即可单独执行以下命令，无需下载 EEGMMIDB。

```shell
python demo.py
```

Demo 使用种子 42 生成 48 段随机信号。训练、验证和测试各 16 段，每组左右手标签各 8 个。默认每段为 64 × 480，每批 8 段，训练 3 轮，共更新 6 次。随后自动执行独立测试、单段预测和绘图。

模拟输入位于 `.demo_data/demo_时间戳/`，输出位于 `outputs/demo_时间戳/`。终端最后打印图片目录，正常情况下会生成 4 组 PNG 和 PDF。模拟信号与标签无关，分数仅用于检查程序运行情况。

## 参考资料

- [团队项目](https://github.com/ysy664433/EEG-Cognitive-State-Classification)
- [Braindecode ShallowFBCSPNet 文档](https://braindecode.org/stable/generated/braindecode.models.ShallowFBCSPNet.html) · [模型源码](https://github.com/braindecode/braindecode/blob/master/braindecode/models/shallow_fbcsp.py)
- [Nature Figure 绘图参考](https://github.com/Yuan1z0825/nature-skills/tree/main/skills/nature-figure)
