# 三个主模型的补充实验

[实验结果和图表](../../results/analysis/supplement.md) · [33 组对照](../../results/analysis/data/overview.csv) · [主实验权重](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/tag/ten-models-nested-330) · [补充权重与逐试次预测](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/tag/three-models-ablations-254)

| 想回答的问题 | 命令中的实验名 | 做法 |
| --- | --- | --- |
| 晚一秒开始，或者只看一秒，还能分清左右手吗？ | `windows` | 改变截取时段，重新训练 |
| 少用几个电极会怎样？同样用 15 个，放在哪里更好？ | `electrodes` | 改变训练和测试时使用的电极，重新训练 |
| 模型对哪个频带更敏感？ | `bands` | 固定主模型，只屏蔽测试信号中的一个频带 |

只想看结果时，点上面的图表或下载预测记录即可。下面的命令都在**仓库根目录**运行。

## 先跑一折

这个例子只跑 FBCSP + SVM，使用第一轮第一折。无需下载任何权重。先看要做多少次训练，再准备数据。

```bash
python -m experiments.ablations plan windows --model fbcsp_svm --fold r1f1 --train-base
```

建议使用 Python 3.12。已有依赖或原始 EDF 时可以跳过相应步骤。

```bash
python -m pip install -r requirements-course.txt
python data/download.py
python -m experiments.ablations prepare
```

`prepare` 从 `data/raw/eegmmidb/` 读取 109 人的 R04、R08、R12，生成五种时间窗，共约 1.8 GB。只需准备一次。原始数据在别处时，在 `prepare` 后加 `--raw-dir "包含 S001 至 S109 的目录"`。提示前的一秒无法从主实验保存的三秒片段中还原，因此这里直接读 EDF。

```bash
python -m experiments.ablations run windows --model fbcsp_svm --fold r1f1 --train-base
```

这条命令拟合 1 份基准和 4 份时间窗权重，输出 3 组对照。先看 `shift` 这一行，原实验这一折的平衡准确率（BA）从 65.81% 降至 60.53%。[五折表](../../results/analysis/data/by_fold.csv)里的每一行都对应一个模型的一折。

| 输出行 | 基准 | 新条件 |
| --- | --- | --- |
| `shift` | 提示后 0–3 秒 | 提示后 1–4 秒 |
| `first` | 提示前 −1.25 至 −0.25 秒 | 提示后 0–1 秒 |
| `second` | 提示后 0–1 秒 | 提示后 1–2 秒 |

## 跑完整的五折

三种方式选一种。它们都用上一步准备的脑电数据，输出写入 `experiments/ablations/outputs/`。主实验目录和下载包里的权重不会被覆盖。

### 已有主实验权重，训练补充模型

将[主实验 ZIP](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/download/ten-models-nested-330/EEG-ten-models-weights-330.zip) 中的 `models/` 放到仓库根目录。已有同名权重时先备份。330 份权重中，这里只用三个主模型第一轮的 35 份。

```bash
python -m experiments.ablations plan all
python -m experiments.ablations run all
```

完整运行会拟合 140 份时间窗权重和 114 份电极权重。频带屏蔽沿用 35 份基准权重。

### 没有权重，连基准一起训练

```bash
python -m experiments.ablations run all --train-base
```

这会另拟合 35 份基准。所有训练均沿用[主实验各折选定的参数和轮数](../../results/analysis/data/main/choices.csv)。外层训练组中的人参与拟合，测试组只用于评分。

### 两个权重包都有，直接测试

按上文放好主实验权重。另将[补充权重 ZIP](https://github.com/ysy664433/EEG-Cognitive-State-Classification/releases/download/three-models-ablations-254/EEG-ablation-weights-254.zip) 解压到仓库外，例如仓库的上一级。`--replay` 指向能直接看见 `windows/` 和 `electrodes/` 的目录。只加载可信来源的文件，两个发布页均提供校验值。

```bash
python -m experiments.ablations run all --replay "../EEG-ablation-weights-254"
```

程序会先对照[权重索引](../../results/analysis/data/weights.csv)检查所需补充权重，再用测试组脑电重新推理。此命令不训练模型。

## 怎么缩小范围

把 `all` 换成 `windows`、`electrodes` 或 `bands`。加 `--model` 选 `shallow`、`eegnet` 或 `fbcsp_svm`。加 `--fold` 只跑 `r1f1` 至 `r1f5` 中的一折。网络默认使用 113、227、349 三个种子，FBCSP + SVM 只用 113。

```bash
python -m experiments.ablations run electrodes --model shallow --fold r1f1 --seed 113
python -m experiments.ablations run bands --model eegnet
```

## 输出怎么看

- `outputs/data/` 存放信号和试次编号。更换数据时先移走旧缓存和旧的本地权重，再执行 `prepare`。
- `outputs/weights/` 保存新训练的权重。中途停止后重复原命令，可续用配置、人员、种子和输入一致的已完成权重。
- `outputs/reports/` 下每次运行新建一个目录。`overview.csv` 看分差，`by_fold.csv` 看逐折成绩，`subjects.csv` 查每个人的左右手召回率和 BA。`predictions/` 按条件、折号、模型和种子保存预测。`settings.json` 记录本次范围。
- `mean` 是新条件 BA 减去基准 BA，乘 100 得到百分点。先在每个人内部平均各训练种子，再对人等权平均。仅跑一折时，汇总和区间仅对应这一折的人。完整五折才覆盖 109 人。

## 从哪里读代码

| 文件 | 关键步骤 |
| --- | --- |
| [`__main__.py`](__main__.py) | 解析 `plan`、`prepare`、`run` 三条命令，选择任务范围。 |
| [protocol.py](protocol.py) | 选取第一轮五折的配置，列出训练任务和比较方向。FBCSP 的三电极对照固定每频带两个空间分量，其他电极组也按两个分量比较。原折已用两个时直接复用。 |
| [signals.py](signals.py) | 读取 EDF、按人划分并核对名单。三秒窗先连续滤波再截取，一秒窗先截取再独立滤波。频带屏蔽将指定范围内的傅里叶系数置零。 |
| [train.py](train.py) | 调用 [models/api.py](../../models/api.py) 中的网络和传统分类器。标准化参数与 CSP 只在训练组拟合。 |
| [run.py](run.py) | 加载或拟合每份模型，用留出的受试者测试，保存每个试次的结果。 |
| [metrics.py](metrics.py) | 配对同一人的两项成绩，按人重采样 20,000 次计算分差的 95% 描述区间。 |

运行 `python -m unittest discover -s experiments/ablations/tests` 可检查实验分组、时间窗、频带处理和计分，无需下载脑电数据或启动训练。
