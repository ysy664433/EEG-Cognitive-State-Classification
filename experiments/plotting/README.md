# EEG 实验图解

基础图集共 12 张 PNG。存在完整结构消融结果时，批量绘图还会为每个完成的模式各生成一张图 14。[组合图](outputs/combined/)有 9 张，适合对照不同模型和实验条件。[单图](outputs/single/)有 3 张，适合单独展示某个结果。下文按默认输出清单排列，点击文件名即可查看已生成的图片。

## 指标说明

- **平衡准确率（BA）** 是左手和右手召回率的平均值。项目先计算每名被试的 BA，再对被试取平均。二分类随机猜测的参考水平为 50%。
- **准确率** 是全部试次中预测正确的比例。图 02 用它观察训练过程，图 01 和图 03 用验证集 BA 选参数。
- **变化量（ΔBA）** 等于改变条件后的 BA 减去对应基准 BA。比如从 78% 降到 70%，变化量为 −8 个百分点。

三个主模型分别是 ShallowFBCSPNet（简称 Shallow）、EEGNet 和 FBCSP + SVM。图 01–03 展示训练与验证过程，评价模型对新被试的识别能力时，优先看图 04 和图 05 的外层测试结果。

## 组合图 outputs/combined

### 01　超参数与训练轮次

[01-hyperparameter.png](outputs/combined/01-hyperparameter.png)

左图是 Shallow，右图是 EEGNet。每条线代表一组参数，圆点标出第一轮第一折内层验证选中的训练轮次。图例中的 K、P、S、LR 分别表示时间卷积核长度、池化窗长度、步长和学习率。

Shallow 在第 76 轮取得 76.99% 的验证 BA，EEGNet 在第 89 轮取得 76.67%。两个模型的最佳轮次不同，训练到第 100 轮未必能取得最高验证成绩。

### 02　训练准确率与损失

[02-training.png](outputs/combined/02-training.png)

左列是 Shallow，右列是 EEGNet。上排准确率越高越好，下排交叉熵损失越低越好。蓝线为训练集，粉线为验证集。实线表示 15 个外层划分的内层训练记录均值，阴影表示上下一个标准差。

从第 50 轮到第 100 轮，Shallow 的训练准确率从 91.0% 升至 94.3%，验证准确率仅从 75.4% 升至 76.2%，验证损失却从 0.62 升至 0.69。训练后期出现过拟合迹象。同期 EEGNet 的验证损失维持在约 0.59。

### 03　FBCSP 与 SVM 参数搜索

[03-fbcsp.png](outputs/combined/03-fbcsp.png)

上排为线性核，下排为 RBF 核。从左到右依次为常用四频带、等宽九频带、运动相关三频带。横轴是 SVM 惩罚参数 C，纵轴是每个频带保留的 CSP 分量数。六张图共用色标，颜色越深，验证 BA 越高。

第一轮第一折共比较 120 组参数。橙框标出的组合采用常用四频带、线性核、C = 1、每带 2 个分量，验证 BA 为 66.44%。该折中，增加分量数或改用非线性核都没有超过这组配置。

### 04　十模型分类性能

[04-comparison.png](outputs/combined/04-comparison.png)

按从左到右、从上到下的顺序，四张图分别展示 BA、准确率、宏平均 F1 和 ROC-AUC。所有子图都按 BA 排序，方便沿同一行比较一个模型的不同指标。BA 图中的横线表示 95% 描述区间。

按平均 BA 排名，Shallow 第 1，EEGNet 第 3，FBCSP + SVM 第 5。Shallow 的平均 BA 为 77.62%，三轮划分中均排名第一。要了解这一优势是否出现在大多数被试身上，可结合图 05。

### 05　被试成绩与模型间差异

[05-distribution.png](outputs/combined/05-distribution.png)

左图展示 109 名被试的 BA，每个点代表一名被试，小提琴越宽表示该分数附近的人越多。右图按同一名被试配对，用前一个模型的 BA 减去后一个模型的 BA。点在零线右侧表示前者得分更高。

Shallow 的平均 BA 比 EEGNet 高约 1.17 个百分点。逐人比较时，68 人用 Shallow 得分更高，1 人持平，40 人用 EEGNet 得分更高。平均排名第一的模型并不适合每一名被试。

### 06　时间窗位置与长度

[06-time-window.png](outputs/combined/06-time-window.png)

左图比较提示后 0–3 秒和 1–4 秒。右图比较提示前、提示后第 1 秒和第 2 秒三个独立训练的一秒片段。虚线标出 50% 的随机分类参考水平。

三秒窗后移一秒后，三个模型的 BA 都降到约 60%。在三个一秒片段中，提示后第 1 秒表现最好。两项结果都说明，截取脑电信号时应关注窗口起点。

### 07　电极数量与位置

[07-channels.png](outputs/combined/07-channels.png)

上排从左到右依次为全部 64 通道、运动区 15 通道、后部 15 通道和中央 3 通道。蓝点表示保留的电极，灰点表示未使用的电极。下排柱状图与上方四种方案一一对应。

只保留中央 3 个通道时，两个神经网络的 BA 均降到约 61%。固定为 15 个通道时，FBCSP + SVM 在运动区比后部高约 4.82 个百分点，说明电极位置也会影响分类效果。各条件相对配对基准的变化请看图 09。

### 08　频带屏蔽与左右手召回率

[08-frequency.png](outputs/combined/08-frequency.png)

左图展示固定模型权重后，分别屏蔽不同频带引起的 BA 变化。蓝色表示下降，红色表示上升。右图进一步拆分 8–13 Hz 和 13–30 Hz 两个频带下左右手召回率的变化。

同一条件下，左右手召回率变化的平均值就是 BA 变化。若一侧上升、另一侧下降，两者会部分抵消。因此左图接近零的格子，也要结合右图判断是否存在单侧识别能力下降。

### 12　模型大小与计算耗时

[12-efficiency.png](outputs/combined/12-efficiency.png)

从左到右分别比较权重文件大小、单试次 CPU 推理耗时、本机与云端训练耗时。中图的圆点为中位数，横线覆盖第 10 至第 90 百分位。推理计时不含采集、读盘和模型加载。

EEGNet 的权重文件最小，Shallow 的单试次 CPU 推理最快。Shallow 的推理耗时中位数约为 1.53 毫秒。评估在线演示的响应速度时，还要考虑信号采集、预处理和网络传输时间。

## 单图 outputs/single

### 05　各模型的被试成绩分布

[05-distribution-subjects.png](outputs/single/05-distribution-subjects.png)

这是图 05 的左半部分。横向比较三个模型的中位数，再看低分区域有多少点靠近或低于 50% 参考线。Shallow 在 109 名被试中有 1 人的 BA 不高于 50%，说明整体成绩较高时仍有个体识别困难。

### 07　四种电极方案的分类成绩

[07-channels-scores.png](outputs/single/07-channels-scores.png)

这是图 07 的柱状图。比较全部 64 通道与中央 3 通道，可以观察大幅精简电极后的性能变化。比较中间两组 15 通道方案，可以在数量相同的条件下单独考察位置的影响。

### 09　输入条件消融

[09-ablation.png](outputs/single/09-ablation.png)

每列对应一个模型，每行改变一项输入条件。横向看同一变化对哪种模型影响更大，纵向看同一模型对哪些条件更敏感。负值表示下降，离零越远，降幅越大。

例如，三秒窗后移后，FBCSP + SVM 的 BA 从 66.50% 降至 59.61%，下降约 6.89 个百分点。时间窗和电极实验重新训练了模型，频带实验只在测试时屏蔽信号。每格使用该项实验自己的配对基准，不能统一减去图 04 的三轮平均成绩。

## 运行方法

在仓库根目录打开终端，使用 `neuroworkload` 环境。绘图读取仓库里的 [实验结果](../../results/analysis/)，无需下载原始 EEG 或重新训练模型。

### 1. 激活环境并安装依赖

```bash
conda activate neuroworkload
python -m pip install -r requirements.txt
```

依赖已安装时可跳过第二条命令。建议使用 Python 3.12，并确保系统装有微软雅黑。

### 2. 生成基础图集与已有的结构消融图

```bash
python experiments/plotting/plot.py
```

图片以 600 DPI PNG 保存到 `experiments/plotting/outputs/`。重新运行会更新同名文件。批量绘图结束后，脚本会整理旧版输出。需要调整默认清单时，可修改 [_output.py](_output.py) 中的 `CORE` 和 `SINGLES`。

### 3. 只重画某一组

例如，只更新电极实验的组合图和成绩单图，运行以下命令。

```bash
python experiments/plotting/07_channels.py
```

若要同时导出这一组的全部独立子图，在命令末尾加上 `--all`。单独运行某一组不会整理其他图片。

### 4. 生成全部实验图和独立子图

```bash
python experiments/plotting/plot.py --all
```

## 14　ShallowFBCSPNet 内部结构

先按[实验说明](../README.md#shallow)生成全量结果。单独执行 `python experiments/plotting/14_shallow.py`，输出 `outputs/combined/14-shallow-fixed.png`。重训后加 `--mode retrain`，输出 `14-shallow-retrain.png`。

左图显示各变体和完整网络的逐人平均 BA。右图显示 109 人的配对差值分布，中线为中位数，菱形为均值。图 09 使用第一轮五折的输入对照，图 14 使用三轮五折的网络内部对照，两图各自计算基准。
