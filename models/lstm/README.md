# LSTM

## 模型原理

每个试次按时间顺序输入 480 个时间步，每一步是同一时刻 64 个电极的读数。单层 LSTM 用 32 维隐藏状态记录此前的信号信息。

遗忘门 $f_t$ 控制保留多少旧记忆，输入门 $i_t$ 决定写入多少候选信息，输出门 $o_t$ 决定当前隐藏状态。核心更新为

$$
c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t,\qquad
h_t=o_t\odot\tanh(c_t)
$$

其中 $\odot$ 表示逐元素相乘。门控使网络可以在连续采样点之间选择性保留信息。

内层验证比较两种读出方式。`last` 使用第 480 步的隐藏状态，`mean` 对全部 480 步的隐藏状态求平均。两者都输出 32 维向量，再经 0.5 的 Dropout 和全连接层得到两个类别分数。学习率为 0.001。

## 输入与处理

输入为 64 通道、480 个采样点的 EEG 试次。使用训练集各通道的均值和标准差做标准化。训练采用 AdamW 和带类别权重的交叉熵，内层三折根据按被试平均的平衡准确率选择参数和轮数。推理时取 Softmax 的右手类别概率，达到 0.5 判为右手。

## 运行方法

对 EEG 时序建模，比较最后时刻和时间平均两种读出方式。 候选超参数见 [config.yaml](config.yaml)。在项目根目录按顺序执行。

```bash
python models/lstm/train.py
python models/lstm/test.py
python models/lstm/predict.py S004
```

默认权重为 `weights/r1f1/s113/model.pt`。测试输出见 `outputs/r1f1/s113/`。其他折、种子和输入格式见[统一接口](../README.md)。
