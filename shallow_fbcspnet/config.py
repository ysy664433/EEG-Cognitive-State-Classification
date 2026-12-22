"""只需在这里修改默认值。路径均相对于本文件。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"                 # 公共数据目录，要求按被试划分
OUTPUT = ROOT / "outputs"            # 每次实验按名称单独保存
FIGURES = "figures"                  # 相对实验目录的图片子目录
LABELS = ["Left", "Right"]           # 按公共数据的 0、1 顺序填写
SFREQ = 160                          # Hz，影响频率响应图
BACKEND = "auto"                     # auto 优先 Braindecode，也可指定 torch 或 braindecode
MODEL = dict(
    n_chans=64,                      # 电极数
    n_times=480,                     # 每段 3 s × 160 Hz
    n_outputs=2,                     # 左右手二分类
    n_filters_time=40,               # 时间滤波器个数
    filter_time_length=25,           # 每个时间核的采样点数
    n_filters_spat=40,               # 空间滤波器个数
    pool_time_length=75,             # 局部功率窗口
    pool_time_stride=15,             # 相邻窗口间隔
    drop_prob=0.5,                   # 训练时随机失活比例
)
TRAIN = dict(
    lr=0.001,                        # Adam 学习率
    weight_decay=0.0001,             # L2 惩罚系数
    batch_size=64,                   # 每次更新用多少段 EEG
    epochs=100,                      # 最大训练轮数
    patience=15,                     # 验证集平衡准确率连续多少轮不提升就停止
    seed=42,                         # 控制初始化与打乱，不改变公共划分
)
