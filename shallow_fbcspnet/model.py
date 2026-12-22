"""输入 [B, 电极, 时间]，输出 [B, 2] 未归一化分数。"""
from importlib.util import find_spec
import numpy as np  # 在本机 Anaconda 中先加载 NumPy 的数学库
import torch
from torch import nn


class ShallowNet(nn.Module):
    """依照 Braindecode 的默认分层方式实现，便于逐行查看计算过程。"""
    def __init__(self, n_chans, n_times, n_outputs, n_filters_time,
                 filter_time_length, n_filters_spat, pool_time_length,
                 pool_time_stride, drop_prob):
        super().__init__()
        # 每个电极共享同一组时间滤波器，默认 480 -> 456 个时间点。
        self.conv_time = nn.Conv2d(1, n_filters_time, (1, filter_time_length))
        # 同时混合时间特征和所有电极，将电极轴压缩到 1。
        self.conv_spat = nn.Conv2d(n_filters_time, n_filters_spat, (n_chans, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters_spat)
        self.pool = nn.AvgPool2d((1, pool_time_length), stride=(1, pool_time_stride))
        self.drop = nn.Dropout(drop_prob)
        windows = 1 + (n_times - filter_time_length + 1 - pool_time_length) // pool_time_stride
        if windows < 1:
            raise ValueError("时间卷积后长度不足一个池化窗口")
        self.classifier = nn.Conv2d(n_filters_spat, n_outputs, (1, windows))
        for layer in (self.conv_time, self.conv_spat, self.classifier):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.conv_time(x.unsqueeze(1))
        x = self.bn(self.conv_spat(x))
        power = self.pool(x.square())            # 局部均方功率
        features = power.clamp_min(1e-6).log()   # 避免 log(0)
        return self.classifier(self.drop(features)).flatten(1)


class ChannelMean(nn.Module):
    """对 64 个电极等权平均，保留 40 路时间滤波输出。"""
    def __init__(self, combined):
        super().__init__()
        self.conv_time = combined.conv_time

    def forward(self, x):
        # 时间卷积在电极间共享，先平均与卷积后平均等价。
        return self.conv_time(x.mean(dim=-1, keepdim=True))


def build(params, backend):
    if backend == "auto":
        backend = "torch" if find_spec("braindecode") is None else "braindecode"
    if backend == "braindecode":
        from braindecode.models import ShallowFBCSPNet
        options = params.copy()
        variant = options.pop("ablation", "A0")
        if variant not in ("A0", "A1", "A2", "A3", "A4"):
            raise ValueError(variant)
        net = ShallowFBCSPNet(**options, final_conv_length="auto")
        if variant in ("A1", "A2"):
            net.pool_nonlin_exp = nn.Identity()
        if variant == "A2":
            net.conv_nonlin_exp = nn.ReLU()
        if variant == "A3":
            assert options["n_filters_time"] == options["n_filters_spat"]
            net.conv_time_spat = ChannelMean(net.conv_time_spat)
        if variant == "A4":
            assert net.drop.p == 0
        return net, backend
    if backend == "torch":
        return ShallowNet(**params), backend
    raise ValueError(backend)
