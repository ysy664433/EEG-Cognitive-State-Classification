"""ShallowFBCSPNet，使用 Braindecode 1.2.0 的原生初始化。"""
from braindecode.models import ShallowFBCSPNet
from torch import nn

# 三轮研究的编号也用于第一轮的联合对照。两条入口调用同一个 ablate。
STUDY = {"A0": "base", "A1": "no_log", "A2": "relu_mean", "A3": "mean_space", "A4": "no_drop"}


class Magnitude(nn.Module):
    def forward(self, x):
        return x.abs()


class ChannelMean(nn.Module):
    """Braindecode 输入为 (batch, 1, time, electrodes)。"""
    def __init__(self, combined):
        super().__init__()
        self.conv_time = combined.conv_time

    def forward(self, x):
        return self.conv_time(x.mean(dim=-1, keepdim=True))


def ablate(net, variant):
    """对新构造的网络或完成严格权重加载的网络应用一个变体。"""
    variant = STUDY.get(variant, variant)
    if variant in ("no_log", "relu_mean", "no_log_drop"):
        net.pool_nonlin_exp = nn.Identity()
        if variant == "relu_mean":
            net.conv_nonlin_exp = nn.ReLU()
        elif variant == "no_log_drop":
            net.drop = nn.Identity()
    elif variant == "mean_space":
        net.conv_time_spat = ChannelMean(net.conv_time_spat)
    elif variant == "no_drop":
        net.drop = nn.Identity()
    elif variant == "abs":
        net.conv_nonlin_exp = Magnitude()
    elif variant == "max_pool":
        net.pool = nn.MaxPool2d(net.pool.kernel_size, stride=net.pool.stride)
    elif variant == "no_bn":
        net.bnorm = nn.Identity()
    elif variant in ("freeze_time", "freeze_space", "freeze_both"):
        if variant != "freeze_space":
            net.conv_time_spat.conv_time.requires_grad_(False)
        if variant != "freeze_time":
            net.conv_time_spat.conv_spat.requires_grad_(False)
    elif variant != "base":
        raise ValueError(variant)
    return net


def build(channels, times, params):
    kernel, pool, stride = params["window"]
    net = ShallowFBCSPNet(
        n_chans=channels, n_times=times, n_outputs=2,
        n_filters_time=40, n_filters_spat=40, filter_time_length=kernel,
        pool_time_length=pool, pool_time_stride=stride, pool_mode="mean",
        final_conv_length="auto", drop_prob=params["dropout"],
    )
    return ablate(net, params.get("ablation", "A0"))
