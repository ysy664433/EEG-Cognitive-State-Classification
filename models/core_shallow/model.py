"""ShallowFBCSPNet，使用 Braindecode 1.2.0 的原生初始化。"""
from braindecode.models import ShallowFBCSPNet
from torch import nn


class ChannelMean(nn.Module):
    """Braindecode 输入为 (batch, 1, time, electrodes)。"""
    def __init__(self, combined):
        super().__init__()
        self.conv_time = combined.conv_time

    def forward(self, x):
        return self.conv_time(x.mean(dim=-1, keepdim=True))


def ablate(net, variant):
    """对新构造的网络或完成严格权重加载的网络应用一个变体。"""
    if variant in ("A1", "A2"):
        net.pool_nonlin_exp = nn.Identity()
        if variant == "A2":
            net.conv_nonlin_exp = nn.ReLU()
    elif variant == "A3":
        net.conv_time_spat = ChannelMean(net.conv_time_spat)
    elif variant == "A4":
        net.drop = nn.Identity()
    elif variant != "A0":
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
