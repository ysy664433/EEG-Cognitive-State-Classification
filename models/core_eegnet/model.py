"""EEGNet，使用 Braindecode 1.2.0 的卷积和最大范数约束。"""
from braindecode.models import EEGNet
from torch import nn


class ChannelMean(nn.Module):
    """每个时间核取一次电极平均，再复制为两路以保持后续 16 路输入。"""

    def forward(self, x):
        return x.mean(dim=2, keepdim=True).repeat_interleave(2, dim=1)


def ablate(net, variant):
    if variant == "base":
        return net
    if variant in ("no_point", "no_depth", "no_sep", "no_drop", "no_point_drop"):
        if variant in ("no_point", "no_sep", "no_point_drop"):
            point = net.conv_separable_point
            if point.in_channels != point.out_channels:
                raise ValueError("逐点卷积输入输出维数不同，不能直接跳过")
            net.conv_separable_point = nn.Identity()
        if variant in ("no_depth", "no_sep"):
            # 长度从 121 变成 120，8 倍池化后两种结构都留下 15 个位置。
            net.conv_separable_depth = nn.Identity()
        if variant in ("no_drop", "no_point_drop"):
            net.drop_1.p = net.drop_2.p = 0.
    elif variant == "mean_space":
        net.conv_spatial = ChannelMean()
    elif variant == "no_bn":
        net.bnorm_temporal, net.bnorm_1, net.bnorm_2 = (nn.Identity() for _ in range(3))
    elif variant == "no_elu":
        net.elu_1, net.elu_2 = nn.Identity(), nn.Identity()
    elif variant in ("freeze_time", "freeze_space", "freeze_both"):
        if variant != "freeze_space":
            net.conv_temporal.requires_grad_(False)
        if variant != "freeze_time":
            net.conv_spatial.requires_grad_(False)
    else:
        raise ValueError(variant)
    return net


def build(channels, times, params):
    net = EEGNet(
        n_chans=channels, n_times=times, n_outputs=2,
        F1=8, D=2, F2=16, kernel_length=params["time"],
        depthwise_kernel_length=16, pool1_kernel_size=4, pool2_kernel_size=8,
        drop_prob=params["dropout"], conv_spatial_max_norm=1,
        final_layer_with_constraint=True, norm_rate=0.25,
    )
    return ablate(net, params.get("ablation", "base"))
