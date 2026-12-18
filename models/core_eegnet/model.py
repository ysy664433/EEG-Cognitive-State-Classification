"""课程主模型 EEGNet，使用 Braindecode 1.2.0 的卷积和最大范数约束。"""
from braindecode.models import EEGNet


def build(channels, times, params):
    return EEGNet(
        n_chans=channels, n_times=times, n_outputs=2,
        F1=8, D=2, F2=16, kernel_length=params["time"],
        depthwise_kernel_length=16, pool1_kernel_size=4, pool2_kernel_size=8,
        drop_prob=params["dropout"], conv_spatial_max_norm=1,
        final_layer_with_constraint=True, norm_rate=0.25,
    )
