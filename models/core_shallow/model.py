"""课程主模型 ShallowFBCSPNet，使用 Braindecode 1.2.0 的原生初始化。"""
from braindecode.models import ShallowFBCSPNet


def build(channels, times, params):
    kernel, pool, stride = params["window"]
    return ShallowFBCSPNet(
        n_chans=channels, n_times=times, n_outputs=2,
        n_filters_time=40, n_filters_spat=40, filter_time_length=kernel,
        pool_time_length=pool, pool_time_stride=stride, pool_mode="mean",
        final_conv_length="auto", drop_prob=params["dropout"],
    )
