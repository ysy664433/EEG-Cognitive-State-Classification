import torch
from torch import nn
from torch.nn import functional as F


class Square(nn.Module):
    def forward(self, x):
        return x.square()


class SafeLog(nn.Module):
    def forward(self, x):
        return x.clamp_min(1e-6).log()


class ShallowFBCSPNet(nn.Module):
    def __init__(self, channels, times):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 40, (1, 16)), nn.Conv2d(40, 40, (channels, 1), bias=False),
            nn.BatchNorm2d(40), Square(), nn.AvgPool2d((1, 48), (1, 10)),
            SafeLog(), nn.Dropout(0.5), nn.Flatten())
        pooled = (times - 16 + 1 - 48) // 10 + 1
        self.classifier = nn.Linear(40 * pooled, 2)

    def forward(self, x):
        temporal, spatial = self.features[0], self.features[1]
        kernel = torch.einsum("ofc,ft->oct", spatial.weight[..., 0], temporal.weight[:, 0, 0, :])
        bias = torch.einsum("ofc,f->o", spatial.weight[..., 0], temporal.bias)
        combined = F.conv1d(x, kernel, bias).unsqueeze(2)
        return self.classifier(self.features[2:](combined))


def build(channels, times, params):
    return ShallowFBCSPNet(channels, times)
