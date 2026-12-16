import torch
from torch import nn


class EEGNet(nn.Module):
    def __init__(self, channels, times, kernel):
        super().__init__()
        self.temporal = nn.Conv2d(1, 8, (1, 80), padding="same", bias=False)
        self.spatial = nn.Conv2d(8, 16, (channels, 1), groups=8, bias=False)
        self.features = nn.Sequential(
            self.temporal, nn.BatchNorm2d(8), self.spatial, nn.BatchNorm2d(16), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(0.5),
            nn.Conv2d(16, 16, (1, 16), padding="same", groups=16, bias=False),
            nn.Conv2d(16, 16, 1, bias=False), nn.BatchNorm2d(16), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(0.5), nn.Flatten())
        self.classifier = nn.Linear(16 * (times // 32), 2)
        # 保留 V2 参数初始化顺序，固定种子时沿用同一随机数序列。
        self.temporal = nn.Conv2d(1, 8, (1, kernel), padding="same", bias=False)
        self.features[0] = self.temporal
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eps, layer.momentum = 1e-3, 0.01

    def forward(self, x):
        return self.classifier(self.features(x.unsqueeze(1)))

    @torch.no_grad()
    def constrain(self):
        for layer, limit in ((self.spatial, 1.0), (self.classifier, 0.25)):
            weight = layer.weight
            norms = weight.flatten(1).norm(dim=1).clamp_min(1e-8)
            scale = (limit / norms).clamp_max(1)
            weight.mul_(scale.reshape(-1, *([1] * (weight.ndim - 1))))


def build(channels, times, params):
    return EEGNet(channels, times, params["kernel"])
