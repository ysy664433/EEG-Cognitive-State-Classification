from torch import nn


def cnn_frontend(channels):
    return nn.Sequential(
        nn.Conv1d(channels, 32, 15, padding=7, bias=False),
        nn.BatchNorm1d(32), nn.ELU(), nn.AvgPool1d(4), nn.Dropout(0.25),
        nn.Conv1d(32, 64, 7, padding=3, bias=False),
        nn.BatchNorm1d(64), nn.ELU(), nn.AvgPool1d(4), nn.Dropout(0.25))


class CNN(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.features = cnn_frontend(channels)
        self.classifier = nn.Linear(64, 2)

    def forward(self, x):
        return self.classifier(self.features(x).mean(dim=-1))


def build(channels, times, params):
    return CNN(channels)
