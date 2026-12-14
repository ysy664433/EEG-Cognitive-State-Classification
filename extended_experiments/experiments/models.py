"""Five classical pipelines and five PyTorch networks with explicit inputs.

EEGNet/Shallow are local architecture implementations adapted to 160 Hz/480
samples, not claims of exact reproduction of a published experiment.
"""
import numpy as np
import torch
from torch import nn

CLASSICAL = ("band_svm", "random_forest", "knn", "csp_svm", "ts_lr")
NEURAL = ("cnn", "eegnet", "shallow", "lstm", "cnn_lstm")
ALL_MODELS = CLASSICAL + NEURAL


def classical_model(name, seed):
    from mne.decoding import CSP
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    svc = SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced")
    if name == "band_svm":
        return make_pipeline(StandardScaler(), svc)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                      class_weight="balanced", random_state=seed, n_jobs=4)
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=4))
    if name == "csp_svm":
        return make_pipeline(CSP(n_components=4, reg=0.1, log=True, norm_trace=False), StandardScaler(), svc)
    if name == "ts_lr":
        return make_pipeline(Covariances(estimator="oas"), TangentSpace(metric="riemann", tsupdate=False),
                             StandardScaler(), LogisticRegression(C=1.0, max_iter=2000,
                                                                   class_weight="balanced", random_state=seed))
    raise ValueError(name)


class Square(nn.Module):
    def forward(self, x):
        return x.square()


class SafeLog(nn.Module):
    def forward(self, x):
        return x.clamp_min(1e-6).log()


class EEGNet(nn.Module):
    def __init__(self, channels=64, times=480):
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

    def forward(self, x):
        return self.classifier(self.features(x.unsqueeze(1)))

    @torch.no_grad()
    def constrain(self):
        for layer, limit in ((self.spatial, 1.0), (self.classifier, 0.25)):
            weight = layer.weight
            norms = weight.flatten(1).norm(dim=1).clamp_min(1e-8)
            scale = (limit / norms).clamp_max(1)
            weight.mul_(scale.reshape(-1, *([1] * (weight.ndim - 1))))


class ShallowFBCSPNet(nn.Module):
    def __init__(self, channels=64, times=480):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 40, (1, 16)), nn.Conv2d(40, 40, (channels, 1), bias=False),
            nn.BatchNorm2d(40), Square(), nn.AvgPool2d((1, 48), (1, 10)),
            SafeLog(), nn.Dropout(0.5), nn.Flatten())
        pooled = (times - 16 + 1 - 48) // 10 + 1
        self.classifier = nn.Linear(40 * pooled, 2)

    def forward(self, x):
        return self.classifier(self.features(x.unsqueeze(1)))


def cnn_frontend(channels):
    return nn.Sequential(nn.Conv1d(channels, 32, 15, padding=7, bias=False),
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


class LSTM(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.sequence = nn.LSTM(channels, 32, num_layers=1, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(32, 2))

    def forward(self, x):
        sequence, _ = self.sequence(x.transpose(1, 2).contiguous())
        return self.classifier(sequence[:, -1])


class CNNLSTM(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.features = cnn_frontend(channels)
        self.sequence = nn.LSTM(64, 32, num_layers=1, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(32, 2))

    def forward(self, x):
        features = self.features(x).transpose(1, 2).contiguous()
        sequence, _ = self.sequence(features)
        return self.classifier(sequence[:, -1])


def neural_model(name, channels=64, times=480):
    factories = {"eegnet": lambda: EEGNet(channels, times),
                 "shallow": lambda: ShallowFBCSPNet(channels, times),
                 "cnn": lambda: CNN(channels), "lstm": lambda: LSTM(channels),
                 "cnn_lstm": lambda: CNNLSTM(channels)}
    return factories[name]()


def fit_channel_scaler(x):
    # Per-channel statistics fitted across TRAIN trials/time only.
    mean = x.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)[None, :, None]
    std = x.std(axis=(0, 2), dtype=np.float64).astype(np.float32)[None, :, None]
    return mean, np.maximum(std, 1e-6)
