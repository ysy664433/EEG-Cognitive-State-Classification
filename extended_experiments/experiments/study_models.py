"""Versioned study models; pilot definitions remain unchanged."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.models import EEGNet, ShallowFBCSPNet, CNN, LSTM, CNNLSTM


class FusedShallow(ShallowFBCSPNet):
    """Exactly compose the two linear convolutions, preserving parameters."""
    def forward(self, x):
        temporal, spatial = self.features[0], self.features[1]
        kernel = torch.einsum("ofc,ft->oct", spatial.weight[..., 0], temporal.weight[:, 0, 0, :])
        bias = torch.einsum("ofc,f->o", spatial.weight[..., 0], temporal.bias)
        combined = F.conv1d(x, kernel, bias).unsqueeze(2)
        return self.classifier(self.features[2:](combined))


class ReadoutLSTM(LSTM):
    def __init__(self, channels, readout):
        super().__init__(channels)
        self.readout = readout

    def forward(self, x):
        sequence, _ = self.sequence(x.transpose(1, 2).contiguous())
        return self.classifier(sequence.mean(1) if self.readout == "mean" else sequence[:, -1])


class ReadoutCNNLSTM(CNNLSTM):
    def __init__(self, channels, readout):
        super().__init__(channels)
        self.readout = readout

    def forward(self, x):
        features = self.features(x).transpose(1, 2).contiguous()
        sequence, _ = self.sequence(features)
        return self.classifier(sequence.mean(1) if self.readout == "mean" else sequence[:, -1])


def neural(name, channels, times, params):
    if name == "eegnet":
        model = EEGNet(channels, times)
        kernel = params.get("kernel", 80)
        model.temporal = nn.Conv2d(1, 8, (1, kernel), padding="same", bias=False)
        model.features[0] = model.temporal
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                # Keras BN defaults: eps=.001 and old-stat momentum=.99.
                layer.eps = 1e-3
                layer.momentum = 0.01
    elif name == "shallow":
        model = FusedShallow(channels, times)
    elif name == "cnn":
        model = CNN(channels)
    elif name == "lstm":
        model = ReadoutLSTM(channels, params.get("readout", "last"))
    elif name == "cnn_lstm":
        model = ReadoutCNNLSTM(channels, params.get("readout", "last"))
    else:
        raise ValueError(name)
    if name in ("eegnet", "shallow"):
        for layer in model.modules():
            if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
    return model


def classical(name, params, seed):
    from mne.decoding import CSP
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                      max_depth=params["depth"], class_weight="balanced", n_jobs=4,
                                      random_state=seed)
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=params["k"],
                                                                    weights="distance", n_jobs=4))
    if name == "ts_lr":
        return make_pipeline(Covariances(estimator="oas"), TangentSpace(metric="riemann", tsupdate=False),
                             StandardScaler(), LogisticRegression(C=params["C"], max_iter=3000,
                                                                   class_weight="balanced", random_state=seed))
    svc = SVC(C=params["C"], gamma="scale", class_weight="balanced")
    if name == "band_svm":
        return make_pipeline(StandardScaler(), svc)
    if name == "csp_svm":
        return make_pipeline(CSP(n_components=params["components"], reg=0.1, log=True, norm_trace=False),
                             StandardScaler(), svc)
    raise ValueError(name)


SEARCH = {
    "band_svm": [{"C": c} for c in (0.1, 1.0, 10.0, 100.0)],
    "random_forest": [{"depth": None}, {"depth": 12}],
    "knn": [{"k": k} for k in (5, 15, 31)],
    "csp_svm": [{"C": c, "components": n} for c in (0.1, 1.0, 10.0) for n in (4, 8)],
    "ts_lr": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "cnn": [{"lr": lr} for lr in (0.001, 0.0003)],
    "eegnet": [{"lr": 0.001, "kernel": k} for k in (80, 40)],
    "shallow": [{"lr": lr} for lr in (0.001, 0.0003)],
    "lstm": [{"lr": 0.001, "readout": r} for r in ("last", "mean")],
    "cnn_lstm": [{"lr": 0.001, "readout": r} for r in ("last", "mean")],
}
