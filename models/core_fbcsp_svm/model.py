"""在每个子频带内学习 CSP，用标准化后的对数方差训练 SVM。"""
import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


BANKS = {
    "standard": [(4, 8), (8, 13), (13, 30), (30, 40)],
    "equal4": [(lo, lo + 4) for lo in range(4, 40, 4)],
    "motor": [(8, 13), (13, 20), (20, 30)],
}


def options(params):
    return dict(bands=BANKS[params["bank"]], filter_order=4, shrinkage=0.1,
                components=params["components"], kernel=params["kernel"],
                C=params["C"], gamma="scale", class_weight="balanced")


def bandpass(x, band, order):
    sos = butter(order, band, btype="bandpass", fs=160, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def epoch_covariances(x, band, order):
    cov = np.empty((len(x), x.shape[1], x.shape[1]), dtype=np.float64)
    for i in range(0, len(x), 64):
        v = bandpass(x[i:i + 64], band, order)
        z = v - v.mean(-1, keepdims=True)
        cov[i:i + len(v)] = (z @ z.transpose(0, 2, 1)) / z.shape[-1]
    return cov


def csp(cov, y, shrinkage, components):
    """按右手和左手的判别方向交替取列，较小的候选可直接取前几列。"""
    d = cov.shape[1]
    if not (0 < components <= d and components % 2 == 0):
        raise ValueError("CSP 需要成对的空间分量，数量不能超过通道数")
    traces = np.trace(cov, axis1=1, axis2=2)
    if set(np.unique(y)) != {0, 1} or not np.all(traces > 1e-12):
        raise ValueError("CSP 需要两类训练样本，各试次能量必须大于零")
    unit = cov / traces[:, None, None]
    a, b = [(1 - shrinkage) * unit[y == c].mean(0) + shrinkage * np.eye(d) / d
            for c in (0, 1)]
    values, vectors = eigh(b, a + b)
    order = [i for j in range(d // 2) for i in (d - 1 - j, j)]
    if d % 2:
        order.append(d // 2)
    w = vectors[:, order].T
    w *= np.sign(w[np.arange(d), np.argmax(np.abs(w), axis=1)])[:, None]
    return dict(filters=w[:components].copy(), patterns=np.linalg.inv(w).T[:components].copy(),
                eigenvalues=values[order][:components].copy())


def log_variance(cov, w):
    # 取 W cov W^T 的对角线，等于每个空间投影的时间方差。
    return np.log(np.maximum(((w @ cov) * w[None]).sum(-1), 1e-12))


def make_svc(params):
    return make_pipeline(StandardScaler(),
                         SVC(C=params["C"], kernel=params["kernel"], gamma=params["gamma"],
                             class_weight=params["class_weight"], cache_size=384))


def validation_predictions(x, y, vx, candidates):
    """一个内折只计算一次各频带的特征。每个候选仍独立拟合标准化和 SVM。"""
    cache = {}
    count = max(c["components"] for c in candidates)
    with threadpool_limits(limits=1, user_api="blas"):
        for candidate in candidates:
            p = options(candidate)
            for band in p["bands"]:
                if band not in cache:
                    train = epoch_covariances(x, band, p["filter_order"])
                    w = csp(train, y, p["shrinkage"], count)["filters"]
                    val = epoch_covariances(vx, band, p["filter_order"])
                    cache[band] = log_variance(train, w), log_variance(val, w)
                    del train, val
            xt, xv = [np.hstack([cache[b][i][:, :p["components"]] for b in p["bands"]])
                      for i in (0, 1)]
            clf = make_svc(p).fit(xt, y)
            yield (clf.decision_function(xv) >= 0).astype(np.int64)


class FilterBankSVM:
    def __init__(self, params):
        self.params = params

    def fit(self, x, y):
        p = self.params
        self.bases = []
        blocks = []
        with threadpool_limits(limits=1, user_api="blas"):
            for band in p["bands"]:
                cov = epoch_covariances(x, band, p["filter_order"])
                basis = csp(cov, y, p["shrinkage"], p["components"])
                self.bases.append(basis)
                blocks.append(log_variance(cov, basis["filters"]))
            self.classifier = make_svc(p).fit(np.hstack(blocks), y)
        return self

    def features(self, x):
        blocks = []
        for band, basis in zip(self.params["bands"], self.bases, strict=True):
            parts = []
            for i in range(0, len(x), 64):
                v = bandpass(x[i:i + 64], band, self.params["filter_order"])
                projection = basis["filters"] @ v
                parts.append(np.log(np.maximum(projection.var(axis=-1), 1e-12)))
            blocks.append(np.vstack(parts))
        return np.hstack(blocks)

    def decision_function(self, x):
        return self.classifier.decision_function(self.features(x))

    def predict(self, x):
        return (self.decision_function(x) >= 0).astype(np.int64)


def build(params, seed):
    # 未启用 SVC 概率估计，保留与其他模型相同的调用签名。
    return FilterBankSVM(options(params))
