"""FBCSP 的 9 项变体。滤波器和 SVM 直接调用主模型，保留原有特征顺序。"""
import numpy as np
from scipy.linalg import eigh
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from models.core_fbcsp_svm import model as ref
from .protocol import CONDITIONS


def unnormalized_csp(cov, y, k):
    """取消单试次迹归一化；收缩目标与各类经验协方差的平均方差同量纲。"""
    d = cov.shape[-1]
    means = []
    for label in (0, 1):
        g = cov[y == label].mean(0)
        means.append(.9 * g + .1 * (np.trace(g) / d) * np.eye(d))
    a, b = means
    values, vectors = eigh(b, a + b)
    order = [j for i in range(d // 2) for j in (d - 1 - i, i)]
    w = vectors[:, order].T
    w *= np.sign(w[np.arange(d), np.argmax(np.abs(w), axis=1)])[:, None]
    return dict(filters=w[:k].copy(), patterns=np.linalg.inv(w).T[:k].copy(),
                eigenvalues=values[order][:k].copy())


def setup(params, condition):
    if condition not in CONDITIONS["fbcsp_svm"]:
        raise ValueError("未知 FBCSP 对照")
    p = ref.options(params)
    p["use_csp"] = condition not in ("sensors", "wide_sensors", "random_space", "wide_random")
    if condition in ("wide", "wide_sensors", "wide_random"):
        # EDF 已做一次 4–40 Hz 连续滤波，不二次执行宽带滤波。
        p["components"] *= len(p["bands"])
        p["bands"] = [None]
    if condition in ("sensors", "wide_sensors"):
        p["components"] = 64
    if condition in ("random_space", "wide_random"):
        p["projection"] = "orthonormal"
    if condition == "no_shrink":
        p["shrinkage"] = 0.
    p["condition"] = condition
    return p


def filtered(x, band, p):
    return x.astype(np.float64, copy=False) if band is None else ref.bandpass(x, band, p["filter_order"])


def transform_variance(v, condition):
    return v if condition == "no_log" else np.log(np.maximum(v, 1e-12))


def covariance(x, band, p):
    if band is not None:
        return ref.epoch_covariances(x, band, p["filter_order"])
    cov = np.empty((len(x), x.shape[1], x.shape[1]), np.float64)
    for start in range(0, len(x), 64):
        raw = filtered(x[start:start+64], band, p)
        z = raw - raw.mean(-1, keepdims=True)
        cov[start:start+len(z)] = (z @ z.transpose(0, 2, 1)) / z.shape[-1]
    return cov


def block_features(x, band, basis, p):
    parts = []
    for start in range(0, len(x), 64):
        v = filtered(x[start:start+64], band, p)
        proj = basis["filters"] @ v if basis is not None else v
        parts.append(transform_variance(proj.var(axis=-1), p["condition"]))
    return np.vstack(parts)


def projectors(p, seed):
    """分频与宽带共用正交方向，避免同时改变投影数和方向。"""
    k = p["components"]
    if k * len(p["bands"]) > 64:
        raise ValueError("随机方向数不能超过电极数")
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((64, 64)))
    axes = np.ascontiguousarray((q * np.where(np.diag(r) < 0, -1., 1.)).T)
    return [dict(filters=axes[i*k:(i+1)*k].copy()) for i in range(len(p["bands"]))]


def fit(job, params, x, y):
    p = setup(params, job.condition)
    with threadpool_limits(limits=1, user_api="blas"):
        blocks = []
        bases = projectors(p, job.seed) if "projection" in p else [None] * len(p["bands"])
        for i, band in enumerate(p["bands"]):
            if p["use_csp"]:
                cov = covariance(x, band, p)
                if job.condition == "no_trace":
                    bases[i] = unnormalized_csp(cov, y, p["components"])
                else:
                    bases[i] = ref.csp(cov, y, p["shrinkage"], p["components"])
                w = bases[i]["filters"]
                blocks.append(transform_variance(((w @ cov) * w[None]).sum(axis=-1), job.condition))
                del cov
            else:
                blocks.append(block_features(x, band, bases[i], p))
        clf = ref.make_svc(p)
        if job.condition == "no_scale":
            clf = make_pipeline(clf[-1])
        clf.fit(np.hstack(blocks), y)
    if clf[-1].fit_status_:
        raise ValueError("SVM 未收敛")
    return dict(options=p, bases=bases, classifier=clf)


def feature_matrix(state, x):
    p = state["options"]
    with threadpool_limits(limits=1, user_api="blas"):
        return np.hstack([block_features(x, b, w, p)
                          for b, w in zip(p["bands"], state["bases"], strict=True)])


def predict(state, x):
    scores = state["classifier"].decision_function(feature_matrix(state, x))
    return (scores >= 0).astype(int), scores
