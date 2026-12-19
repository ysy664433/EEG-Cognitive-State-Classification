"""各模型共用的内层选参、外层训练、测试和预测接口。"""
import json
import os
import random
from importlib import import_module
from itertools import product
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

from data.preprocess import bandpower_features
from data.split import INPUT_DIR, OUTPUT_FILE, load_subjects

import yaml

POWER = ("band_svm", "random_forest", "knn")
NEURAL = ("cnn", "eegnet", "shallow", "lstm", "cnn_lstm")
CORE_MODELS = ("fbcsp_svm", "shallow", "eegnet")
ALL_MODELS = POWER + ("fbcsp_svm", "ts_lr") + NEURAL

ROOT = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (113, 227, 349)
EPOCHS = 100
BATCH = 64
THREADS = 4
DECAY = 1e-4


def seeds(name):
    return SEEDS if name in NEURAL or name == "random_forest" else SEEDS[:1]


def seed_all(seed, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def fit_channel_scaler(x):
    # Per-channel statistics fitted across TRAIN trials/time only.
    mean = x.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)[None, :, None]
    std = x.std(axis=(0, 2), dtype=np.float64).astype(np.float32)[None, :, None]
    return mean, np.maximum(std, 1e-6)


def ba_weights(y, subjects):
    unique, inv = np.unique(subjects, return_inverse=True)
    idx = 2 * inv + y
    counts = np.bincount(idx, minlength=2 * len(unique))
    return 1. / (len(counts) * counts[idx])


def classification_summary(y, subjects, pred):
    hit = (pred == y)
    return {"accuracy": float(np.mean(hit)), "ba": float(np.dot(hit, ba_weights(y, subjects)))}


def validation_curve(y, subjects, scores):
    hit = (scores >= .5) == y[None, :]
    p = np.clip(scores.astype(float), 1e-7, 1 - 1e-7)
    loss = -(np.log(p) * y + np.log1p(-p) * (1 - y)).mean(axis=1)
    return {"val_ba": hit @ ba_weights(y, subjects),
            "val_accuracy": hit.mean(axis=1), "val_loss": loss}


@torch.no_grad()
def infer(net, x):
    net.eval()
    return torch.cat([net(batch).softmax(dim=1)[:, 1] for batch in x.split(BATCH)]).cpu().numpy()


def classify(fitted, x):
    pred = fitted.predict(x)
    score = fitted.decision_function(x) if hasattr(fitted, "decision_function") else fitted.predict_proba(x)[:, 1]
    return np.asarray(score), np.asarray(pred, dtype=np.int64)


def folds():
    return {s["key"]: s for s in json.loads(OUTPUT_FILE.read_text(encoding="utf-8"))}


def model_dir(name):
    """主模型的文件夹用 core_ 标记，命令和实验配置仍用简短名称。"""
    if name not in ALL_MODELS:
        raise ValueError(f"未知模型 {name}，可用名称为 {', '.join(ALL_MODELS)}")
    return f"core_{name}" if name in CORE_MODELS else name


def folder(name, key, seed, kind="weights"):
    return ROOT / model_dir(name) / kind / key / f"s{seed}"


def candidates_for(name):
    grid = yaml.safe_load((ROOT / model_dir(name) / "config.yaml").read_text(encoding="utf-8"))
    return [dict(zip(grid, values)) for values in product(*grid.values())]


def classical(name, params, seed):
    return import_module(f"{__package__}.{model_dir(name)}.model").build(params, seed)


def neural(name, channels, times, params):
    # Shallow 和 EEGNet 保留 Braindecode 自身的参数初始化。
    return import_module(f"{__package__}.{model_dir(name)}.model").build(channels, times, params)


def inputs(name, data):
    if name in POWER:
        return data["features"] if "features" in data else bandpower_features(data["X"])
    dtype = np.float32 if name in NEURAL or name == "fbcsp_svm" else np.float64
    return data["X"].astype(dtype, copy=False)


def tensor(x, mean, std):
    return torch.as_tensor((x - mean) / std, device=DEVICE)


def fit_net(name, params, seed, x, y, epochs, val=None):
    seed_all(seed, THREADS)
    mean, std = fit_channel_scaler(x)
    x = tensor(x, mean, std)
    if val is not None:
        vx = tensor(val["X"], mean, std)
    net = neural(name, *x.shape[1:], params).to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=DECAY)
    targets = torch.as_tensor(y, dtype=torch.long, device=DEVICE)
    if name in CORE_MODELS:
        # 在训练设备上按 float32 计算类别权重。
        weights = len(y) / (2 * torch.bincount(targets, minlength=2).float())
    else:
        weights = torch.tensor(len(y) / (2 * np.bincount(y)), dtype=torch.float32, device=DEVICE)
    loss = torch.nn.CrossEntropyLoss(weight=weights)
    rng = torch.Generator().manual_seed(seed)
    scores = []
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(y), generator=rng).to(DEVICE).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss(net(x[idx]), targets[idx]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            optimizer.step()
            if hasattr(net, "constrain"):
                net.constrain()
        if val is not None:
            scores.append(infer(net, vx))
    if val is not None:
        curve = validation_curve(val["y"], val["subjects"], np.stack(scores))
        return curve["val_ba"], curve["val_loss"]
    return dict(weights=net.cpu().state_dict(), mean=torch.from_numpy(mean),
                std=torch.from_numpy(std), shape=list(x.shape[1:]))


def select(name, split, epochs):
    """每个候选按验证被试人数汇总 BA，神经网络同时选择轮次。"""
    candidates = candidates_for(name)
    curves, sizes, counts = [], [], []
    for part in split["inner"]:
        train_data, val = load_subjects(part["train"]), load_subjects(part["val"])
        x, y = inputs(name, train_data), train_data["y"]
        if name not in NEURAL:
            vx = inputs(name, val)
        sizes.append(len(part["val"]))
        counts.append(len(val["y"]))
        if name == "fbcsp_svm":
            from .core_fbcsp_svm.model import validation_predictions
            # 同一内折的候选复用仅从该折训练集拟合的 CSP，避免重复滤波。
            preds = validation_predictions(x, y, vx, candidates)
            curves.append([([classification_summary(val["y"], val["subjects"], p)["ba"]], [0.])
                           for p in preds])
            continue
        rows = []
        for params in candidates:
            if name in NEURAL:
                rows.append(fit_net(name, params, SEEDS[0], x, y, epochs, val))
            else:
                model = classical(name, params, SEEDS[0]).fit(x, y)
                ba = classification_summary(val["y"], val["subjects"], model.predict(vx))["ba"]
                rows.append(([ba], [0.]))
        curves.append(rows)
    curves = np.asarray(curves)
    ba = np.average(curves[:, :, 0], axis=0, weights=sizes)
    loss = np.average(curves[:, :, 1], axis=0, weights=counts)
    i, j = min(np.ndindex(ba.shape), key=lambda p: (-round(ba[p], 12), loss[p], p[1], p[0]))
    return dict(params=candidates[i], epochs=j + 1 if name in NEURAL else None,
                val_ba=float(ba[i, j]))


def train(name, key="r1f1", seed=113, epochs=EPOCHS):
    split = folds()[key]
    spec = select(name, split, epochs)
    data = load_subjects(split["pool"])
    x, y = inputs(name, data), data["y"]
    meta = dict(**spec, pool=split["pool"], outer=split["outer"],
                channels=data["channels"].tolist(), classes=data["class_names"].tolist())
    for s in seeds(name) if seed is None else [seed]:
        path = folder(name, key, s)
        path.mkdir(parents=True, exist_ok=True)
        if name in NEURAL:
            state = fit_net(name, spec["params"], s, x, y, spec["epochs"])
            torch.save((meta, state), path / "model.pt")
        else:
            model = classical(name, spec["params"], s).fit(x, y)
            joblib.dump((meta, model), path / "model.joblib")
    return spec


def _load(name, path):
    filename = "model.pt" if name in NEURAL else "model.joblib"
    # runs 下的同名手写网络与 Braindecode 网络结构不同，权重不能混用。
    if name not in CORE_MODELS and not (path / filename).exists():
        path = ROOT / "runs" / name / path.parent.name / path.name
    if name in CORE_MODELS and not (path / filename).is_file():
        expected = (path / filename).relative_to(ROOT.parent)
        raise FileNotFoundError(f"缺少主模型权重 {expected}，请解压配套权重或先训练对应折和种子。")
    if name in NEURAL:
        return torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    return joblib.load(path / "model.joblib")


def _predict(name, data, meta, model):
    channels = list(data.get("channels", meta["channels"]))
    if channels != meta["channels"]:
        order = [channels.index(c) for c in meta["channels"]]
        data = {"X": data["X"][:, order, :]}
    x = inputs(name, data)
    if name == "fbcsp_svm":
        # 只做一次子频带滤波，标签和连续得分来自同一组决策值。
        scores = model.decision_function(x)
        return (scores >= 0).astype(np.int64), scores
    if name not in NEURAL:
        scores, labels = classify(model, x)
        return labels, scores
    net = neural(name, *model["shape"], meta["params"])
    net.load_state_dict(model["weights"])
    scores = infer(net.to(DEVICE), tensor(x, model["mean"].numpy(), model["std"].numpy()))
    return (scores >= .5).astype(int), scores


def predict(name, x, key="r1f1", seed=113, channels=None):
    """支持被试编号、NPZ 路径、单条或批量预处理 EEG。"""
    if isinstance(x, (str, Path)):
        path = Path(x)
        with np.load(path if path.suffix else INPUT_DIR / f"{x}.npz") as data:
            x, channels = data["X"], data.get("channels", channels)
    x = np.asarray(x, dtype=np.float32)
    data = {"X": x[None] if x.ndim == 2 else x}
    if channels is not None:
        data["channels"] = channels
    return _predict(name, data, *_load(name, folder(name, key, seed)))


def test(name, key="r1f1", seed=113):
    meta, model = _load(name, folder(name, key, seed))
    path = folder(name, key, seed, "outputs")
    path.mkdir(parents=True, exist_ok=True)
    data = load_subjects(meta["outer"])
    pred, score = _predict(name, data, meta, model)
    y, ids = data["y"], data["subjects"]
    metrics = classification_summary(y, ids, pred)
    metrics.update(macro_f1=float(f1_score(y, pred, average="macro")),
                   auc=float(roc_auc_score(y, score)))
    np.savez_compressed(path / "predictions.npz", y=y, pred=pred, score=score,
                        subjects=ids, runs=data["runs"])
    (path / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
