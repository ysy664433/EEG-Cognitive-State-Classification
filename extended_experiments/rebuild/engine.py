"""Fit on explicit training arrays. Each call starts from a fresh estimator."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from time import perf_counter
import warnings

import joblib
import numpy as np
import torch
from torch import nn

from experiments.models import fit_channel_scaler, NEURAL
from experiments.run import seed_all
from experiments.study_models import classical, neural, SEARCH
from rebuild.contexts import BASE, CONTEXT
from rebuild.plan import BATCH, CHANNELS, WINDOWS, CONTROL, THREADS, DECAY, SEEDS
from rebuild.replay import OUT, REPLAY, read, check, digest, save

POWER = ("band_svm", "random_forest", "knn")


class Epochs:
    """Load only requested subjects, check their IDs against the regenerated EDF audit."""
    def __init__(self):
        self.audit = read(REPLAY / "reports/data_audit.json")
        self.context = {s["subject"]: s["sha256"] for s in read(OUT / "context_audit.json")["subjects"]}
        self.channels = self.audit["channels"]
        self.cache = {}
        self.context_verified = set()

    def person(self, name):
        if name not in self.cache:
            src = BASE / f"{name}.npz"
            check(digest(src) == self.audit["cache_hashes"][src.name], f"Changed baseline {name}")
            with np.load(src, allow_pickle=False) as raw:
                check(raw["channels"].tolist() == self.channels and int(raw["fs"]) == 160, name)
                check(np.all(raw["subjects"] == name), name)
                self.cache[name] = {k: raw[k] for k in ("X", "features", "subjects", "trial_ids", "runs", "y")}
        return self.cache[name]

    def window(self, name, variant):
        src = CONTEXT / f"{name}.npz"
        if name not in self.context_verified:
            check(digest(src) == self.context[name], f"Changed context {name}")
            self.context_verified.add(name)
        with np.load(src, allow_pickle=False) as raw:
            check(np.array_equal(raw["trial_ids"], self.person(name)["trial_ids"]), name)
            if variant in WINDOWS:
                start, end = WINDOWS[variant]
                return raw["continuous"][:, :, start * 160:end * 160].copy()
            return raw[variant]

    def load(self, people, variant="base", *, power=False):
        check(len(people) == len(set(people)) > 0, "Missing or repeated subject")
        data = [self.person(s) for s in people]
        batch = {key: np.concatenate([row[key] for row in data])
                 for key in ("subjects", "trial_ids", "runs", "y")}
        check(len(set(batch["trial_ids"])) == len(batch["y"]), "Repeated trial")
        batch["channels"] = self.channels
        if power:
            x = np.concatenate([d["features"] for d in data])
            if variant.startswith("omit"):
                x = np.delete(x.reshape(-1, 64, 4), int(variant[-1]), axis=2).reshape(len(x), -1)
            else:
                check(variant == "base", variant)
        elif variant in WINDOWS or variant in CONTROL:
            x = np.concatenate([self.window(s, variant) for s in people])
        elif variant in CHANNELS:
            batch["channels"] = CHANNELS[variant]
            take = [self.channels.index(c) for c in batch["channels"]]
            x = np.concatenate([d["X"][:, take, :] for d in data])
        else:
            check(variant in ("base", "shuffle"), variant)
            x = np.concatenate([d["X"] for d in data])
        batch["X"] = np.ascontiguousarray(x)
        return batch


def shuffled(train, seed):
    rng = np.random.default_rng(seed + 7393)
    y = train["y"].copy()
    for person in np.unique(train["subjects"]):
        for run in (4, 8, 12):
            subset = (train["subjects"] == person) & (train["runs"] == run)
            y[subset] = rng.permutation(y[subset])
    check(not np.array_equal(y, train["y"]), "Labels were not shuffled")
    return {**train, "y": y}


def perturb(batch, kind, draw, fold):
    rng = np.random.default_rng(draw * 100 + fold)
    x = batch["X"].copy()
    if kind in ("noise10", "noise20"):
        z = rng.standard_normal(x.shape, dtype=np.float32)
        rms = lambda t: np.sqrt(np.mean(t * t, axis=-1, keepdims=True))
        x += z * (rms(x) / (np.maximum(rms(z), 1e-12) * 10**(int(kind[5:]) / 20)))
    elif kind in ("drop1", "drop4"):
        channels = np.argsort(rng.random(x.shape[:2]), axis=1)[:, :int(kind[4:])]
        x[np.arange(len(x))[:, None], channels, :] = 0.
    else:
        raise KeyError(kind)
    return {**batch, "X": x}


def ba_weights(y, subjects):
    unique, inv = np.unique(subjects, return_inverse=True)
    idx = 2 * inv + y
    counts = np.bincount(idx, minlength=2 * len(unique))
    check(counts.min() > 0, "Each validation subject needs both labels")
    return 1. / (len(counts) * counts[idx])


def classification_summary(y, subjects, pred):
    hit = (pred == y)
    return {"accuracy": float(np.mean(hit)), "ba": float(np.dot(hit, ba_weights(y, subjects)))}


def validation_curve(y, subjects, scores):
    check(np.isfinite(scores).all(), "Nonfinite predictions")
    hit = (scores >= .5) == y[None, :]
    p = np.clip(scores.astype(float), 1e-7, 1 - 1e-7)
    loss = -(np.log(p) * y + np.log1p(-p) * (1 - y)).mean(axis=1)
    return {"val_ba": hit @ ba_weights(y, subjects),
            "val_accuracy": hit.mean(axis=1), "val_loss": loss}


@torch.no_grad()
def infer(net, x):
    net.eval()
    return torch.cat([net(batch).softmax(dim=1)[:, 1] for batch in x.split(BATCH)]).cpu().numpy()


def standardize(features, mean, std):
    return torch.as_tensor(np.ascontiguousarray((features - mean) / std), device="cuda")


def train_neural(name, params, seed, train, epochs, folder, validation=None):
    """Inner fit records every validation prediction. Outer refits see training data only."""
    if validation is not None:
        check(set(train["subjects"]).isdisjoint(validation["subjects"]), "Inner leakage")
    seed_all(seed, THREADS)
    started = perf_counter()
    mean, std = fit_channel_scaler(train["X"])
    x = standardize(train["X"], mean, std)
    y = torch.as_tensor(train["y"], device="cuda")
    model = neural(name, x.shape[1], x.shape[2], params).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=DECAY)
    counts = np.bincount(train["y"], minlength=2)
    weight = torch.as_tensor(len(y) / (2 * counts), dtype=torch.float32, device="cuda")
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    order = torch.Generator().manual_seed(seed)
    if validation is not None:
        val_x = standardize(validation["X"], mean, std)
    history, scores = [], []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_total = torch.zeros((), device="cuda")
        correct = torch.zeros((), dtype=torch.long, device="cuda")
        for indices in torch.randperm(len(x), generator=order).cuda().split(BATCH):
            targets = y[indices]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indices])
            loss = loss_fn(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            if hasattr(model, "constrain"):
                model.constrain()
            loss_total += loss.detach() * len(indices)
            correct += (logits.detach().argmax(dim=1) == targets).sum()
        if validation is not None:
            scores.append(infer(model, val_x))
        value = float(loss_total) / len(x)
        check(np.isfinite(value), "Nonfinite training loss")
        history.append({"epoch": epoch, "train_loss": value, "train_accuracy": int(correct) / len(x)})
        if epoch % 25 == 0 or epoch == epochs:
            print(f"  {name} {seed} epoch {epoch}/{epochs} loss={value:.4f}", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    if validation is not None:
        matrix = np.stack(scores)
        curves = validation_curve(validation["y"], validation["subjects"], matrix)
        for i, item in enumerate(history):
            item.update({key: float(values[i]) for key, values in curves.items()})
        np.savez_compressed(folder / "validation.npz", scores=matrix, trial_ids=validation["trial_ids"])
    else:
        torch.save(model.state_dict(), folder / "weights.pt")
        np.savez(folder / "scaler.npz", mean=mean, std=std, channels=np.asarray(train["channels"]))
    save(folder / "history.json", history)
    return {"seconds": perf_counter() - started, "parameters": sum(p.numel() for p in model.parameters()),
            "warnings": [], "epochs": epochs}


def classical_input(data):
    x = data["X"]
    return x if x.ndim == 2 else x.astype(np.float64)


def classify(fitted, x):
    pred = fitted.predict(x)
    score = fitted.decision_function(x) if hasattr(fitted, "decision_function") else fitted.predict_proba(x)[:, 1]
    return np.asarray(score), np.asarray(pred, dtype=np.int64)


def inner_classical(name, train, val, folder):
    """Fit preprocessing once per distinct training transform, never to validation data."""
    check(set(train["subjects"]).isdisjoint(val["subjects"]), "Inner leakage")
    started = perf_counter()
    tx, vx = classical_input(train), classical_input(val)
    cached, records, predictions, scores = {}, [], [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for params in SEARCH[name]:
            predictor = classical(name, params, SEEDS[0])
            if name == "random_forest":
                a, b = tx, vx
                head = predictor
            else:
                # Only CSP changes the preprocessing across its registered candidates.
                key = params.get("components", 0)
                if key not in cached:
                    transform = predictor[:-1]
                    cached[key] = (transform.fit_transform(tx, train["y"]), transform.transform(vx))
                a, b = cached[key]
                head = predictor[-1]
            head.fit(a, train["y"])
            score, pred = classify(head, b)
            records.append(classification_summary(val["y"], val["subjects"], pred))
            predictions.append(pred)
            scores.append(score)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "validation.npz", scores=np.stack(scores), labels=np.stack(predictions),
                        trial_ids=val["trial_ids"])
    return {"seconds": perf_counter() - started, "candidates": records,
            "warnings": sorted(set(str(w.message) for w in caught))}


def train_full(name, spec, seed, train, folder):
    if name in NEURAL:
        return train_neural(name, spec["params"], seed, train, spec["epochs"], folder)
    started = perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = classical(name, spec["params"], seed)
        fitted.fit(classical_input(train), train["y"])
    joblib.dump(fitted, folder / "pipeline.joblib")
    return {"seconds": perf_counter() - started, "parameters": None, "epochs": None,
            "warnings": sorted(set(str(w.message) for w in caught))}


def predict(name, spec, folder, data):
    """Load a locally trained model after checking its saved file digests."""
    meta = read(folder / "fit.json")
    check(meta["identity"]["name"] == name and meta["identity"]["spec"] == spec, "Wrong checkpoint")
    check(set(data["subjects"]).isdisjoint(meta["identity"]["subjects"]), "Refit/evaluation overlap")
    check(list(data["X"].shape[1:]) == meta["shape"] and meta["channels"] == data["channels"], "Input changed")
    for filename, sha in meta["files"].items():
        check(digest(folder / filename) == sha, f"Changed {filename}")
    if name not in NEURAL:
        return classify(joblib.load(folder / "pipeline.joblib"), classical_input(data))
    with np.load(folder / "scaler.npz", allow_pickle=False) as scaler:
        check(scaler["channels"].tolist() == data["channels"], "Electrode order changed")
        x = standardize(data["X"], scaler["mean"], scaler["std"])
    net = neural(name, x.shape[1], x.shape[2], spec["params"]).cuda()
    net.load_state_dict(torch.load(folder / "weights.pt", weights_only=True, map_location="cuda"))
    score = infer(net, x)
    return score, (score >= .5).astype(np.int64)
