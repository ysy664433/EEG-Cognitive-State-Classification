import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from data.split import load_subjects
from experiments.common import save, setup
from models.api import _load, _predict, classification_summary, folder


def perturb(x, kind, value, rng):
    if kind == "noise":
        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True))
        noise = rng.standard_normal(x.shape, dtype=np.float32)
        scale = np.maximum(np.sqrt(np.mean(noise ** 2, axis=-1, keepdims=True)), 1e-12)
        return x + noise * (rms / (scale * 10 ** (value / 20)))
    z = x.copy()
    idx = rng.random(x.shape[:2]).argsort(axis=1)[:, :value]
    z[np.arange(len(x))[:, None], idx] = 0
    return z


def main():
    cfg, out = setup(__file__)
    cases = [("noise", v) for v in cfg["snr_db"]] + [("drop", v) for v in cfg["drop_channels"]]
    rows = []
    for name in cfg["models"]:
        meta, model = _load(name, folder(name, cfg["fold"], cfg["seed"]))
        data = load_subjects(meta["outer"])

        def evaluate(x):
            # 仅传入信号，确保频带特征从扰动后的信号重算。
            pred, _ = _predict(name, dict(X=x, channels=data["channels"]), meta, model)
            return classification_summary(data["y"], data["subjects"], pred)["ba"]

        baseline = evaluate(data["X"])
        rows.append(dict(model=name, condition="clean", ba=baseline, delta=0))
        for kind, value in cases:
            scores = []
            for i in range(cfg["repeats"]):
                rng = np.random.default_rng(cfg["seed"] + i)
                scores.append(evaluate(perturb(data["X"], kind, value, rng)))
            ba = float(np.mean(scores))
            rows.append(dict(model=name, condition=f"{kind}_{value}", ba=ba, delta=ba-baseline))
    save(out, rows)


if __name__ == "__main__":
    main()
