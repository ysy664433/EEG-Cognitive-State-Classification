"""共享配置、结果读写和绘图。"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from models.api import ALL_MODELS, CORE_MODELS, folder


def setup(file):
    root = Path(file).resolve().parent
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    if cfg["models"] == "all":
        cfg["models"] = ALL_MODELS
    elif cfg["models"] == "core":
        cfg["models"] = CORE_MODELS
    out = root / "outputs" / cfg["fold"] / f"s{cfg['seed']}"
    out.mkdir(parents=True, exist_ok=True)
    return cfg, out


def predictions(cfg, name):
    path = folder(name, cfg["fold"], cfg["seed"], "outputs")
    return np.load(path / "predictions.npz")


def save(out, rows):
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def results(file):
    cfg, out = setup(file)
    with (out / "results.csv").open(encoding="utf-8") as f:
        return cfg, out, list(csv.DictReader(f))


def finish(out, title, ylabel):
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(out / "plot.png", dpi=200)
    plt.close()


def grouped(file, title):
    cfg, out, rows = results(file)
    names = cfg["models"]
    conditions = list(dict.fromkeys(row["condition"] for row in rows))
    scores = {(row["model"], row["condition"]): float(row["ba"]) for row in rows}
    x = np.arange(len(names))
    width = 0.84 / len(conditions)
    plt.figure(figsize=(11, 5))
    for i, condition in enumerate(conditions):
        offset = (i - (len(conditions) - 1) / 2) * width
        plt.bar(x + offset, [scores[name, condition] for name in names], width, label=condition)
    plt.xticks(x, names)
    plt.ylim(0, 1.12)
    plt.legend(ncol=3, fontsize=8)
    finish(out, title, "Balanced accuracy")
