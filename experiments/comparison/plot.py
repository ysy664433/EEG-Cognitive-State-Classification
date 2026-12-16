import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import results, finish


def main():
    cfg, out, rows = results(__file__)
    x = np.arange(len(rows))
    width = .82 / len(cfg["metrics"])
    plt.figure(figsize=(11, 5))
    for i, key in enumerate(cfg["metrics"]):
        plt.bar(x + (i - (len(cfg["metrics"]) - 1) / 2) * width,
                [float(row[key]) for row in rows], width, label=key)
    plt.xticks(x, [row["model"] for row in rows])
    plt.ylim(0, 1.1)
    plt.legend(ncol=4)
    finish(out, "Held-out classification", "Score")


if __name__ == "__main__":
    main()
