import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt

from experiments.common import finish, results


def main():
    cfg, out, rows = results(__file__)
    names = cfg["models"]
    values = [[float(r["ba"]) for r in rows if r["model"] == name] for name in names]
    plt.figure(figsize=(11, 5))
    plt.boxplot(values)
    plt.xticks(range(1, len(names) + 1), names)
    plt.axhline(.5, ls="--", color="gray")
    plt.ylim(0, 1.03)
    finish(out, "Performance across unseen subjects", "Subject balanced accuracy")


if __name__ == "__main__":
    main()
