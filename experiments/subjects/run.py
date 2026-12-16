import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from experiments.common import predictions, save, setup


def main():
    cfg, out = setup(__file__)
    rows = []
    for name in cfg["models"]:
        with predictions(cfg, name) as data:
            ids, y, pred = data["subjects"], data["y"], data["pred"]
        for subject in np.unique(ids):
            mask = ids == subject
            ba = balanced_accuracy_score(y[mask], pred[mask])
            rows.append(dict(model=name, subject=subject, ba=ba, trials=mask.sum()))
    save(out, rows)


if __name__ == "__main__":
    main()
