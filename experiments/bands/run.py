import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from data.split import load_subjects
from experiments.common import save, setup
from models.api import _load, classical, classification_summary, folder


def main():
    cfg, out = setup(__file__)
    rows = []
    for name in cfg["models"]:
        meta, _ = _load(name, folder(name, cfg["fold"], cfg["seed"]))
        train, test = load_subjects(meta["pool"]), load_subjects(meta["outer"])
        for band in [None, *cfg["bands"]]:
            labels = ["theta", "alpha", "beta", "low_gamma"]
            mask = np.ones(train["features"].shape[1], dtype=bool)
            if band is not None:
                mask[labels.index(band)::4] = False
            clf = classical(name, meta["params"], cfg["seed"])
            clf.fit(train["features"][:, mask], train["y"])
            pred = clf.predict(test["features"][:, mask])
            ba = classification_summary(test["y"], test["subjects"], pred)["ba"]
            if band is None:
                baseline = ba
            condition = "full" if band is None else f"omit_{band}"
            rows.append(dict(model=name, condition=condition, ba=ba, delta=ba-baseline))
    save(out, rows)


if __name__ == "__main__":
    main()
