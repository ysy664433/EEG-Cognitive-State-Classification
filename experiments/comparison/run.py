import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json

from experiments.common import setup, save
from models.api import folder


def main():
    cfg, out = setup(__file__)
    rows = []
    for name in cfg["models"]:
        path = folder(name, cfg["fold"], cfg["seed"], "outputs")
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        rows.append({"model": name, **{k: metrics[k] for k in cfg["metrics"]}})
    save(out, rows)


if __name__ == "__main__":
    main()
