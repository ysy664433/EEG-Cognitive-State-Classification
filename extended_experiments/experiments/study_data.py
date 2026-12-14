"""Explicit subject partitions and memory-cached data, with test-set guards."""
import json
import numpy as np
from sklearn.model_selection import KFold, train_test_split
from experiments.data import ROOT, CACHE, MANIFEST, VERSION, write_json

FIELDS = ("X", "features", "y", "subjects", "runs", "trial_ids")


def folds(config):
    original = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dev = sorted(original["train"] + original["val"])
    result = []
    splitter = KFold(config["outer_folds"], shuffle=True, random_state=config["outer_seed"])
    for index, (available, outer) in enumerate(splitter.split(dev)):
        inner_train, inner_val = train_test_split(np.array(dev)[available].tolist(),
                                                  test_size=config["inner_validation_fraction"],
                                                  random_state=config["outer_seed"] + index)
        item = {"fold": index, "train": sorted(inner_train), "val": sorted(inner_val),
                "outer": sorted(np.array(dev)[outer].tolist())}
        groups = [set(item[k]) for k in ("train", "val", "outer")]
        assert all(not groups[i] & groups[j] for i in range(3) for j in range(i))
        assert set.union(*groups) == set(dev)
        assert not set.union(*groups) & set(original["test"])
        result.append(item)
    assert sorted(s for f in result for s in f["outer"]) == dev
    path = ROOT / "configs/study_folds.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        write_json(path, result)
    return result


class DataPool:
    def __init__(self):
        split = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.allowed = set(split["train"] + split["val"])
        self.data = {}
        self.channels = None

    def load(self, subjects, channels=None, drop_band=None):
        if not set(subjects) <= self.allowed:
            raise ValueError("Sealed test subjects are forbidden in this study loader")
        for subject in subjects:
            if subject not in self.data:
                with np.load(CACHE / f"{subject}.npz", allow_pickle=False) as raw:
                    if str(raw["preprocessing"]) != VERSION or int(raw["fs"]) != 160:
                        raise ValueError("Unexpected preprocessing")
                    if self.channels is None:
                        self.channels = raw["channels"].tolist()
                    assert self.channels == raw["channels"].tolist()
                    assert np.all(raw["subjects"] == subject)
                    self.data[subject] = {key: raw[key] for key in FIELDS}
        output = {key: np.concatenate([self.data[s][key] for s in subjects]) for key in FIELDS}
        output["channels"] = list(self.channels)
        if channels is not None:
            indices = [self.channels.index(c) for c in channels]
            output["X"] = output["X"][:, indices].copy()
            output["features"] = output["features"].reshape(-1, 64, 4)[:, indices].reshape(len(output["y"]), -1)
            output["channels"] = channels
        if drop_band is not None:
            c = len(output["channels"])
            output["features"] = np.delete(output["features"].reshape(-1, c, 4), drop_band, axis=2).reshape(len(output["y"]), -1)
        return output


MOTOR_CHANNELS = ["FC3", "FC1", "FCZ", "FC2", "FC4", "C3", "C1", "CZ", "C2", "C4",
                  "CP3", "CP1", "CPZ", "CP2", "CP4"]
