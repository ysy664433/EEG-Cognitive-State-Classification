"""Read subject-weighted scores directly from the published result tables."""
import re
import pandas as pd
from _report import ROOT, MODELS, names

DATA = ROOT / "data"


def read_csv(path):
    d = pd.read_csv(DATA / path)
    if "model" in d:
        d["model"] = names(d.model)
    return d


def matrix(data, key, value):
    return data.pivot(index=key, columns="model", values=value)[MODELS] * 100


def subjects():
    return matrix(read_csv("main/subjects.csv"), "subject", "ba")


def windows():
    d = read_csv("windows/scores.csv")
    return matrix(d, "window", "mean").rename(index={
        "t0_1": "early", "t1_2": "late", "precue": "pre",
    })


def overview():
    d = read_csv("overview.csv")
    d["test"] = d.test.str.strip().str.lower()
    d["condition"] = d.condition.str.strip().str.lower()
    return d


def bands():
    d = overview()
    d = d.loc[d.condition.str.startswith("stop")].copy()
    d["hz"] = d.condition.str.extract(r"stop(\d+)", expand=False).astype(int)
    return d.sort_values("hz")


def band_label(key):
    lo, hi = re.findall(r"\d+", key)[:2]
    return f"{lo}–{hi} Hz"


def electrodes():
    d = overview()
    # A motor15 condition can also be compared with posterior15. Only
    # comparisons against the full montage belong in figures 07 and 09.
    baseline = d["baseline"].str.strip().str.lower()
    d = d.loc[baseline.str.fullmatch(r"base(?:_c\d+)?")].copy()
    masks = read_csv("effects/electrodes.csv")
    sizes = masks.groupby(masks["group"].str.strip().str.lower()).electrode.nunique()
    three = sizes.index[sizes.eq(3)].str.replace(r"_c\d+$", "", regex=True)
    condition = d.condition.str.replace(r"_c\d+$", "", regex=True)
    d["region"] = d.test.map({"motor": "motor", "posterior": "posterior",
                              "central": "central", "three": "central", "central3": "central"})
    d.loc[condition.isin(three) | condition.str.fullmatch(r"(?:central|motor|c|sensorimotor)_?3|c3_?cz_?c4|trio|three"),
          "region"] = "central"
    return d.dropna(subset=["region"])
