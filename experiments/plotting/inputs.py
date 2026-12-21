"""Common paths and data readers for the saved EEG experiments."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parents[1] / "results" / "analysis"
D = ANALYSIS / "data"
REF = ANALYSIS / "comparison"
TUN = ANALYSIS / "tuning"
OUTPUTS = HERE / "outputs"


def chinese_font():
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in (
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "PingFang SC",
        "WenQuanYi Micro Hei",
    ):
        if name in available:
            return name
    raise RuntimeError("请先安装中文字体，如微软雅黑或 Noto Sans CJK SC。")


F, S, E = MODELS = ("FBCSP_SVM", "ShallowFBCSPNet", "EEGNet")
NAMES = {F: "FBCSP + SVM", S: "ShallowFBCSPNet", E: "EEGNet"}
SHORT = {F: "FBCSP + SVM", S: "Shallow", E: "EEGNet"}
BANDS = ("stop4_8", "stop8_13", "stop13_30", "stop30_40")
BAND_NAMES = ("4-8", "8-13", "13-30", "30-40")


def check(v, msg):
    if not v:
        raise ValueError(str(msg))


def read(f):
    with f.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def pct(v):
    return f"{100 * float(v):.2f}%"


def sign(v):
    return f"{100 * float(v):+.2f}".replace("-", "−")


def val(v):
    return f"{100 * float(v):.2f}".replace("-", "−")


def interval(r):
    return "[" + val(r["low"]) + ", " + val(r["high"]) + "]"


def mapped(f, *cols):
    """Index a table by one or more unique fields without silently dropping rows."""
    records = {}
    for row in read(f):
        key = row[cols[0]] if len(cols) == 1 else tuple(row[k] for k in cols)
        check(key not in records, f"{f.name}: duplicate key {key}")
        records[key] = row
    return records
