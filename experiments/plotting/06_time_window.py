from _report import export, grouped
from _tables import windows

scores = windows()
shift = scores.loc[["base", "t1_4"]].copy()
shift.index = ["0–3 s", "1–4 s"]
short = scores.loc[["pre", "early", "late"]].copy()
short.index = ["提示前", "0–1 s", "1–2 s"]


def draw(ax, key):
    grouped(ax, shift if key == "shift" else short)


export("06-time-window", ["shift", "seconds"], draw)
