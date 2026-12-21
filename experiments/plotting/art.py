"""Shared vector drawing and layout helpers for the EEG report."""

import os
from pathlib import Path

import numpy as np
from inputs import NAMES, SHORT, D, E, F, S, check, read
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


def register_fonts():
    # Fixed text widths and collision checks use the original YaHei and Arial faces.
    if os.environ.get("EEG_FONT_DIR"):
        directory = Path(os.environ["EEG_FONT_DIR"]).expanduser()
    elif os.environ.get("WINDIR"):
        directory = Path(os.environ["WINDIR"]) / "Fonts"
    else:
        raise RuntimeError("请将 EEG_FONT_DIR 设为包含微软雅黑和 Arial 的字体目录，详见 README.md。")
    for alias, name in [("C", "msyh.ttc"), ("CB", "msyhbd.ttc"), ("N", "arial.ttf"), ("NB", "arialbd.ttf")]:
        font_path = directory / name
        if not font_path.is_file():
            raise FileNotFoundError(f"缺少字体 {name}，请检查 EEG_FONT_DIR 或 Windows 字体目录。")
        pdfmetrics.registerFont(TTFont(alias, str(font_path), subfontIndex=0))


W, H = 1440, 810
INK = "#102E45"
MID = "#49667A"
RULE = "#CBDCE4"
LIGHT = "#E3EDF0"
ICE = "#F0F6F8"
TEAL = "#006C64"
PINE = "#004945"
MINT = "#E6F4F0"
BLUE = "#235C97"
PALE = "#EDF4FD"
OCHRE = "#A64D1E"
GOLD = "#98541A"
CREAM = "#FFF4E6"
VIOLET = "#6F4C89"
WHITE = "#FFFFFF"
MC = {F: GOLD, S: TEAL, E: BLUE}
AB = "第一轮五折"
ALL = "三轮五折"
PEOPLE = "109 人   /   4,917 个试次"


def mix(a, b, t):
    t = max(0, min(1, t))
    return "#" + "".join(
        f"{round(int(a[i : i + 2], 16) * (1 - t) + int(b[i : i + 2], 16) * t):02x}" for i in [1, 3, 5]
    )


def cell_color(fill):
    channels = [int(fill[i : i + 2], 16) / 255 for i in [1, 3, 5]]
    lum = sum(
        w * (c / 12.92 if c < 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
        for w, c in zip([0.2126, 0.7152, 0.0722], channels)
    )
    return WHITE if lum < 0.179 else "#001019"


def minus(x):
    return str(x).replace("-", "−")


def keytag(v):
    return TEAL if v > 1e-12 else OCHRE if v < -1e-12 else MID


def mapx(x, lo, hi, left, right):
    check(lo - 1e-6 <= x <= hi + 1e-6, ("axis", x, lo, hi))
    return left + (right - left) * (x - lo) / (hi - lo)


def open_pdf(path, title):
    can = canvas.Canvas(str(path), pagesize=(W, H), pageCompression=1, invariant=1, initialFontName="C")
    can.setAuthor("EEGMMIDB  ·  左右手运动想象分类")
    can.setTitle(title)
    return can


class Page:
    def __init__(self, cv, n, part, scope, title, subtitle):
        self.cv = cv
        self.i = n
        self.boxes = []
        self.rect(60, 30, 6, 22, TEAL)
        self.text(80, 49, "左右手运动想象分类", 18, TEAL, True, w=185)
        self.text(268, 49, "EEGMMIDB", 17, MID, True, font="N")
        self.right(1380, 49, scope + "    /    " + part, 18, MID, w=850)
        self.text(58, 112, title, 39, INK, True)
        self.text(61, 153, subtitle, 20, MID)

    def text(self, x, y, s, size=20, color=INK, b=False, align="left", w=1322, font="C"):
        s = str(s)
        face = font + ("B" if b else "")
        span = pdfmetrics.stringWidth(s, face, size)
        x0 = x - span * {"left": 0, "center": 0.5, "right": 1}[align]
        check(
            span <= w + 0.3 and x0 >= 43 and x0 + span <= 1397 and size <= y <= 790,
            ("text fit", self.i, s, round(span, 1), w, round(x0, 1), y),
        )
        # Detect collisions in the actual nominal text lines, including long Chinese headings.
        box = (x0, y - size * 0.79, x0 + span, y + size * 0.12, s)
        for a, b0, c, d, v in self.boxes:
            if min(c, box[2]) - max(a, box[0]) > 1 and min(d, box[3]) - max(b0, box[1]) > 1:
                raise ValueError(("label collision", self.i, v, s, (round(x0), round(y))))
        self.boxes.append(box)
        self.cv.setFillColor(HexColor(color))
        self.cv.setFont(face, size)
        self.cv.drawString(x0, H - y, s)

    def center(self, x, y, s, size=20, color=INK, b=False, w=255, font="C"):
        self.text(x, y, s, size, color, b, "center", w, font)

    def right(self, x, y, s, size=20, color=INK, b=False, w=310, font="C"):
        self.text(x, y, s, size, color, b, "right", w, font)

    def num(self, x, y, s, size=23, color=INK, b=True, w=170, align="center"):
        self.text(x, y, s, size, color, b, align, w, "N")

    def rect(self, x, y, w, h, c):
        check(
            w >= 0 and h >= 0 and x >= 0 and x + w <= W and y >= 0 and y + h <= H,
            ("rect", self.i, x, y, w, h),
        )
        self.cv.setFillColor(HexColor(c))
        self.cv.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def line(self, x, y, u, v, c=RULE, w=1.2):
        self.cv.setStrokeColor(HexColor(c))
        self.cv.setLineWidth(w)
        self.cv.line(x, H - y, u, H - v)

    def dot(self, x, y, r, c):
        self.cv.setFillColor(HexColor(c))
        self.cv.circle(x, H - y, r, fill=1, stroke=0)

    def rule(self, y, x=60, end=1380):
        self.line(x, y, end, y)

    def name(self, m, y, x=60, tiny=False):
        self.rect(x, y - 16, 4, 18, MC[m])
        self.text(x + 14, y, SHORT[m] if tiny else NAMES[m], 20, INK, True, w=220)

    def stat(self, x, y, s):
        self.text(x, y, s, 22, TEAL, True)

    def head(self, x, y, s, w=200):
        self.center(x, y, s, 18, MID, True, w)

    def bracket(self, x1, x2, xc, y, col):
        self.line(x1, y, x2, y, col, 3)
        for x in (x1, x2):
            self.line(x, y - 6, x, y + 6, col, 1.8)
        self.dot(xc, y, 8, WHITE)
        self.dot(xc, y, 5.8, col)

    def tickgrid(self, left, right, lo, hi, y0, y1, ticks, percent=False, mark=0):
        def pos(v):
            return mapx(v, lo, hi, left, right)

        for t in ticks:
            x = pos(t)
            self.line(x, y0, x, y1, "#8EA7B6" if t == mark else LIGHT, 1.7 if t == mark else 1.0)
            self.num(x, y0 - 9, minus(t) + ("%" if percent else ""), 15, MID, False, 55)
        return pos

    def foot(self, a, b):
        self.rule(707)
        self.text(60, 746, a, 20, INK, True, w=1194)
        self.text(60, 782, b, 17, MID, w=1194)
        self.num(1306, 765, f"{self.cv.getPageNumber():02}", 25, TEAL, True, 50)
        self.num(1356, 765, f"/  {self.cv.pages_count:02}", 18, MID, False, 52)
        self.cv.showPage()


def scalp_xy():
    import mne

    electrodes = read(D / "effects/electrodes.csv")
    names = [row["electrode"] for row in electrodes if row["group"] == "base"]
    check(len(names) == len(set(names)) == 64, "Expected 64 distinct electrodes in group base")
    positions = {
        k.upper(): np.array(v)
        for k, v in mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"].items()
    }
    pts = np.stack([positions[k] for k in names])
    center = np.linalg.lstsq(np.column_stack([2 * pts, np.ones(len(pts))]), np.sum(pts**2, 1), rcond=None)[0][
        :3
    ]
    p = pts - center
    radii = np.linalg.norm(p[:, :2], axis=1)
    uv = np.arctan2(radii, p[:, 2])[:, None] * p[:, :2] / np.maximum(radii[:, None], 1e-12)
    uv = uv / np.linalg.norm(uv, axis=1).max() * 0.90
    xy = {k: (float(x), float(-y)) for k, (x, y) in zip(names, uv)}
    check(xy["C3"][0] < xy["CZ"][0] < xy["C4"][0] and xy["FPZ"][1] < xy["OZ"][1], "Head map")
    return xy


def scalp(pg, x, y, r, xy, names, col):
    cv = pg.cv
    cv.setStrokeColor(HexColor("#89A1B0"))
    cv.setLineWidth(1.6)
    for side in (-1, 1):
        cv.ellipse(x + side * r - 4, H - y - 11, x + side * r + 4, H - y + 11, stroke=1, fill=0)
        pg.line(x + side * 10, y - r + 1, x, y - r - 8, "#89A1B0", 1.6)
    cv.setFillColor(HexColor("#F7FAFC"))
    cv.circle(x, H - y, r, stroke=1, fill=1)
    for name, (u, v) in xy.items():
        yes = name in names
        pg.dot(
            x + r * u,
            y + r * v,
            (4.1 if len(names) == 3 else 3.25) if yes else 2.25,
            col if yes else "#CDDCE6",
        )
