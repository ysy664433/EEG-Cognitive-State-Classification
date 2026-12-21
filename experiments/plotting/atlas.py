"""Render the twelve report pages and the seven-page ablation excerpt."""

import math
from functools import lru_cache

import numpy as np
import pymupdf as fitz
from art import (
    AB,
    ALL,
    BLUE,
    GOLD,
    ICE,
    INK,
    LIGHT,
    MC,
    MID,
    MINT,
    OCHRE,
    PALE,
    PEOPLE,
    RULE,
    TEAL,
    VIOLET,
    WHITE,
    Page,
    cell_color,
    keytag,
    mix,
    open_pdf,
    register_fonts,
    scalp,
    scalp_xy,
)
from inputs import (
    BAND_NAMES,
    BANDS,
    MODELS,
    NAMES,
    OUTPUTS,
    REF,
    SHORT,
    D,
    E,
    F,
    S,
    check,
    interval,
    mapped,
    pct,
    read,
    sign,
    val,
)

A = mapped(D / "main/models.csv", "model")
C = mapped(D / "overview.csv", "test", "model")
PA = mapped(D / "main/paired.csv", "first", "second")
B = mapped(D / "main/costs.csv", "model")
WIN_SCORE = mapped(D / "windows/scores.csv", "model", "window")
G = mapped(D / "gaps.csv", "test", "first", "quantity")
FOLD = mapped(D / "by_fold.csv", "test", "model", "split")
GFX = [
    "01-primary",
    "02-ablation-map",
    "03-shift",
    "04-one-second",
    "05-channels",
    "06-position",
    "07-bands",
    "08-recall",
    "09-stability",
    "10-selection",
    "11-cost",
    "12-comparison",
]
REPORT = OUTPUTS / "report"
FULL = REPORT / "experiment-results.pdf"
MINI = REPORT / "ablations.pdf"


def filename(i):
    return REPORT / (GFX[i - 1] + ".png")


def d(k, m):
    return float(C[k, m]["mean"])


def range_ci(row):
    return interval(row)


def primary(cv):
    p = Page(
        cv,
        1,
        "主实验",
        ALL + "    /    " + PEOPLE,
        "三个主模型中，Shallow 的平均 BA 最高",
        "从提示开始取 3 秒脑电，区分左手和右手运动想象。平衡准确率（BA）是两类召回率的平均值，每位受试者权重相同。",
    )
    p.text(60, 215, "模型", 18, MID, True)
    p.head(482, 197, "平均 BA 与 95% 描述区间", 296)
    for x, s in [(760, "BA"), (927, "准确率"), (1092, "宏 F1"), (1270, "ROC-AUC")]:
        p.head(x, 215, s)
    p.rect(60, 231, 1320, 60, MINT)
    pos = p.tickgrid(311, 653, 60, 82, 231, 411, [60, 65, 70, 75, 80], True)
    for j, m in enumerate((S, E, F)):
        r = A[m]
        y = 261 + 60 * j
        p.name(m, y + 7)
        p.bracket(*[pos(float(r[k]) * 100) for k in ("low", "high", "mean")], y, MC[m])
        for x, k in [(760, "mean"), (927, "acc"), (1092, "f1"), (1270, "auc")]:
            p.num(
                x,
                y + 8,
                pct(r[k]) if k != "auc" else f"{float(r[k]):.4f}",
                25 if k == "mean" else 22,
                MC[m] if k == "mean" else INK,
                k == "mean",
            )
        p.rule(y + 30)
    p.stat(60, 466, "同一个人换用另一个模型，差多少？")
    p.text(60, 508, "前者减后者", 18, MID, True)
    p.head(572, 508, "平均 BA 差值", 198)
    p.head(886, 508, "配对 95% 描述区间", 250)
    p.head(1220, 508, "前者较高 / 持平 / 较低", 311)
    p.rule(524)
    for i, (a, b) in enumerate([(S, E), (S, F), (E, F)]):
        r = PA[a, b]
        y = 560 + i * 54
        p.text(60, y, SHORT[a] + "  −  " + SHORT[b], 21, INK, True)
        p.center(572, y, sign(r["mean"]) + " 个百分点", 21, TEAL, True, 245)
        p.center(886, y, val(r["low"]) + " 至 " + val(r["high"]) + " 个百分点", 19, INK, False, 312)
        p.num(1220, y, "   /   ".join(r[k] for k in ("higher", "same", "lower")), 22, INK, True, 280)
        p.rule(y + 17)
    p.foot(
        "Shallow 平均比 EEGNet 高 1.17 个百分点。109 人中，68 人用 Shallow 得分更高，40 人用 EEGNet 更高。",
        "按人分组，外层五折测试，内层三折选参。主实验平均三轮的结果，下文的消融只比较第一轮内的同一批人。",
    )


def overview(cv):
    p = Page(
        cv,
        2,
        "消融与敏感性  /  总览",
        AB + "    /    " + PEOPLE,
        "换时间窗、减电极、屏蔽频带，成绩各降了多少？",
        "每行只改一项输入条件。数字是改变后减去对应基准的平均 BA，单位为百分点。颜色越深，降幅越大。",
    )
    xs = (688, 961, 1234)
    p.text(60, 206, "实验变化", 19, MID, True)
    p.text(415, 206, "模型处理", 19, MID, True)
    for x, m in zip(xs, MODELS):
        p.center(x, 206, NAMES[m], 21, MC[m], True, 255)
    p.rule(221)
    kinds = [
        ("shift", "三秒窗从 0-3 秒移至 1-4 秒", "重训"),
        ("central", "只留 C3、Cz、C4", "重训"),
        ("motor", "只留运动区 15 个电极", "重训"),
        ("posterior", "只留后部 15 个电极", "重训"),
    ]
    kinds += [(k, "测试时屏蔽 " + band_name + " Hz", "固定权重") for k, band_name in zip(BANDS, BAND_NAMES)]
    for i, (key, title, action) in enumerate(kinds):
        y = 230 + 48 * i + 10 * (i >= 1) + 10 * (i >= 4)
        p.text(60, y + 30, title, 20, INK, i < 2, w=345)
        p.text(415, y + 30, action, 18, TEAL if i < 4 else BLUE, True, w=121)
        for m, x in zip(MODELS, xs):
            v = d(key, m)
            t = -v / 0.18
            check(0 < t <= 1, "Overview scale")
            fill = mix("#EDF6F6", "#00423F", t**0.8)
            p.rect(x - 134, y, 268, 45, fill)
            p.num(x, y + 31, sign(v), 23, cell_color(fill), True)
    p.rule(645)
    p.text(60, 683, "比较基准", 19, TEAL, True)
    p.text(180, 683, "时间窗和频带用原 64 通道模型。电极对照中，FBCSP 每个频带统一取两个空间分量。", 19, MID)
    p.foot(
        "三秒窗后移和只留中央 3 个电极时，两个神经网络的平均 BA 都下降了 14 个百分点以上。",
        "时间窗、电极实验比较重新训练后的成绩。频带屏蔽只改测试输入，降幅反映原模型对信号变化的敏感程度。",
    )


def shift(cv):
    p = Page(
        cv,
        3,
        "时间窗  /  等长三秒",
        AB + "    /    " + PEOPLE,
        "三秒窗后移一秒，三个模型的 BA 都降到约 60%",
        "两个窗口各自训练，测试折保持不变。后移会去掉第一秒，同时加入第四秒。每个模型在五折中的平均 BA 都下降了。",
    )
    p.text(60, 207, "提示后时间", 18, MID, True)
    for i in range(5):
        p.num(325 + i * 205, 202, str(i) + " s", 17, MID, False)
    p.text(60, 247, "原窗口", 19, TEAL, True)
    p.text(60, 292, "后移一秒", 19, BLUE, True)
    for y, start, end, clr, pale in [(222, 0, 3, TEAL, MINT), (267, 1, 4, BLUE, PALE)]:
        p.rect(325, y, 820, 35, ICE)
        p.rect(325 + 205 * start, y, 615, 35, pale)
        p.rect(325 + 205 * start, y, 615, 5, clr)
        p.center(325 + 205 * (start + 1.5), y + 27, str(start) + " 至 " + str(end) + " 秒", 18, clr, True)
    for i in range(5):
        p.line(325 + i * 205, 211, 325 + i * 205, 308, RULE)
    p.text(1196, 246, "连续信号滤波", 18, MID)
    p.text(1196, 291, "每段 480 点", 18, MID)
    p.text(60, 359, "模型", 18, MID, True)
    for x, s in [
        (360, "0-3 秒"),
        (524, "1-4 秒"),
        (735, "BA 变化"),
        (996, "配对 95% 描述区间"),
        (1261, "下降人数"),
    ]:
        p.head(x, 359, s, 245)
    p.rule(375)
    for i, m in enumerate(MODELS):
        r = C["shift", m]
        y = 416 + i * 62
        p.name(m, y)
        p.num(360, y, pct(r["base_ba"]), 24, TEAL)
        p.num(524, y, pct(r["ba"]), 24, BLUE)
        p.num(735, y, sign(r["mean"]), 26, OCHRE)
        p.num(996, y, interval(r), 21, INK, False, 231)
        p.num(1261, y, r["declined"] + " / 109", 22, INK)
        p.rule(y + 19)
    p.rect(60, 585, 1320, 98, MINT)
    p.text(81, 625, "与 FBCSP 的平均分差", 20, TEAL, True, w=292)
    p.text(81, 659, "原窗口与后移窗口", 17, MID, w=265)
    for i, m in enumerate((S, E)):
        x = 424 + i * 472
        p.text(x, 626, SHORT[m], 21, INK, True)
        p.text(
            x + 140,
            626,
            sign(G["shift", m, "before"]["mean"]) + "  →  " + sign(G["shift", m, "after"]["mean"]),
            22,
            TEAL,
            True,
            w=252,
        )
        p.text(x, 660, "后移后分差的区间  " + interval(G["shift", m, "after"]), 17, MID, w=430)
    p.foot(
        "两个网络原来都比 FBCSP 高 9 个百分点以上。后移后，平均分差都小于 1 个百分点，区间都包含零。",
        "分差以百分点表示，按未舍入的个人 BA 计算。模型间分差是事后配对分析。为了单独比较第一秒和第二秒，下一步改用等长的一秒片段。",
    )


def seconds(cv):
    p = Page(
        cv,
        4,
        "时间窗  /  独立一秒",
        AB + "    /    " + PEOPLE,
        "三个等长片段中，提示后第一秒的得分最高",
        "三个片段都先截取、再分别滤波和训练。提示前取 −1.25 至 −0.25 秒，留出 0.25 秒间隔。虚线位置代表 50% 的参考水平。",
    )
    centers = (492, 818, 1144)
    for x, label in zip(centers, ["提示前", "第一秒   0-1 秒", "第二秒   1-2 秒"]):
        p.head(x, 202, label, 301)
    p.rect(684, 225, 268, 248, MINT)

    def py(v):
        return 470 - (v - 45) / 40 * 234

    for t in [45, 50, 60, 70, 80, 85]:
        y = py(t)
        if t == 50:
            p.cv.setDash([6, 5])
        p.line(291, y, 1298, y, MID if t == 50 else LIGHT, 1.2)
        p.cv.setDash([])
        p.num(244, y + 5, str(t) + "%", 16, MID, False)
    for i, m in enumerate(MODELS):
        p.name(m, 284 + 54 * i, tiny=True)
        scores = [float(WIN_SCORE[m, k]["mean"]) * 100 for k in ("pre", "early", "late")]
        for k in range(2):
            p.line(centers[k], py(scores[k]), centers[k + 1], py(scores[k + 1]), MC[m], 2.6)
        for x, v in zip(centers, scores):
            y = py(v)
            if m == F:
                p.rect(x - 5, y - 5, 10, 10, MC[m])
            elif m == S:
                p.dot(x, y, 6, MC[m])
            else:
                p.line(x - 5, y - 5, x + 5, y + 5, MC[m], 3)
                p.line(x - 5, y + 5, x + 5, y - 5, MC[m], 3)
    p.text(60, 521, "平均 BA", 18, MID, True)
    for x, s in [
        (368, "提示前"),
        (535, "第一秒"),
        (702, "第二秒"),
        (970, "第一秒减提示前"),
        (1244, "第二秒减第一秒"),
    ]:
        p.head(x, 521, s)
    p.rule(534)
    for i, m in enumerate(MODELS):
        y = 569 + i * 50
        p.name(m, y)
        for j, (x, k) in enumerate(zip((368, 535, 702), ("pre", "early", "late"))):
            p.num(x, y, pct(WIN_SCORE[m, k]["mean"]), 22, TEAL if j == 1 else INK, j == 1)
        p.num(970, y, sign(d("first", m)), 22, TEAL)
        p.num(1244, y, sign(d("second", m)), 22, OCHRE)
        p.rule(y + 14)
    p.foot(
        "Shallow 用第一秒得到 78.20%，用第二秒得到 57.86%。三个模型在第一秒都比第二秒高出 11 个百分点以上。",
        "相同的片段长度便于比较时间位置。差值以百分点表示。视觉提示、注意转移和运动准备也可能影响第一秒的成绩。",
    )


@lru_cache(maxsize=1)
def cap():
    return scalp_xy()


def channels(cv):
    p = Page(
        cv,
        5,
        "电极  /  数量与范围",
        AB + "    /    " + PEOPLE,
        "从 64 个通道减到中央 3 个，两个网络的 BA 降到约 61%",
        "从同一份记录中选取电极，每组单独训练和测试。小图从头顶俯视，鼻尖朝上，彩色圆点标出保留的电极。",
    )
    cols = [352, 530, 708, 886]
    colors = [TEAL, BLUE, GOLD, VIOLET]
    masks = read(D / "effects/electrodes.csv")
    for x, k, title, col in zip(
        cols,
        ["base", "motor15", "posterior15", "central3"],
        ["全头 64 个", "运动区 15 个", "后部 15 个", "中央 3 个"],
        colors,
    ):
        scalp(p, x, 258, 70, cap(), [r["electrode"] for r in masks if r["group"] == k], col)
        p.center(x, 363, title, 19, col, True, 170)
    p.text(60, 363, "模型", 19, MID, True)
    p.line(986, 187, 986, 592, RULE)
    p.center(1188, 232, "从 64 个减至 3 个", 23, VIOLET, True, 345)
    p.center(1188, 272, "只保留 C3、Cz 和 C4", 19, MID, False, 335)
    p.center(1188, 309, "BA 差值以百分点表示", 17, MID, False, 335)
    p.head(1060, 363, "差值")
    p.head(1205, 363, "95% 区间")
    p.head(1338, 363, "下降人数")
    p.rule(379)
    for i, m in enumerate(MODELS):
        y = 424 + i * 70
        p.name(m, y)
        r = C["central", m]
        for x, k, col in zip(
            cols, [r["base_ba"], C["motor", m]["ba"], C["posterior", m]["ba"], r["ba"]], colors
        ):
            p.num(x, y, pct(k), 25, col)
        p.num(1060, y, sign(r["mean"]), 22, OCHRE, True, 100)
        p.num(1205, y, interval(r), 17, INK, False, 154)
        p.num(1338, y, r["declined"], 21, INK)
        p.rule(y + 24)
    p.rect(60, 610, 1320, 73, PALE)
    p.text(80, 655, "为什么 FBCSP 的基准变了？", 20, BLUE, True, w=339)
    p.text(
        430, 655, "三个通道只能取一对空间分量。四组都固定为每个频带两个分量，基准为 65.50%。", 19, INK, w=925
    )
    p.foot(
        "只留中央 3 个电极后，109 人中有 98 人的 Shallow 得分下降，99 人的 EEGNet 得分下降。",
        "从 64 个减到 3 个，同时改变了数量和覆盖范围。要单独看位置，可以比较两组数量相同的 15 个电极。",
    )


def location(cv):
    p = Page(
        cv,
        6,
        "电极  /  固定数量",
        AB + "    /    " + PEOPLE,
        "同样用 15 个电极，FBCSP 在运动区高出 4.82 个百分点",
        "每个人用运动区的 BA 减去后部的 BA，再对 109 人取平均。横线表示配对 95% 描述区间。",
    )
    p.text(60, 225, "模型", 18, MID, True)
    p.head(362, 225, "后部 BA")
    p.head(505, 225, "运动区 BA")
    p.center(706, 198, "后部较高", 17, GOLD, True)
    p.center(961, 198, "运动区较高", 17, BLUE, True)
    p.head(1210, 225, "差值及区间（百分点）", 320)
    px = p.tickgrid(633, 1049, -8, 8, 244, 425, [-8, -4, 0, 4, 8])
    p.rule(244)
    for i, m in enumerate(MODELS):
        r = C["position", m]
        y = 275 + 62 * i
        p.name(m, y + 7)
        p.num(362, y + 7, pct(r["base_ba"]), 23, GOLD)
        p.num(505, y + 7, pct(r["ba"]), 23, BLUE)
        p.bracket(
            *[px(100 * float(r[k])) for k in ("low", "high", "mean")],
            y,
            BLUE if float(r["mean"]) > 0 else GOLD,
        )
        p.num(1210, y + 7, sign(r["mean"]) + "   " + interval(r), 20, INK, False, 300)
        p.rule(y + 30)
    p.stat(60, 481, "每一折都是运动区得分更高吗？")
    p.text(60, 525, "运动区减后部", 18, MID, True)
    for j in range(5):
        p.head(358 + 146 * j, 525, "第 " + str(j + 1) + " 折")
    p.head(1205, 525, "运动区较高 / 持平 / 后部较高", 334)
    p.rule(538)
    for i, m in enumerate(MODELS):
        r = C["position", m]
        y = 568 + 47 * i
        p.name(m, y, tiny=True)
        for j in range(5):
            x = 358 + j * 146
            v = float(FOLD["position", m, "r1f" + str(j + 1)]["difference"])
            col = BLUE if v > 0 else GOLD
            p.rect(x - 70, y - 26, 140, 39, mix(WHITE, col, 0.06 + abs(v) * 3.5))
            p.num(x, y, sign(v), 21, col)
        p.num(1205, y, "   /   ".join(r[k] for k in ("improved", "tied", "declined")), 20, INK, True, 290)
    p.foot(
        "FBCSP 五折都是运动区得分更高。两个网络各有三折运动区较高、两折后部较高，平均分差的区间都包含零。",
        "FBCSP 每个频带取两个空间分量。换回各折原先选中的分量数，运动区的 BA 仍比后部高 4.67 个百分点。",
    )


def band(cv):
    p = Page(
        cv,
        7,
        "频带  /  固定权重",
        AB + "    /    " + PEOPLE,
        "分别屏蔽四个频带，哪个频带对成绩影响最大？",
        "模型和分类阈值保持不变，只在测试信号中屏蔽一个频带。每格是平均 BA 的变化量及配对 95% 描述区间，单位为百分点。",
    )
    xs = [556, 788, 1020, 1252]
    p.text(60, 207, "模型", 19, MID, True)
    p.head(355, 207, "完整信号 BA")
    for x, k in zip(xs, BAND_NAMES):
        p.center(x, 207, k + " Hz", 22, INK, True, 220)
    p.rule(222)
    for i, m in enumerate(MODELS):
        y = 231 + i * 94
        p.name(m, y + 51)
        p.num(355, y + 51, pct(C["stop4_8", m]["base_ba"]), 25, INK)
        for x, k in zip(xs, BANDS):
            r = C[k, m]
            t = (-d(k, m) / 0.075) ** 1.06
            fill = mix("#EFF7F7", "#003E3C", t)
            p.rect(x - 113, y, 226, 88, fill)
            col = cell_color(fill)
            p.num(x, y + 39, sign(r["mean"]), 27, col)
            p.num(x, y + 70, interval(r), 18, col, False, 215)
        p.rule(y + 91, 60, 431)
    p.stat(60, 559, "各模型平均降幅最大的频带")
    for i, m in enumerate(MODELS):
        j = min(range(4), key=lambda q: d(BANDS[q], m))
        k = BANDS[j]
        r = C[k, m]
        x = 60 + i * 448
        p.rect(x, 582, 423, 101, ICE)
        p.text(x + 17, 620, SHORT[m], 20, MC[m], True)
        p.right(x + 403, 620, BAND_NAMES[j] + " Hz", 20, INK, True)
        p.text(x + 17, 660, pct(r["base_ba"]) + "  →  " + pct(r["ba"]), 20, INK, True, w=226)
        p.right(x + 403, 660, r["declined"] + " 人下降", 18, MID)
    p.foot(
        "Shallow 屏蔽 13-30 Hz 后平均下降 4.27 个百分点，比屏蔽 8-13 Hz 多降 1.05 个百分点。",
        "两种屏蔽的降幅之差区间为 [−0.60, 2.71]，包含零。频带宽度也不同，单凭平均降幅很难确定对 Shallow 哪一段更重要。",
    )


def recalls(cv):
    p = Page(
        cv,
        8,
        "频带  /  左右手召回率",
        AB + "    /    " + PEOPLE,
        "平均 BA 下降，左手和右手的召回率都下降了吗？",
        "每行表示同一个模型在同一个频带下的变化。BA 变化等于左右手召回率变化的平均值，单位为百分点。",
    )
    p.text(60, 211, "屏蔽频带", 18, MID, True)
    p.text(230, 211, "模型", 18, MID, True)
    p.head(641, 194, "左手召回率变化")
    p.head(1015, 194, "右手召回率变化")
    p.head(1308, 211, "BA 变化")
    p.rule(234)
    axes = []
    for x in (435, 809):
        axes.append(p.tickgrid(x, x + 246, -20, 10, 234, 595, [-20, -10, 0, 10]))
    for j, key in enumerate(("stop8_13", "stop13_30")):
        y0 = 264 + j * 185
        p.rect(60, y0 - 26, 152, 170, PALE if j == 0 else MINT)
        p.center(136, y0 + 66, ["8-13 Hz", "13-30 Hz"][j], 21, BLUE if j == 0 else TEAL, True, 146)
        for i, m in enumerate(MODELS):
            r = C[key, m]
            y = y0 + 58 * i
            p.name(m, y + 7, x=230, tiny=True)
            for px, field, x in zip(axes, ("left_delta", "right_delta"), (781, 1155)):
                a = float(r[field])
                col = keytag(a)
                x0 = px(0)
                x1 = px(a * 100)
                p.rect(min(x0, x1), y - 8, abs(x1 - x0), 16, col)
                p.num(x, y + 7, sign(a), 21, col, True, 93, "right")
            p.num(1308, y + 7, sign(r["mean"]), 23, INK)
            p.rule(y + 29, 225)
    p.rect(60, 619, 1320, 64, MINT)
    p.text(80, 660, "以 Shallow 屏蔽 13-30 Hz 为例", 20, TEAL, True, w=389)
    p.text(503, 660, "左手下降 9.22，右手上升 0.68，两者取平均，BA 下降 4.27 个百分点。", 20, INK, w=850)
    p.foot(
        "屏蔽 8-13 Hz 时，FBCSP 的降幅主要来自左手，EEGNet 的降幅主要来自右手。",
        "橙色代表下降，绿色代表上升。召回率按真实类别分别计算，变化的方向也会受到原有分类阈值的影响。",
    )


def stability(cv):
    p = Page(
        cv,
        9,
        "主实验  /  分组与个人差异",
        ALL + "    /    " + PEOPLE,
        "同一批受试者重新分组，三个模型的平均分波动有多大？",
        "三轮都用同一批 109 人，每轮重新分成五组。分组极差是三轮平均 BA 的最高值减最低值，训练种子极差在每轮内计算后再取平均。",
    )
    p.text(60, 212, "模型", 18, MID, True)
    for x, k in [
        (365, "第一轮"),
        (530, "第二轮"),
        (695, "第三轮"),
        (945, "分组极差（百分点）"),
        (1230, "训练种子极差（百分点）"),
    ]:
        p.head(x, 212, k, 284)
    p.rule(228)
    for i, m in enumerate((S, E, F)):
        r = A[m]
        y = 264 + i * 52
        p.name(m, y)
        for j in range(3):
            p.num(365 + j * 165, y, pct(r["r" + str(j + 1)]), 22, MC[m])
        for j, k in enumerate(("repeat_range", "mean_within_repeat_seed_range")):
            x = 845 + 276 * j
            if not r[k]:
                p.center(x + 101, y, "每折拟合一次", 17, MID, False, 204)
                continue
            v = float(r[k]) * 100
            p.rect(x, y - 14, 127, 12, LIGHT)
            p.rect(x, y - 14, v * 127 / 2, 12, BLUE if j == 0 else TEAL)
            p.num(x + 198, y, f"{v:.2f}", 21, INK, True, 63, "right")
        p.rule(y + 16)
    p.stat(60, 432, "同一模型在不同人身上的成绩")
    p.text(454, 432, "箱体为中间 50% 的人，两端为第 10 和第 90 百分位，深色竖线为中位数。", 18, MID)
    p.text(60, 483, "逐人 BA", 18, MID, True)
    for x, k in [(956, "第 10 百分位"), (1122, "中位数"), (1287, "第 90 百分位")]:
        p.head(x, 483, k)
    px = p.tickgrid(300, 836, 50, 95, 493, 670, [50, 60, 70, 80, 90], True)
    for i, m in enumerate((S, E, F)):
        y = 524 + 59 * i
        p.name(m, y + 7)
        r = A[m]
        low, q, med, u, high = [px(100 * float(r[k])) for k in ("p10", "p25", "median", "p75", "p90")]
        col = MC[m]
        p.line(low, y, high, y, col, 2)
        for end in [low, high]:
            p.line(end, y - 7, end, y + 7, col, 1.8)
        p.rect(q, y - 12, u - q, 24, mix(WHITE, col, 0.26))
        p.line(med, y - 13, med, y + 13, col, 3.1)
        for x, k in zip((956, 1122, 1287), ("p10", "median", "p90")):
            p.num(x, y + 7, pct(r[k]), 21, col if k == "median" else INK, k == "median")
        p.rule(y + 28)
    p.foot(
        "Shallow 三轮的平均 BA 相差最多 0.81 个百分点。按人看，第 10 和第 90 百分位相差约 26 个百分点。",
        "分组种子决定同一折有哪些人。训练种子影响网络初始参数和样本顺序。这里的个人分布与平均 BA 的区间含义不同。",
    )


def selection(cv):
    p = Page(
        cv,
        10,
        "主实验  /  内层选参",
        ALL + "    /    15 个外层划分",
        "哪些配置在内层验证中得分更高？",
        "每个外层划分只用训练组做三折验证。每种配置在各划分上取最佳验证 BA 再平均。彩色方格表示该折选中了这套配置。",
    )
    data = read(D / "main/validation.csv")
    rows = mapped(D / "main/choices.csv", "model", "split")
    configs = [
        (F, "常用四频带", "fbcsp_standard"),
        (F, "等宽九频带", "fbcsp_equal4"),
        (F, "运动相关三频带", "fbcsp_motor"),
        (S, "16 / 48 / 10 点", "shallow_16_48_10"),
        (S, "25 / 75 / 15 点", "shallow_25_75_15"),
        (E, "40 点时间卷积核", "eegnet_40"),
        (E, "80 点时间卷积核", "eegnet_80"),
    ]
    p.text(60, 206, "模型", 18, MID, True)
    p.text(289, 206, "候选配置", 18, MID, True)
    p.head(610, 206, "验证 BA")
    p.head(1312, 206, "入选次数")
    for j in range(3):
        p.head(793 + j * 178, 206, "第 " + str(j + 1) + " 轮")
    p.rule(222)
    for i, (m, lab, k) in enumerate(configs):
        y = 259 + 52 * i + 10 * (i >= 3) + 10 * (i >= 5)
        if i in (0, 3, 5):
            p.name(m, y, tiny=True)
        p.text(289, y, lab, 19, INK)
        p.num(610, y, pct(np.mean([float(t[k + "_val_ba"]) for t in data])), 23, MC[m])
        n = 0
        for j, t in enumerate(data):
            check(t["split"] == f"r{j // 5 + 1}f{j % 5 + 1}", "Split order")
            yes = math.isclose(
                float(t[k + "_val_ba"]), float(rows[m, t["split"]]["inner_subject_ba"]), abs_tol=1e-10
            )
            n += int(yes)
            x = 717 + (j // 5) * 178 + (j % 5) * 31
            p.rect(x, y - 20, 27, 22, MC[m] if yes else LIGHT)
        p.num(1312, y, f"{n} / 15", 21, MC[m] if n else MID)
        p.rule(y + 16)
    p.text(60, 655, "Shallow 的三个数", 20, TEAL, True, w=230)
    p.text(
        303,
        655,
        "依次是时间卷积核长度、池化窗长度和步长。三个值一起变，分差不能单独归给某一个参数。",
        19,
        MID,
        w=1070,
    )
    p.foot(
        "Shallow 的短窗口组合和 EEGNet 的 40 点时间卷积核均入选 15 次。FBCSP 有 11 次选中常用四频带。",
        "这些是内层验证成绩，用于选参数。主成绩来自外层测试。15 个划分中训练人员有重叠。",
    )


def costs(cv):
    p = Page(
        cv,
        11,
        "主实验  /  计算开销",
        "第一轮五折    /    种子 113    /    CPU 4 线程",
        "EEGNet 权重文件最小，Shallow 单次推理最快",
        "每个模型在同一台电脑测 175 个试次，逐次输入已在内存中的 64 × 480 信号。横线表示第 10 至第 90 百分位，圆点为中位数。",
    )
    p.text(60, 215, "模型", 18, MID, True)
    p.head(386, 215, "网络参数量")
    p.head(581, 215, "文件大小")
    p.head(915, 195, "每个试次的 CPU 时间（ms）", 355)
    p.head(1270, 215, "中位数")
    px = p.tickgrid(721, 1121, 0, 16, 240, 434, [0, 4, 8, 12, 16])
    p.rule(240)
    for i, m in enumerate((S, E, F)):
        r = B[m]
        y = 274 + i * 65
        p.name(m, y + 7)
        if r["parameters"]:
            p.num(386, y + 7, f"{int(r['parameters']):,}", 22)
        else:
            p.center(386, y + 7, "不适用", 17, MID)
        p.num(581, y + 7, f"{float(r['file_KiB_median']):.1f} KiB", 21, INK, False)
        p.bracket(*[px(float(r[k])) for k in ("cpu_ms_p10", "cpu_ms_p90", "cpu_ms_median")], y, MC[m])
        p.num(1270, y + 7, f"{float(r['cpu_ms_median']):.2f} ms", 24, MC[m])
        p.rule(y + 31)
    p.stat(60, 488, "选参后，重新训练一次要多久？")
    p.text(511, 488, "按设备分别统计三轮外层重训时间中位数，括号内为训练次数。", 18, MID)
    p.text(60, 534, "模型", 18, MID, True)
    for x, label in [(492, "本机设备"), (814, "本机耗时"), (1177, "云端耗时（V100S）")]:
        p.head(x, 534, label, 301)
    p.rule(548)
    for j, m in enumerate((S, E, F)):
        y = 580 + 46 * j
        r = B[m]
        p.name(m, y, tiny=True)
        p.center(492, y, "CPU" if m == F else "RTX 4070 Laptop", 19, INK)
        for x, pref in [(814, "local"), (1177, "cloud")]:
            count = int(r[pref + "_refits"])
            txt = f"{float(r[pref + '_seconds_median']):.2f} 秒（{count} 次）" if count else "未在云端训练"
            p.center(x, y, txt, 19, INK if count else MID, False, 310)
        p.rule(y + 12)
    p.foot(
        "EEGNet 只有 2,418 个参数，权重文件最小。Shallow 的 CPU 推理中位数为 1.53 ms，比 EEGNet 少 0.50 ms。",
        "计时包含特征处理、标准化和分类，不含采集、读盘、加载模型和公共滤波。文件大小取五折中位数。设备和训练轮数会影响耗时。",
    )


def compare(cv):
    p = Page(
        cv,
        12,
        "附录  /  十模型横向对比",
        ALL + "    /    " + PEOPLE,
        "十模型横向对比",
        "按平均平衡准确率（BA）排名，ShallowFBCSPNet 三轮都排第 1，EEGNet 第 3，FBCSP + SVM 第 5。",
    )
    rows = read(REF / "models.csv")
    p.text(68, 206, "模型", 18, MID, True)
    p.head(325, 206, "角色")
    p.head(587, 194, "平均 BA 与 95% 描述区间", 303)
    for x, k in [(853, "BA"), (999, "准确率"), (1143, "宏 F1"), (1300, "ROC-AUC")]:
        p.head(x, 206, k)
    for j, r in enumerate(rows):
        if r["model"] in MODELS:
            p.rect(60, 225 + j * 46, 1320, 46, MINT)
    px = p.tickgrid(406, 766, 48, 81, 225, 685, [50, 60, 70, 80], True, 50)
    p.rule(225)
    for i, r in enumerate(rows):
        y = 248 + 46 * i
        yes = r["model"] in MODELS
        col = TEAL if yes else MID
        p.text(68, y + 7, r["label"], 19, INK, yes, w=210)
        p.center(325, y + 7, r["role"], 17, col, yes, 82)
        p.bracket(*[px(float(r[k]) * 100) for k in ("low", "high", "mean")], y, col)
        for x, k in [(853, "mean"), (999, "acc"), (1143, "f1"), (1300, "auc")]:
            p.num(
                x,
                y + 7,
                pct(r[k]) if k != "auc" else f"{float(r[k]):.4f}",
                21 if k == "mean" else 20,
                col if k == "mean" else INK,
                yes or k == "mean",
                127,
            )
        p.rule(y + 23)
    p.foot(
        "与 FBCSP + SVM 相比，Shallow 的平均 BA 高 11.16 个百分点，EEGNet 高 9.98 个百分点。",
        "Shallow 和第二名 CNN-LSTM 只差 0.17 个百分点。56 人用 Shallow 得分更高，51 人用 CNN-LSTM 得分更高，2 人持平。",
    )


PAGES = [
    primary,
    overview,
    shift,
    seconds,
    channels,
    location,
    band,
    recalls,
    stability,
    selection,
    costs,
    compare,
]
TITLES = [
    "三主模型成绩",
    "消融总览",
    "三秒窗后移",
    "独立一秒窗",
    "电极数量",
    "电极位置",
    "频带屏蔽",
    "左右手召回率",
    "分组与个人差异",
    "内层选参",
    "计算开销",
    "十模型横向对比",
]


def build():
    register_fonts()
    REPORT.mkdir(parents=True, exist_ok=True)
    for path, indices in [(FULL, range(1, 13)), (MINI, range(2, 9))]:
        cv = open_pdf(path, "左右手运动想象分类 | " + path.stem)
        cv.pages_count = len(indices)
        for n in indices:
            cv.bookmarkPage("page" + str(n))
            cv.addOutlineEntry(TITLES[n - 1], "page" + str(n), level=0)
            PAGES[n - 1](cv)
        cv.save()
        with fitz.open(path) as pdf:
            check(len(pdf) == len(indices) and len(pdf.get_toc()) == len(indices), path.name)
            for ix, (n, page) in enumerate(zip(indices, pdf)):
                text = page.get_text()
                check(
                    "\ufffd" not in text and "Shallow" in text and "EEGNet" in text and "FBCSP" in text,
                    ("Names", n),
                )
                check((n == 12) == ("CNN" in text), "Appendix only")
                if path == FULL:
                    page.get_pixmap(matrix=fitz.Matrix(16 / 9, 16 / 9), alpha=False).save(filename(n))
        print("PDF written", path.name, len(indices), "pages", flush=True)


if __name__ == "__main__":
    build()
