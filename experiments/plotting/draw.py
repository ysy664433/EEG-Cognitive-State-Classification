"""Build the five tuning summary pages from the repository CSV files."""

import matplotlib
import numpy as np
import pandas as pd
from inputs import OUTPUTS, TUN, D, chinese_font, mapped, pct

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

OUT = OUTPUTS / "tuning"
CJK = chinese_font()
plt.rcParams.update(
    {
        "font.family": CJK,
        "axes.unicode_minus": False,
        "font.size": 15,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)
INK = "#112f46"
SLATE = "#4a687d"
LIGHT = "#d5e2e9"
GRID = "#deeaef"
TEAL = "#006e66"
BLUE = "#245e9f"
AMBER = "#9c5418"
CORAL = "#ba4e20"
names = ["ShallowFBCSPNet", "EEGNet"]
S, E, F = [pd.read_csv(TUN / "data" / f"{n}.csv") for n in ("shallow", "eegnet", "fbcsp")]
nets = [S, E]


def txt(fig, x, y, s, size=15, color=INK, bold=False, align="left", **kw):
    return fig.text(
        x,
        y,
        s,
        ha=align,
        va="center",
        fontsize=size,
        color=color,
        fontweight="bold" if bold else "normal",
        **kw,
    )


def rule(fig, x1, y1, x2, y2, c=LIGHT, w=1, **kw):
    fig.add_artist(
        Line2D(
            [x1, x2], [y1, y2], color=c, linewidth=w, transform=fig.transFigure, solid_capstyle="butt", **kw
        )
    )


def begin(title, sub, tag):
    fig = plt.figure(figsize=(16, 9), dpi=160)
    rule(fig, 0.0415, 0.937, 0.0415, 0.96, TEAL, 4)
    txt(fig, 0.054, 0.949, "左右手运动想象分类", 15, TEAL, True)
    txt(fig, 0.198, 0.949, "EEGMMIDB", 14, SLATE, True)
    txt(fig, 0.958, 0.949, tag, 15, SLATE, False, "right")
    txt(fig, 0.04, 0.88, title, 29, INK, True)
    txt(fig, 0.041, 0.815, sub, 15, SLATE)
    return fig


def end(fig, n, key, main, foot):
    rule(fig, 0.041, 0.122, 0.958, 0.122)
    txt(fig, 0.041, 0.087, main, 16, INK, True)
    txt(fig, 0.041, 0.042, foot, 13, SLATE)
    txt(fig, 0.957, 0.064, "调参  /  " + f"{n:02d}", 15, TEAL, True, "right")
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for t in fig.texts:
        box = t.get_window_extent(rend)
        if box.x0 < 0 or box.x1 > 2560 or box.y0 < 0 or box.y1 > 1440:
            raise ValueError("Title outside drawing: " + t.get_text())
    stem = f"{n:02d}-{key}.png"
    fig.savefig(OUT / stem, dpi=160, metadata={"Software": "Matplotlib"})
    plt.close(fig)
    print("OK", stem)


def axes(fig, rect, ylim, ticks, fmt, xt=True):
    ax = fig.add_axes(rect)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(LIGHT)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.92)
    ax.tick_params(axis="both", colors=SLATE, length=0, labelsize=12.7, pad=6)
    ax.set_xlim(1, 100)
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks, [fmt(t) for t in ticks])
    ax.set_xticks([1, 20, 40, 60, 80, 100], ["1", "20", "40", "60", "80", "100"] if xt else [])
    return ax


def keyline(fig, x, y, c, lab, style="-", lw=2.5):
    rule(fig, x, y, x + 0.025, y, c, lw, linestyle=style)
    txt(fig, x + 0.031, y, lab, 14, SLATE)


def selected(d):
    return d.merge(
        d.loc[d.selected == 1, ["split", "candidate"]], on=["split", "candidate"], validate="many_to_one"
    )


def training():
    fig = begin(
        "训练时间越长，验证表现就越好吗？",
        "每个外层划分都取各自入选的配置，保留完整的 100 轮内层记录。下图对 15 个划分等权平均，未做平滑。",
        "三轮五折    /    内层训练与验证",
    )
    keyline(fig, 0.681, 0.752, BLUE, "训练集")
    keyline(fig, 0.806, 0.752, CORAL, "验证集")
    txt(fig, 0.041, 0.752, "上排为试次准确率，下排为交叉熵损失", 15, SLATE, True)
    for i, d in enumerate(nets):
        x = 0.08 + 0.474 * i
        a = selected(d).groupby("epoch").mean(numeric_only=True)
        txt(fig, x, 0.696, names[i], 18, INK, True)
        for k, (field, y, ylim, yticks) in enumerate(
            [
                ("accuracy", 0.47, (0.46, 1.00), [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
                ("loss", 0.197, (0.10, 1.41), [0.2, 0.5, 0.8, 1.1, 1.4]),
            ]
        ):
            ax = axes(
                fig,
                [x, y, 0.365, 0.193],
                ylim,
                yticks,
                (lambda t: f"{t:.0%}") if k == 0 else (lambda t: f"{t:.1f}"),
            )
            for metric, c in [("train", BLUE), ("val", CORAL)]:
                vals = a[metric + "_" + field]
                ax.plot(a.index, vals, color=c, lw=2.25)
                v = vals.iloc[-1]
                ax.scatter(100, v, fc=c, ec="white", s=52, zorder=5, clip_on=False)
                dy = (
                    (0.024 if metric == "train" else -0.024)
                    if i == 1 and k == 0
                    else ((-0.036 if metric == "train" else 0.035) if i == 1 else 0.0)
                )
                ax.text(
                    103,
                    v + dy,
                    (f"{v:.1%}" if k == 0 else f"{v:.2f}"),
                    ha="left",
                    va="center",
                    fontsize=13.4,
                    fontweight="bold",
                    color=c,
                    clip_on=False,
                )
            if k:
                txt(fig, x + 0.1825, 0.148, "训练轮数", 12.3, SLATE, False, "center")
    end(
        fig,
        2,
        "training",
        "Shallow 在第 50 至 100 轮间，平均训练准确率从 91.0% 升至 94.3%，验证准确率只从 75.4% 升至 76.2%。",
        "训练统计来自更新中的小批次，验证在每轮结束后进行。选参使用逐人平衡准确率（BA），这里展示的是普通准确率。",
    )


def candidates():
    fig = begin(
        "四组参数各训练 100 轮，怎么选出最终配置？",
        "先留出 22 人做外层测试。其余 87 人分成三组，每次用 58 人训练、29 人验证，再汇总同一轮的逐人平衡准确率（BA）。",
        "第一轮第一折    /    内层三折验证",
    )
    colors = ["#5480b0", TEAL, "#c07739", "#8674ac"]
    dashes = ["-", "-", (0, (4, 1.5)), (0, (1.7, 1.3))]
    for i, d in enumerate(nets):
        x = 0.079 + 0.462 * i
        sub = d[d.split == "r1f1"]
        win = sub[sub.selected == 1].iloc[0]
        peak = sub.loc[sub.groupby("candidate").val_subject_ba.idxmax()]
        assert win.candidate == 1
        txt(fig, x - 0.027, 0.746, names[i], 18.3, INK, True)
        txt(
            fig,
            x + 0.395,
            0.746,
            f"选中第 {int(win.epoch)} 轮   {win.val_subject_ba:.2%}",
            16.7,
            TEAL,
            True,
            "right",
        )
        ax = axes(
            fig,
            [x, 0.434, 0.390, 0.257],
            (0.48, 0.805),
            [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8],
            lambda t: f"{t:.0%}",
        )
        for j in [2, 3, 0, 1]:
            part = sub[sub.candidate == j]
            ax.plot(
                part.epoch,
                part.val_subject_ba,
                color=colors[j],
                lw=2.1 if j == 1 else 1.25,
                alpha=1 if j == 1 else 0.82,
                linestyle=dashes[j],
            )
        ax.vlines(win.epoch, 0.48, win.val_subject_ba, linestyles=(0, (3, 3)), color=TEAL, lw=1.3, alpha=0.8)
        ax.scatter(
            win.epoch, win.val_subject_ba, s=112, facecolor=TEAL, edgecolor="white", linewidth=2.1, zorder=6
        )
        txt(fig, x + 0.195, 0.375, "训练轮数", 12.4, SLATE, False, "center")
        tx = x - 0.025
        xpos = [tx + 0.036, tx + 0.205, tx + 0.302, tx + 0.418]
        for k, t in enumerate(
            ["时间核 / 池化窗 / 步长" if i == 0 else "时间卷积核长度", "学习率", "峰值轮次", "验证 BA 峰值"]
        ):
            txt(fig, xpos[k], 0.324, t, 12.6, SLATE, True, "left" if k == 0 else "right")
        rule(fig, tx, 0.302, tx + 0.421, 0.302)
        for j, row in enumerate(peak.itertuples()):
            assert row.candidate == j
            yy = 0.281 - j * 0.0407
            style = colors[j]
            if j == 1:
                fig.add_artist(
                    Rectangle(
                        (tx - 0.004, yy - 0.019),
                        0.429,
                        0.038,
                        transform=fig.transFigure,
                        color="#e4f4f1",
                        lw=0,
                        zorder=-1,
                    )
                )
            rule(fig, tx, yy, tx + 0.026, yy, style, 2.5, linestyle=dashes[j])
            vals = [
                f"{row.time} / {row.pool} / {row.stride}" if i == 0 else f"{row.time} 点",
                f"{row.lr:g}",
                f"{row.epoch}",
                f"{row.val_subject_ba:.2%}",
            ]
            for k, t in enumerate(vals):
                txt(fig, xpos[k], yy, t, 14.3, TEAL if j == 1 else INK, j == 1, "left" if k == 0 else "right")
    end(
        fig,
        1,
        "selection",
        "这一折选中 Shallow 第 76 轮和 EEGNet 第 89 轮。确定配置后，用全部 87 人从头训练，再评估留出的 22 人。",
        "深绿色标出入选配置与轮次。其余 14 个外层划分各自选参。图中分数只用于选参，外层测试成绩另行统计。",
    )


def svm():
    fig = begin(
        "FBCSP + SVM 的 120 组参数，哪一组得分最高？",
        "每格是内层三折的逐人平衡准确率（%，颜色越深越高）。每列改变惩罚参数 C，每行改变各频带的 CSP 分量数。",
        "第一轮第一折    /    参数搜索",
    )
    sub = F[F.split == "r1f1"]
    bnames = ["常用四频带", "等宽九频带", "运动相关三频带"]
    base = ["standard", "equal4", "motor"]
    cmap = LinearSegmentedColormap.from_list(
        "bluegreen",
        [
            (0, "#f2f6fa"),
            (0.56, "#dfedf3"),
            (0.75, "#b9dfdf"),
            (0.83, "#8fcfc9"),
            (0.95, "#186c67"),
            (1, "#004b45"),
        ],
    )
    cw = 0.0508
    ch = 0.051
    x0 = 0.147
    gap = 0.286
    for i, label in enumerate(bnames):
        left = x0 + i * gap
        txt(fig, left + cw * 2.5, 0.746, label, 17.8, INK, True, "center")
        for k, kern in enumerate(["linear", "rbf"]):
            y0 = 0.643 - 0.294 * k
            if i == 0:
                txt(fig, 0.04, y0 - ch * 1.06, ("线性核" if k == 0 else "RBF 核"), 15.8, INK, True)
                txt(fig, 0.04, y0 - ch * 2.02, "分量数 →", 12.2, SLATE)
            for j, c in enumerate([0.01, 0.1, 1.0, 10.0, 100.0]):
                x = left + j * cw
                cx = x + cw / 2
                txt(fig, cx, y0 + 0.049, f"{c:g}", 13.2, SLATE, True, "center")
                if j == 0:
                    txt(fig, left - 0.012, y0 + 0.049, "C", 13, SLATE, True, "center")
                for k2, m in enumerate([2, 4, 6, 8]):
                    y = y0 - ch * k2
                    if not j:
                        txt(fig, left - 0.012, y, f"{m}", 13.5, SLATE, True, "center")
                    rec = sub[
                        (sub.bank == base[i]) & (sub.kernel == kern) & (sub.components == m) & (sub.C == c)
                    ]
                    assert len(rec) == 1
                    b = rec.iloc[0].val_subject_ba
                    win = rec.iloc[0].selected == 1
                    q = (b - 0.5) / 0.17
                    col = cmap(min(1, max(0, q)))
                    fig.add_artist(
                        Rectangle(
                            (x + 0.0006, y - ch * 0.483),
                            cw - 0.00125,
                            ch * 0.951,
                            transform=fig.transFigure,
                            fc=col,
                            ec="none",
                            lw=0,
                            zorder=-1,
                        )
                    )
                    if win:
                        fig.add_artist(
                            Rectangle(
                                (x + 0.0013, y - ch * 0.44),
                                cw - 0.0026,
                                ch * 0.88,
                                transform=fig.transFigure,
                                fc="none",
                                ec="#ffb037",
                                lw=3.1,
                            )
                        )
                    rgb = np.array(col[:3])
                    light = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) @ [
                        0.2126,
                        0.7152,
                        0.0722,
                    ]
                    txt(
                        fig,
                        cx,
                        y,
                        f"{b * 100:.2f}",
                        13,
                        "#ffffff" if light < 0.182 else "#051925",
                        win,
                        "center",
                    )
    end(
        fig,
        3,
        "fbcsp",
        "橙框标出入选配置。常用四频带、每带 2 个分量、线性核、C = 1，内层验证 BA 为 66.44%。",
        "部分分数显示到两位小数后相同。其余参数固定时，C = 1 和 C = 100 分别为 66.4449% 和 66.4437%，分差很小。",
    )


def overview():
    fig = begin(
        "换一批训练对象，选出的参数还一样吗？",
        "每列代表一个外层划分。表内只列出在该划分的训练人员中完成三折验证后选定的参数，测试人员不参与选择。",
        "三轮五折    /    共 45 次选参",
    )
    a, b, f = [d[d.selected == 1].sort_values("split").reset_index(drop=True) for d in [S, E, F]]
    assert a.split.tolist() == b.split.tolist() == f.split.tolist()
    x0 = 0.222
    step = 0.0476
    gap = 0.011
    xs = [x0 + (j + 0.5) * step + gap * (j // 5) for j in range(15)]
    for p in range(3):
        txt(fig, xs[2 + 5 * p], 0.747, "第 " + str(p + 1) + " 轮", 16.5, INK, True, "center")
        rule(fig, xs[5 * p] - step * 0.48, 0.716, xs[5 * p + 4] + step * 0.48, 0.716)
        for j in range(5):
            txt(fig, xs[5 * p + j], 0.69, f"{j + 1} 折", 12.3, SLATE, False, "center")
    sets = [
        (
            "ShallowFBCSPNet",
            TEAL,
            "#e6f3ef",
            0.641,
            a,
            "全部选中 16 / 48 / 10 点的卷积与池化设置，训练轮数中位数为 76。",
        ),
        ("EEGNet", BLUE, "#e7f0f8", 0.475, b, "全部选中 40 点时间卷积核，训练轮数中位数为 89。"),
        (
            "FBCSP + SVM",
            AMBER,
            "#fcf1e5",
            0.309,
            f,
            "11 次选中常用四频带，14 次选中线性核。下表的分量数指每个频带的 CSP 分量数。",
        ),
    ]
    for i, (title, col, bg, y, d, label) in enumerate(sets):
        rule(fig, 0.043, y - 0.012, 0.043, y + 0.013, col, 3)
        txt(fig, 0.054, y, title, 15.5, col, True)
        txt(fig, x0, y, label, 13.3, SLATE)
        rows = (
            [("学习率", [f"{v:g}" for v in d.lr]), ("训练轮数", [str(v) for v in d.epoch])]
            if i < 2
            else [
                ("频带组合", [{"standard": "常用", "equal4": "等宽", "motor": "运动"}[v] for v in d.bank]),
                (
                    "分量数 / 核函数",
                    [
                        str(q) + " / " + ("线性" if w == "linear" else "RBF")
                        for q, w in zip(d.components, d.kernel)
                    ],
                ),
                ("惩罚参数 C", [f"{v:g}" for v in d.C]),
            ]
        )
        for k, (key, values) in enumerate(rows):
            cy = y - 0.046 - 0.043 * k
            txt(fig, 0.054, cy, key, 13.2, SLATE)
            for j, v in enumerate(values):
                fg = col
                face = (
                    bg
                    if ((k == 0 and (i == 2 or v == ("0.0003" if i == 0 else "0.002"))) or (k != 0 and i < 2))
                    else "#f4f7f9"
                )
                if k == 0 and i < 2 and face != bg:
                    fg = INK
                fig.add_artist(
                    Rectangle(
                        (xs[j] - step * 0.485, cy - 0.0196),
                        step * 0.97,
                        0.0392,
                        transform=fig.transFigure,
                        fc=face,
                        ec="none",
                        lw=0,
                        zorder=-1,
                    )
                )
                txt(fig, xs[j], cy, v, 12.7 if (i != 2 or k != 1) else 11.8, fg, k == 1 and i < 2, "center")
    end(
        fig,
        4,
        "folds",
        "Shallow 的训练轮数为 45–100，EEGNet 为 64–100。两个网络各有 1 次选到训练上限 100 轮。",
        "Shallow 的三个数依次为时间核长度、池化窗长度和步长。三个值同时改变，不能把分差归给其中一个参数。",
    )


def test_results():
    q = pd.read_csv(TUN / "data/test_by_split.csv")
    summary = mapped(D / "main/models.csv", "model")
    order = names + ["FBCSP_SVM"]
    fig = begin(
        "选好参数以后，怎样算出 77.62%？",
        "用第一轮第一折演示从验证到测试的过程，再看全部 109 人的三轮结果。训练种子改变网络的初始化和小批次顺序。",
        "三轮五折    /    外层测试",
    )
    txt(fig, 0.042, 0.744, "第一轮第一折", 18, INK, True)
    txt(
        fig,
        0.206,
        0.744,
        "用 87 人选定配置并从头重训。测试只看另外 22 人，每个网络使用 3 个种子。",
        15,
        SLATE,
    )
    txt(fig, 0.042, 0.448, "三轮完整测试", 18, INK, True)
    txt(
        fig,
        0.206,
        0.448,
        "每轮分五折，所有人轮流进入测试组。先在同一个人内平均，再对 109 人等权平均。",
        15,
        SLATE,
    )
    labels = ["ShallowFBCSPNet", "EEGNet", "FBCSP + SVM"]
    for row in (0, 1):
        top = 0.678 - 0.296 * row
        titles = (
            ["主模型", "内层验证 BA", "外测 · 种子 113", "外测 · 种子 227", "外测 · 种子 349", "该折测试 BA"]
            if row == 0
            else ["主模型", "第一轮 BA", "第二轮 BA", "第三轮 BA", "三轮平均 BA", "95% 描述区间"]
        )
        positions = (
            [0.043, 0.341, 0.498, 0.65, 0.801, 0.954]
            if row == 0
            else [0.043, 0.315, 0.45, 0.578, 0.74, 0.954]
        )
        for j, (label, x) in enumerate(zip(titles, positions)):
            txt(fig, x, top, label, 14.7, SLATE, True, "left" if not j else "right")
        rule(fig, 0.042, top - 0.027, 0.956, top - 0.027)
        for i, (m, d, co) in enumerate(zip(order, [S, E, F], [TEAL, BLUE, AMBER])):
            y = top - 0.058 - i * 0.055
            if row == 0:
                one = q[(q["model"] == m) & (q.split == "r1f1")]
                valid = d[(d.split == "r1f1") & (d.selected == 1)].val_subject_ba.iat[0]
                byseed = one.set_index("seed").subject_ba.to_dict()
                vals = (
                    [labels[i], f"{valid:.2%}"]
                    + [f"{byseed[t]:.2%}" if t in byseed else "—" for t in [113, 227, 349]]
                    + [f"{one.subject_ba.mean():.2%}"]
                )
            else:
                qq = q[q["model"] == m]
                av = [np.average(part.subject_ba, weights=part.people) for _, part in qq.groupby("repeat")]
                band = f"{pct(summary[m]['low'])} – {pct(summary[m]['high'])}"
                vals = [labels[i]] + [f"{v:.2%}" for v in av] + [f"{np.mean(av):.2%}", band]
            for j, (x, v) in enumerate(zip(positions, vals)):
                focus = j == (5 if row == 0 else 4)
                txt(
                    fig,
                    x,
                    y,
                    v,
                    16.0 if j != 5 or row == 0 else 14.4,
                    co if (j == 0 or focus) else INK,
                    j == 0 or focus,
                    "left" if not j else "right",
                )
            rule(fig, 0.042, y - 0.028, 0.956, y - 0.028, "#dae6ec", 0.72)
    end(
        fig,
        5,
        "test",
        "Shallow 的 76.99% 用来选参，78.56% 是该折测试成绩，77.62% 才是三轮汇总后的逐人平均 BA。",
        "FBCSP + SVM 每折拟合一次。区间基于 109 人重采样，描述已有模型下的个体差异。三轮划分使用同一批人。",
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    training()
    test_results()
    svm()
    overview()
    candidates()
