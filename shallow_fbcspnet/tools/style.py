"""统一图形样式。修改这里即可调整整套图的颜色、尺寸和导出精度。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK = "#276795", "#C45B28", "#223341"
WIDTH = 180 / 25.4  # 双栏宽度，毫米换算为英寸
DPI = 350
plt.rcParams.update({
    "font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
    "font.size":8, "axes.titlesize":9, "axes.titleweight":"bold",
    "axes.spines.top":False, "axes.spines.right":False,
    "axes.linewidth":0.65, "axes.edgecolor":INK, "text.color":INK,
    "lines.linewidth":1.4, "legend.frameon":False, "legend.fontsize":7,
    "pdf.fonttype":42, "xtick.labelsize":7, "ytick.labelsize":7,
})


def panels(titles, rows=1):
    fig, axes = plt.subplots(rows, 2, figsize=(WIDTH, 2.55*rows), layout="constrained")
    for letter, ax, title in zip("abcd", axes.flat, titles):
        ax.set_title(f"{letter}    {title}", loc="left", pad=9)
    return fig, axes.ravel()


def save(fig, folder, name):
    folder.mkdir(exist_ok=True, parents=True)
    caption = folder.parent / "figure_label.txt"
    if caption.is_file():
        fig.suptitle(caption.read_text(encoding="utf-8").strip(), fontsize=9, color=INK, weight="bold")
    if folder.parent.name.startswith("demo_"):
        fig.suptitle("SIMULATED DATA   /   Pipeline check only", fontsize=8, color=ORANGE)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=DPI, facecolor="white")
    plt.close(fig)
