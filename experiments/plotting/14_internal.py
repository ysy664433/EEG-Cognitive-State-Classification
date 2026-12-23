"""第一轮五折。点为逐人配对差值的均值，横线为 95% 自助区间。"""
from _report import INK, PALETTE, ROOT, export, names, pd

data = pd.read_csv(ROOT / "data/internal/summary.csv")
data["name"] = names(data.model)


def draw(ax, key):
    d = data[(data.model == key) & (data.condition != "base")].sort_values("delta")
    model = d.name.iloc[0]
    color = PALETTE[model]
    ax.axvline(0, color=INK, ls="--", lw=1)
    for i, row in enumerate(d.itertuples()):
        x = row.delta * 100
        err = [[x - row.low * 100], [row.high * 100 - x]]
        ax.errorbar(x, i, xerr=err, fmt="o", color=color, ms=6, lw=1.7, capsize=3)
        ax.text(1.03, i, f"{x:+.2f}", transform=ax.get_yaxis_transform(),
                fontsize=10, va="center", color=INK)
    ax.set_yticks(range(len(d)), d.label, fontsize=10)
    ax.tick_params(axis="y", pad=16)
    ax.set_xticks([-30, -20, -10, 0])
    ax.set(xlim=(-31, 4), ylim=(len(d) - .5, -.5), xlabel="BA 变化及 95% 区间（百分点）")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{model}   |   第一轮基准 {d.base_ba.iloc[0]:.2%}", pad=14, fontsize=12)


export("14-internal", ["shallow", "eegnet", "fbcsp_svm"], draw, cols=3, size=(5.95, 5.6))
