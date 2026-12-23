"""Plot complete outer-test pairs, keeping fixed and refitted networks separate."""
import argparse

from _report import HERE, BLUE, PINK, GREEN, GRAY, INK, plt, pd, save

LABELS = {"A1": "去对数", "A2": "平方换成 ReLU 并去对数", "A3": "电极等权平均", "A4": "关闭 Dropout"}


def plot(mode):
    path = HERE.parent / "shallow_study" / "outputs" / mode / "all-all" / "subjects.csv"
    if not path.exists():
        raise SystemExit(f"请先运行 python -m experiments.shallow_study.run --mode {mode}")
    data = pd.read_csv(path, index_col="subject") * 100
    keys = list(LABELS)[:3 if mode == "fixed" else 4]
    if (list(data) != ["A0", *keys] or len(data) != 109 or not data.index.is_unique
            or not ((data >= 0) & (data <= 100)).all().all()):
        raise ValueError(f"需要完整的 109 人配对 BA 表：{path}")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    colors = [BLUE, PINK, GREEN, GRAY]
    baseline = data.A0.mean()
    left.axvline(baseline, ls="--", color=INK, lw=1)
    right.axvline(0, ls="--", color=INK, lw=1)
    for i, key in enumerate(keys):
        mean = data[key].mean()
        delta = data[key] - data.A0
        left.plot([baseline, mean], [i, i], lw=3, color=colors[i])
        left.scatter(mean, i, color=colors[i], s=65, zorder=3)
        left.annotate(f"{mean:.2f}%", (mean, i), xytext=(0, 10),
                      textcoords="offset points", ha="center")
        right.boxplot(delta, positions=[i], orientation="horizontal", widths=.42, patch_artist=True,
                      boxprops={"facecolor": colors[i], "alpha": .6},
                      medianprops={"color": INK}, flierprops={"markersize": 3})
        right.scatter(delta.mean(), i, marker="D", color=INK, s=28, zorder=4)
    for ax in (left, right):
        ax.set_ylim(len(keys)-.45, -.65)
        ax.set_yticks(range(len(keys)), [f"{k}  {LABELS[k]}" for k in keys])
        ax.grid(axis="y", visible=False)
        ax.margins(x=.2)
    right.set_yticks(range(len(keys)), [f"{k}  {data[k].mean()-baseline:+.2f}" for k in keys])
    left.set(title=f"逐人平均 BA   |   A0 完整网络 {baseline:.2f}%", xlabel="平衡准确率（%）")
    right.set(title="逐人配对差值   |   菱形为均值", xlabel="变体 − A0（百分点）")
    title = "固定权重干预" if mode == "fixed" else "变体重新训练"
    fig.suptitle(f"ShallowFBCSPNet   /   {title}   ·   109 名被试", weight="bold")
    save(fig, f"14-shallow-{mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fixed", "retrain"], default="fixed")
    plot(parser.parse_args().mode)
