"""Regenerate the fixed-split report with python -m tools.plot_multiseed."""
import csv
import json

from multiseed import OUT, SEEDS, DATA, ROOT, read
from tools.style import panels, save, BLUE, ORANGE, INK
import numpy as np
from scipy.stats import t
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, cohen_kappa_score


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    x = np.asarray(values, dtype=float)
    mean, sd = x.mean(), x.std(ddof=1)
    margin = t.ppf(.975, len(x)-1) * sd / np.sqrt(len(x))
    return dict(mean=mean, sample_sd=sd, ci95_low=mean-margin,
                ci95_high=mean+margin, minimum=x.min(), maximum=x.max())


def report(out=OUT, seeds=SEEDS):
    import torch
    from predict import Predictor
    torch.set_num_threads(6)
    ref = read(ROOT / "02_lr_0.0005/run.json")
    with np.load(DATA / "val.npz", allow_pickle=False) as data:
        x, y, subjects = data["X"], data["y"].reshape(-1), data["subject_ids"].reshape(-1)
    rows, predictions = [], []
    fig, (a,b) = panels(["Validation balanced accuracy", "Validation by epoch"])
    colors = [BLUE, ORANGE, "#298370", "#815594", "#9C7723"]
    for seed, color in zip(seeds, colors, strict=True):
        folder = out / f"seed_{seed}"
        info = read(folder / "run.json")
        if info["train"] != dict(ref["train"], seed=seed):
            raise ValueError(seed)
        for key in ("model","train_ids","val_ids","backend","train_n","val_n"):
            if info[key] != ref[key]:
                raise ValueError(key)
        history = np.genfromtxt(folder/"history.csv", delimiter=",", names=True)
        curve = history["val_balanced_accuracy"]
        best = int(curve.argmax())
        net = Predictor(folder / "best.pth")
        pred, _ = net.predict(x)
        ba = balanced_accuracy_score(y, pred)
        if not (net.info["train"] == info["train"] and
                info["best_epoch"] == best+1 == net.info["best_epoch"] and
                len(curve) == info["epochs_run"] and
                np.allclose([curve[best], info["best_val_ba"]], ba, atol=1e-10, rtol=0)):
            raise ValueError(f"Checkpoint mismatch: {seed}")
        predictions.append(pred)
        rows.append(dict(seed=seed, best_epoch=best+1, epochs_run=len(curve),
                         val_ba=ba, val_accuracy=accuracy_score(y,pred),
                         val_macro_f1=f1_score(y,pred,average="macro"),
                         val_kappa=cohen_kappa_score(y,pred),
                         val_loss=history["val_loss"][best]))
        b.plot(history["epoch"], 100*curve, color=color, lw=.85, label=str(seed))
        b.scatter(best+1, 100*ba, color=color, s=18, edgecolor="white", lw=.5, zorder=4)
    table(out/"results.csv", rows)
    summary = {key:stats([r[key] for r in rows]) for key in rows[0] if key.startswith("val_")}
    table(out/"summary.csv", [dict(metric=k, **v) for k,v in summary.items()])
    p = np.stack(predictions)
    agree = (p == p[0]).all(axis=0)
    table(out/"validation_predictions.csv",
          [dict(index=i, subject=subjects[i], target=y[i],
                **{f"seed_{s}":v for s,v in zip(seeds,p[:,i])}) for i in range(len(y))])
    s = summary["val_ba"]
    a.axhspan(100*s["ci95_low"],100*s["ci95_high"], color=BLUE, alpha=.10)
    a.axhline(100*s["mean"], color=INK, ls="--", lw=.95)
    for r,c in zip(rows,colors):
        value = 100*r["val_ba"]
        a.scatter(r["seed"], value, color=c, s=35, zorder=3)
        a.annotate(f"{value:.2f}", (r["seed"],value), xytext=(0,7),
                   textcoords="offset points", ha="center", fontsize=7)
    a.set(xticks=seeds, xlabel="Training seed", ylabel="Best validation BA (%)",
          xlim=(min(seeds)-.55,max(seeds)+.55))
    a.margins(y=.22)
    a.text(.5,.035,"Dashed line: mean    Shading: 95% t CI",transform=a.transAxes,
           ha="center", fontsize=7)
    b.set(xlabel="Epoch (dots mark selected checkpoints)", ylabel="Validation BA (%)")
    b.legend(ncol=5, loc="lower right", columnspacing=.6, handlelength=1)
    for ax in (a,b):
        ax.grid(axis="y", color=INK, alpha=.1)
    save(fig,out,"seed_stability")
    delta = rows[0]["val_ba"]-ref["best_val_ba"]
    lines = [
        "# 02 组固定人员划分多种子实验", "",
        f"固定 r1f1 / inner1，训练 {len(ref['train_ids'])} 人（{ref['train_n']} 条），验证 {len(ref['val_ids'])} 人（{len(y)} 条）。仅改变训练随机种子。每次从头训练，以验证集平衡准确率（BA）最高的轮次选模，平局取首次。各项指标由该轮权重在验证集上复核，损失取自同轮日志。",
        "", "学习率 0.0005，批量 64，权重衰减 0.0001，Dropout 0.5，时间卷积核长度 25，最多 100 轮，早停耐心 15 轮。", "",
        "| 种子 | 最佳轮 | 总轮数 | BA | 准确率 | Macro F1 | Kappa |",
        "|---|---|---|---|---|---|---|",
        *[f"| {r['seed']} | {r['best_epoch']} | {r['epochs_run']} | {r['val_ba']:.2%} | {r['val_accuracy']:.2%} | {r['val_macro_f1']:.4f} | {r['val_kappa']:.4f} |" for r in rows], "",
        f"验证 BA 均值 {s['mean']:.2%}，样本标准差 {100*s['sample_sd']:.2f} 个百分点，极差 {100*(s['maximum']-s['minimum']):.2f} 个百分点。种子 42 与原 02 组的 BA 相差 {100*delta:+.4f} 个百分点。",
        "", f"五个模型对 {agree.sum()}/{len(y)} 条验证样本的预测一致（{agree.mean():.2%}）。一致率包含共同误判。",
        "", f"均值的近似 95% t 置信区间为 {s['ci95_low']:.2%} 至 {s['ci95_high']:.2%}（自由度 4）。仅描述固定数据和选模规则下的训练随机性。验证集参与调参、早停和选模，不能据此估计新受试者的泛化区间。",
        "", "在项目根目录运行 python multiseed.py 可补跑缺失实验。运行 python -m tools.plot_multiseed 可单独复核权重、生成表格和图。各 seed 目录包含权重、训练记录和人员名单。CSV 中准确率等按小数保存，预测标签 0 为左手，1 为右手。"]
    (out/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    report()
