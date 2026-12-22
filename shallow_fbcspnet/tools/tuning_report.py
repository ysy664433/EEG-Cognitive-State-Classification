"""从每个最优权重重新验证，输出独立图表和汇总。仅读取内层验证集。"""
import argparse
import csv
import json
import time
import numpy as np
from sklearn import metrics as m
from tune import ROOT, DATA, CASES, read
from predict import Predictor
from . import plot
from .style import panels, save, BLUE, ORANGE


def evaluate(name, x, y):
    out = ROOT / name
    info = read(out / "run.json")
    t, p = info["train"], info["model"]
    with (out / "history.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    epoch = max(rows, key=lambda row: float(row["val_balanced_accuracy"]))
    predictor = Predictor(out / "best.pth")
    assert int(epoch["epoch"]) == info["best_epoch"] == predictor.info["best_epoch"]
    pred, prob = predictor.predict(x)
    precision, recall, f1, _ = m.precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    result = dict(accuracy=m.accuracy_score(y,pred), precision=precision, recall=recall,
                  f1=f1, balanced_accuracy=m.balanced_accuracy_score(y,pred),
                  roc_auc=m.roc_auc_score(y,prob[:,1]))
    assert abs(result["balanced_accuracy"]-info["best_val_ba"]) < 1e-8
    assert abs(result["accuracy"]-float(epoch["val_accuracy"])) < 1e-8
    np.savez(out/"val_predictions.npz", y=y, pred=pred, prob=prob)
    (out/"val_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    label = (f"{name[:2]}   /   LR {t['lr']}     Batch {t['batch_size']}     "
             f"Dropout {p['drop_prob']}     Kernel {p['filter_time_length']}     "
             f"Epoch {info['best_epoch']}   /   Validation")
    (out/"figure_label.txt").write_text(label, encoding="utf-8")
    change = next(iter(CASES[name]), "baseline")
    summary = dict(run=name, changed=change, lr=t["lr"], batch_size=t["batch_size"],
                   dropout=p["drop_prob"], kernel=p["filter_time_length"],
                   best_epoch=info["best_epoch"], epochs=info["epochs_run"],
                   train_accuracy=float(epoch["train_accuracy"]), val_loss=float(epoch["val_loss"]),
                   **result, seconds=round(info["training_seconds"],2), parameters=info["parameters"])
    folder = out / "figures"
    plot.architecture(folder, p)
    plot.history(out, folder, info)
    plot.filters(out, folder, info)
    plot.performance(out, folder, info, validation=True)
    (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(name, label, result["balanced_accuracy"], flush=True)


def compare(rows):
    base = rows[0]["balanced_accuracy"]
    for row in rows:
        row["delta_pp"] = round(100*(row["balanced_accuracy"]-base),4)
    with (ROOT/"summary.csv").open("w",newline="",encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    winner = max(rows,key=lambda r:r["balanced_accuracy"])
    doc = ["# ShallowFBCSPNet · 第一轮单因素调优", "",
           f"已完成 {len(rows)}/{len(CASES)} 组。当前验证集平衡准确率最高的是 [{winner['run']}]({winner['run']}/figures/training.png)，为 {winner['balanced_accuracy']:.2%}。",
           "", "所有实验使用 r1f1 的第一个内层划分，训练 58 人、验证 29 人，随机种子 42。00 复用基准，其他组每次只改变加粗的一项。按验证集平衡准确率选轮次，连续 15 轮未提升时停止，最多 100 轮。各组可能并行运行，耗时不作速度基准。", "",
           "点击编号查看训练曲线，点击分数查看验证集混淆矩阵及 ROC、PR 曲线。差值以基准为参照，单位为百分点。", "",
           "|编号|学习率|批量|Dropout|核长|最佳轮/总轮|训练准确率|验证准确率|验证平衡准确率|差值|宏 F1|ROC-AUC|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    keys = ["lr","batch_size","dropout","kernel"]
    for row in rows:
        name = row["run"]
        values = "|".join(str(row[k]) if row[k]==rows[0][k] else f"**{row[k]}**" for k in keys)
        doc.append(f"|[{name[:2]}]({name}/figures/training.png)|{values}|{row['best_epoch']}/{row['epochs']}|"
                   f"{row['train_accuracy']:.2%}|{row['accuracy']:.2%}|"
                   f"[{row['balanced_accuracy']:.2%}]({name}/figures/val_classification.png)|"
                   f"{row['delta_pp']:+.2f}|{row['f1']:.4f}|{row['roc_auc']:.4f}|")
    doc += ["", "结果仅用于内层初筛。单折、单种子结果不能代表跨折泛化表现，也不能据此断定不同参数的最佳值组合后仍然最优。",
            "", "每个子目录含最优权重 best.pth、逐轮 history.csv、完整参数 run.json、验证指标 val_metrics.json、逐段预测 val_predictions.npz 和 figures 下的四组 PNG/PDF。"]
    if len(rows)==len(CASES):
        fig, axes = panels(["Learning rate","Batch size","Dropout","Temporal kernel length"], 2)
        low = min(r["balanced_accuracy"] for r in rows)*100-1.6
        high = max(r["balanced_accuracy"] for r in rows)*100+2.2
        for ax, k in zip(axes, keys):
            subset = sorted([rows[0]]+[r for r in rows if r[k]!=rows[0][k]],key=lambda r:r[k])
            ax.axhline(base*100,ls="--",color="0.62",lw=.8)
            for i, r in enumerate(subset):
                value = r["balanced_accuracy"]*100
                ax.scatter(i, value, s=24, color=ORANGE if r is rows[0] else BLUE)
                ax.annotate(f"{value:.2f}",(i,value),xytext=(0,7),textcoords="offset points",ha="center")
            ax.set(xticks=range(3),xticklabels=[str(r[k]) for r in subset],xlim=(-.45,2.45),
                   ylim=(low,high),ylabel="Validation balanced accuracy (%)")
        fig.suptitle("First inner fold   /   Orange marks the shared baseline", fontsize=9)
        save(fig,ROOT,"comparison")
        doc.extend(["", "![单因素对比](comparison.png)"])
    (ROOT/"README.md").write_text("\n".join(doc)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--watch",action="store_true")
    parser.add_argument("--refresh",action="store_true")
    args=parser.parse_args()
    with np.load(DATA/"val.npz") as f:
        x,y=f["X"],f["y"]
    last = -1
    while True:
        rows=[]
        for name in CASES:
            out=ROOT/name
            if not (out/"run.json").exists():
                continue
            if args.refresh or not (out/"summary.json").exists():
                evaluate(name,x,y)
            rows.append(read(out/"summary.json"))
        if rows and len(rows)!=last:
            compare(rows)
            last=len(rows)
        args.refresh=False
        if not args.watch or len(rows)==len(CASES):
            break
        time.sleep(10)
