"""复算最佳权重并绘图。项目根目录执行 python -m tools.plot_ablation"""
import csv
from shutil import copy2
from ablation import BASE, OUT, NAMES
from cross_validate import read, write, samples, Predictor, PARAMS, MODEL, torch, np, m
from tools import plot
from tools.style import panels, BLUE, ORANGE, save

LABELS = ["Full model", "No log", "ReLU + mean", "Channel mean", "No dropout"]
CN = ["完整模型", "去掉 Log", "ReLU + 平均池化", "电极等权平均", "关闭 Dropout"]


def report():
    torch.set_num_threads(6)
    control = OUT/"A0_full"
    control.mkdir(parents=True,exist_ok=True)
    for file in ("run.json","history.csv","best.pth"):
        copy2(BASE/file,control/file)
    ref = read(control/"run.json")
    (x,y,_),subjects = samples(ref["val_ids"])
    rows = []
    fig,(a,b) = panels(["Validation balanced accuracy", "Change from full model"])
    for i,(key,name) in enumerate(NAMES.items()):
        folder = OUT/(key+"_"+name)
        info = read(folder/"run.json")
        expected = MODEL.copy()
        if i:
            expected["ablation"] = key
        if key=="A4":
            expected["drop_prob"] = 0.
        assert info["model"]==expected and info["train"]==PARAMS
        assert all(info[k]==ref[k] for k in ("train_ids","val_ids","train_n","val_n"))
        net = Predictor(folder/"best.pth")
        assert net.info["model"]==expected
        pred,p = net.predict(x)
        scores = dict(accuracy=m.accuracy_score(y,pred),balanced_accuracy=m.balanced_accuracy_score(y,pred),
                      precision=m.precision_score(y,pred,average="macro",zero_division=0),
                      recall=m.recall_score(y,pred,average="macro",zero_division=0),
                      f1=m.f1_score(y,pred,average="macro"),roc_auc=m.roc_auc_score(y,p[:,1]))
        history = np.genfromtxt(folder/"history.csv",delimiter=",",names=True)
        epoch = info["best_epoch"]
        ba = scores["balanced_accuracy"]
        assert epoch==history["val_balanced_accuracy"].argmax()+1
        assert abs(ba-info["best_val_ba"])<1e-8
        if not i:
            baseline = ba
            with np.load(BASE/"val_predictions.npz") as old:
                assert np.array_equal(old["pred"],pred) and np.array_equal(old["subjects"],subjects)
        delta = 100*(ba-baseline)
        rows.append(dict(group=key,variant=name,parameters=info["parameters"],epoch=epoch,
                         epochs_run=len(history),train_accuracy=history["train_accuracy"][epoch-1],
                         **scores,delta_pp=delta,seconds=info["training_seconds"]))
        np.savez(folder/"val_predictions.npz",y=y,pred=pred,prob=p,subjects=subjects)
        write(folder/"val_metrics.json",scores)
        title = f"{key}  {LABELS[i]}   /   R1 F1 Inner 1   /   Seed 42   /   Epoch {epoch}"
        (folder/"figure_label.txt").write_text(title,encoding="utf-8")
        plot.history(folder,folder/"figures",info)
        plot.performance(folder,folder/"figures",info,validation=True)
        color = ORANGE if not i else BLUE
        a.plot(history["epoch"],100*history["val_balanced_accuracy"],label=key,color=ORANGE if not i else [None,BLUE,"#369886","#8056a1","#55616b"][i],lw=1)
        b.plot([0,delta],[i,i],color=color,lw=2)
        b.scatter(delta,i,color=color,s=22,zorder=3)
        b.annotate(f"{delta:+.2f}",(delta,i),xytext=(6,0),textcoords="offset points",va="center",fontsize=7)
        print(key,ba,flush=True)
    a.set(xlabel="Epoch",ylabel="Balanced accuracy (%)")
    a.legend(ncol=3,loc="lower right")
    b.axvline(0,color="0.65",lw=.8,ls="--")
    b.set(yticks=range(5),yticklabels=[f"A{i}  {s}" for i,s in enumerate(LABELS)],
          xlabel="Difference (percentage points)",ylim=(4.6,-.6))
    b.margins(x=.28)
    fig.suptitle("ShallowFBCSPNet   /   R1 F1 Inner 1 validation   /   Seed 42",fontsize=10)
    save(fig,OUT/"figures","comparison")
    with (OUT/"summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# ShallowFBCSPNet 结构消融初筛","",
             "固定 02 组参数与第 1 次重复、第 1 外层折、第 1 内层划分。58 人 2,601 段训练，29 人 1,329 段验证。A0 复用原交叉验证内层权重，四个变体各从头训练一次。未使用外层测试集。","",
             "Adam，学习率 0.0005，权重衰减 0.0001，批量 64，核长 25，种子 42。最多 100 轮，连续 15 轮未改善则停止。取验证平衡准确率（BA）首次最高时的权重，重新加载复算。","",
             "|组别|参数量|最佳轮/总轮|准确率|BA|相对 A0（百分点）|宏 F1|AUC|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i,r in enumerate(rows):
        lines.append("|[{group} {cn}]({group}_{variant}/figures/val_classification.png)|{parameters:,}|[{epoch}/{epochs_run}]({group}_{variant}/figures/training.png)|{accuracy:.2%}|{balanced_accuracy:.2%}|{delta_pp:+.2f}|{f1:.2%}|{roc_auc:.4f}|".format(cn=CN[i],**r))
    lines += ["","![验证结果](figures/comparison.png)","",
              "A1 保留平方与平均池化。A2 同时替换平方并去掉对数，可与 A1 对比激活方式。A3 各电极共享时间核，固定等权平均，同时取消了时间滤波器间的可学习混合，参数量随之下降。A4 仅将 Dropout 设为 0。","",
              "同一验证集用于选轮和比较，差值只描述这一次初筛。训练准确率为训练模式下整轮在线统计，受到 Dropout 等影响。没有重复训练，无法估计跨种子波动。","",
              "在项目根目录运行 python ablation.py 训练缺失组并生成结果。运行 python -m tools.plot_ablation 可单独复算并绘图。"]
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    report()
