"""按折核对样本身份、重算指标并更新汇总表。"""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
from sklearn import metrics as m
import config as cfg
from .style import save, plt, BLUE, ORANGE, WIDTH

ROOT = cfg.OUTPUT / "cv_02"
FIELDS = ["accuracy","balanced_accuracy","precision","recall","f1","roc_auc"]


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def table(name, rows):
    if not rows:
        return
    with (ROOT/name).open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metrics(y, pred, prob):
    pr,re,f1,_=m.precision_recall_fscore_support(y,pred,average="macro",zero_division=0)
    return dict(accuracy=m.accuracy_score(y,pred),balanced_accuracy=m.balanced_accuracy_score(y,pred),
                precision=pr, recall=re, f1=f1, roc_auc=m.roc_auc_score(y,prob[:,1]))


def plot(rows, repeats):
    fig,(ax,cm)=plt.subplots(1,2,figsize=(WIDTH,2.9),layout="constrained",
                             gridspec_kw={"width_ratios":[1.7,1]})
    for r,col in enumerate([BLUE,ORANGE,"#31866E"],1):
        vals=[v["balanced_accuracy"]*100 for v in rows if v["repeat"]==r]
        ax.scatter(np.arange(1,6)+(r-2)*.13,vals,label=f"Repeat {r}",color=col,s=19)
    mean=np.mean([v["balanced_accuracy"]*100 for v in rows])
    ax.axhline(mean,color="0.4",lw=.8,ls="--")
    ax.set(xticks=range(1,6),xlabel="Outer fold",ylabel="Balanced accuracy (%)")
    ax.set_title(f"a    Outer test scores  ·  mean {mean:.2f}%",loc="left")
    ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.20))
    counts=sum(m.confusion_matrix(y,pred) for y,pred,_ in repeats)
    cm.imshow(counts,cmap="Blues",vmin=0)
    for (i,j),n in np.ndenumerate(counts):
        cm.text(j,i,str(n),ha="center",va="center",color="white" if n>counts.max()/2 else "black")
    cm.set(xticks=[0,1],yticks=[0,1],xticklabels=cfg.LABELS,yticklabels=cfg.LABELS,
           xlabel="Predicted",ylabel="Observed")
    cm.set_title("b    Counts across 3 repeats",loc="left")
    save(fig,ROOT,"outer_comparison")


def report():
    folds=read(ROOT/"plan.json")["folds"]
    inner,outer,repeat_rows,pooled=[],[],[],[]
    entries=[]
    all_preds={r:[] for r in (1,2,3)}
    for f in folds:
        r,k=f["repeat"]+1,f["fold"]+1
        path=ROOT/f"repeat_{r:02}"/f"fold_{k:02}"
        cells=[str(r),str(k)]
        epochs=[]
        for i in (1,2,3,0):
            sub=path/(f"inner_{i:02}" if i else "outer_test")
            if not (sub/"summary.json").exists():
                cells.extend(["—"] if i else ["—","—"])
                continue
            row=read(sub/"summary.json")
            info=read(sub/"run.json")
            assert (row["repeat"],row["fold"],row["stage"])==(r,k,sub.name)
            assert info["train_ids"] == (f["inner"][i-1]["train"] if i else f["pool"])
            prefix="val_" if i else ""
            with np.load(sub/(prefix+"predictions.npz")) as data:
                ids=data["subjects"]
                assert set(ids)==set(f["inner"][i-1]["val"] if i else f["outer"])
                assert not set(ids).intersection(info["train_ids"])
                parts=[data[s] for s in ("y","pred","prob")]
                assert len(parts[0])==len(ids)==row["eval_n"]
                for metric,value in metrics(*parts).items():
                    assert abs(row[metric]-value)<1e-8
            assert len(list((sub/"figures").glob("*.png")))==4
            if i:
                inner.append(row)
                epochs.append(row["epoch"])
            else:
                assert len(epochs)==3 and row["epoch"]==int(np.median(epochs))
                cells.append(str(row["epoch"]))
                outer.append(row)
                all_preds[r].append(parts)
            img=(sub/"figures"/(prefix+"classification.png")).relative_to(ROOT).as_posix()
            cells.append(f"[{row['balanced_accuracy']:.2%}]({img})")
        entries.append("|"+"|".join(cells)+"|")
    table("inner_validation.csv",inner)
    table("outer_test.csv",outer)
    for r,parts in all_preds.items():
        if len(parts)==5:
            joined=[np.concatenate(x) for x in zip(*parts)]
            assert len(joined[0])==4917
            pooled.append(joined)
            repeat_rows.append(dict(repeat=r,n=len(joined[0]),**metrics(*joined)))
    table("repeat_oof.csv",repeat_rows)
    doc=["# 02 组 · 跨被试交叉验证","",
         f"已完成 **{len(inner)}/45** 组内层验证、**{len(outer)}/15** 折外层测试。","",
         "固定学习率 0.0005、批量 64、Dropout 0.5、时间核长 25、种子 42。每折内层三组均独立从头训练，以验证平衡准确率选轮次。三个最佳轮次的中位数用于全部训练池重训，外层测试仅在重训完成后执行。","",
         "表中分数均为平衡准确率。点击查看该组的混淆矩阵、ROC、PR 与分类指标。编号从 1 开始，目录 repeat_01/fold_01/inner_02 对应第 1 次重复、第 1 折、第 2 组内层验证。outer_test/refit.pth 是该折重训模型。","",
         "|重复|外层折|内层 1|内层 2|内层 3|重训轮数|外层测试|","|---:|---:|---:|---:|---:|---:|---:|",*entries,"",
         "inner_validation.csv 和 outer_test.csv 分开记录各组指标。repeat_oof.csv 将一次重复的 5 折测试预测合并，每段信号在每次重复中仅统计一次。三次重复使用相同被试，不能看作三份独立数据。","",
         "02 组来自先前单折初筛。部分外层测试被试曾参与初筛，因此这份结果用于评估固定配置在不同划分下的表现，存在选参偏差。"]
    if len(outer)==15:
        results=[dict(metric=key,mean=np.mean([v[key] for v in outer]),sd=np.std([v[key] for v in outer],ddof=1)) for key in FIELDS]
        table("summary.csv",results)
        doc.extend(["","## 15 个外层折的等权均值与样本标准差","","|指标|均值|标准差|","|---|---:|---:|"])
        doc.extend(f"|{v['metric']}|{v['mean']:.4f}|{v['sd']:.4f}|" for v in results)
        plot(outer,pooled)
        doc.extend(["","![外层测试汇总](outer_comparison.png)"])
    (ROOT/"README.md").write_text("\n".join(doc)+"\n",encoding="utf-8")
    print(len(inner),len(outer),flush=True)
    return len(inner)+len(outer)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--watch",action="store_true")
    args=p.parse_args()
    last=-1
    while True:
        if len(list(ROOT.glob("repeat_*/fold_*/[io]*_??/summary.json")))+len(list(ROOT.glob("repeat_*/fold_*/outer_test/summary.json")))!=last:
            last=report()
        if not args.watch or last==60:
            break
        time.sleep(20)
