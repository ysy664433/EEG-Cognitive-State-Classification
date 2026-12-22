"""训练后可直接画学习曲线和滤波器。测试后自动增加分类结果。"""
import argparse
import json
import numpy as np
from sklearn import metrics as m
from .style import BLUE, ORANGE, INK, WIDTH, panels, plt, save
import config as cfg
from predict import Predictor


def history(out, folder, info):
    data = np.genfromtxt(out / "history.csv", delimiter=",", names=True, ndmin=1)
    fig, axes = panels(["Cross-entropy loss", "Classification accuracy"])
    for ax, metric in zip(axes, ["loss","accuracy"]):
        for split, title, color in [("train","Training",BLUE), ("val","Validation",ORANGE)]:
            if split+"_"+metric not in data.dtype.names:
                continue
            ax.plot(data["epoch"], data[split+"_"+metric], color=color, label=title,
                    marker="o" if len(data)<12 else None, markersize=3)
        if "best_epoch" in info:
            ax.axvline(info["best_epoch"], color=INK, ls=":", lw=0.9, label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.legend()
    axes[1].set_ylim(0,1.05)
    save(fig, folder, "training")


def performance(out, folder, info, validation=False):
    prefix = "val_" if validation else ""
    scores = json.loads((out/(prefix+"metrics.json")).read_text(encoding="utf-8"))
    with np.load(out/(prefix+"predictions.npz")) as data:
        y, pred, p = data["y"], data["pred"], data["prob"][:,1]
    fig, (cm, roc, pr, bars) = panels(["Trial counts", "ROC curve",
                                       "Precision–recall curve", "Validation performance" if validation else "Test performance"], 2)
    counts = m.confusion_matrix(y, pred, labels=[0,1])
    cm.imshow(counts, cmap="Blues", vmin=0)
    for (i,j), val in np.ndenumerate(counts):
        cm.text(j,i,str(val),ha="center",va="center",fontsize=11,
                color="white" if val>0.55*counts.max() else INK)
    cm.set(xticks=[0,1], yticks=[0,1], xticklabels=info["labels"],
           yticklabels=info["labels"], xlabel="Predicted", ylabel="Observed")
    fpr, tpr, _ = m.roc_curve(y,p)
    roc.plot([0,1],[0,1],"--",color="0.6",lw=0.8)
    roc.plot(fpr,tpr,color=BLUE,label=f"AUC = {scores['roc_auc']:.3f}")
    roc.set(xlabel="False positive rate",ylabel="True positive rate")
    precision, recall, _ = m.precision_recall_curve(y,p)
    pr.axhline(y.mean(),color="0.6",ls="--",lw=0.8)
    pr.step(recall,precision,where="post",color=ORANGE,label=f"AP = {m.average_precision_score(y,p):.3f}")
    pr.set(xlabel="Recall",ylabel="Precision")
    for ax in [pr,roc]:
        ax.set(xlim=(-.015,1.015),ylim=(-.015,1.03))
        ax.legend(loc="lower right")
    keys = ["accuracy","precision","recall","f1","balanced_accuracy","roc_auc"]
    rects = bars.barh(["Accuracy","Precision","Recall","F1","Balanced acc.","ROC AUC"],
                      [scores[k] for k in keys],color=BLUE,height=.62)
    bars.bar_label(rects,fmt="%.3f",padding=3,fontsize=7)
    bars.set(xlim=(0,1.22),xticks=[0,.25,.5,.75,1],xlabel="Score")
    bars.invert_yaxis()
    save(fig, folder, prefix+"classification")


def architecture(folder, params):
    c, t = params["n_chans"], params["n_times"]
    f, s = params["n_filters_time"], params["n_filters_spat"]
    k, w, step = params["filter_time_length"], params["pool_time_length"], params["pool_time_stride"]
    length = t-k+1
    n = (length-w)//step+1
    layers = [
        ("Input", "EEG trial", f"{c} × {t}"),
        ("Temporal convolution", f"{f} filters · 1 × {k}", f"{f} × {c} × {length}"),
        ("Spatial convolution", f"{s} filters · {c} × 1", f"{s} × 1 × {length}"),
        ("Batch normalization", "Square", f"{s} × 1 × {length}"),
        ("Mean pooling", f"Window {w} · stride {step}", f"{s} × 1 × {n}"),
        ("Safe log", f"Dropout {params['drop_prob']}", f"{s} × 1 × {n}"),
        ("Classifier", f"Convolution · 1 × {n}", "2 logits"),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH,3.85), layout="constrained")
    ax.set(xlim=(0,1),ylim=(-.6,7))
    ax.axis("off")
    for x, title in zip([.11,.46,.79],["ShallowFBCSPNet","Operation","Output per trial"]):
        ax.text(x,6.65,title,weight="bold",fontsize=9)
    for i, row in enumerate(layers):
        y = 6-i
        col = BLUE if i<4 else ORANGE
        ax.axhspan(y-.35,y+.35,xmin=.085,color=col,alpha=.075,lw=0)
        ax.text(.04,y,str(i+1),va="center",ha="center",color="white",
                bbox=dict(boxstyle="circle,pad=.35",fc=col,ec="none"))
        if i:
            ax.annotate("",(.04,y+.26),(.04,y+.74),arrowprops=dict(arrowstyle="->",color=INK,lw=.8))
        for x, text in zip([.11,.46,.79],row):
            ax.text(x,y,text,va="center")
    save(fig,folder,"model_architecture")


def filters(out, folder, info):
    # 用每个时间卷积核的 FFT 展示相对增益，空间权重按输入滤波器求 RMS。
    model = Predictor(out/("refit.pth" if (out/"refit.pth").exists() else "best.pth")).model
    layers = getattr(model, "conv_time_spat", model)
    weights = layers.conv_time.weight.detach().numpy()
    kernels = weights.reshape(len(weights), -1)
    fft_n = max(1024, kernels.shape[1])
    gain = np.abs(np.fft.rfft(kernels,n=fft_n))
    gain /= np.maximum(gain.max(axis=1,keepdims=True),1e-12)
    order = gain.argmax(axis=1).argsort()
    spatial = layers.conv_spat.weight.detach().numpy()
    rms = np.sqrt(np.mean(spatial**2, axis=1)).reshape(len(spatial),-1)
    fig,(a,b) = panels(["Temporal response", "Spatial weights"])
    for ax, values, width, label, ylabel, unit in [
        (a,gain[order],info["sfreq"]/2,"Frequency (Hz)","Filters by peak frequency","Relative gain"),
        (b,rms,rms.shape[1],"Electrode index (zero-based)","Spatial filter","RMS weight")]:
        half_bin = width / (values.shape[1]-1) / 2 if ax is a else .5
        right = width + half_bin if ax is a else width - half_bin
        im = ax.imshow(values,aspect="auto",origin="lower",cmap="viridis",
                       extent=(-half_bin,right,-.5,len(values)-.5), interpolation="nearest")
        ax.set(xlabel=label,ylabel=ylabel)
        fig.colorbar(im, ax=ax, shrink=.85, label=unit)
    save(fig,folder,"filters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",default="baseline")
    out = cfg.OUTPUT / parser.parse_args().run
    folder = out / cfg.FIGURES
    info = json.loads((out/"run.json").read_text(encoding="utf-8"))
    architecture(folder, info["model"])
    history(out, folder, info)
    filters(out, folder, info)
    if (out/"metrics.json").exists():
        performance(out, folder, info)
    if (out/"val_metrics.json").exists():
        performance(out, folder, info, validation=True)
    print(folder)
