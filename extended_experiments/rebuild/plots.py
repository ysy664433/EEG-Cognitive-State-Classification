"""Publication-size local figures. Every performance curve has an explicit cohort."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager as fm
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score

from rebuild.plan import STUDY, REG, ALL_MODELS, NEURAL, SEEDS, SEARCH
from rebuild.replay import read, check, OUT, save
from rebuild.analysis import METHODS
from rebuild.audit import confusion, stats

INK = "#183544"
SUB = "#516a75"
JADE = "#057867"
BLUE = "#416ba4"
WARM = "#b9542b"
LIGHT = "#dce8e8"
PALE = "#eff6f5"
COLORS = [JADE, BLUE, WARM, "#8c6489", "#518450"]
FONT = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DengXian")
             if name in {f.name for f in fm.fontManager.ttflist}), None)


def style():
    check(FONT, "Install a Chinese system font (Microsoft YaHei or Noto Sans CJK SC)")
    plt.rcParams.update({
        "font.family":"sans-serif", "font.sans-serif":[FONT,"DejaVu Sans"],
        "axes.unicode_minus":False, "font.size":10.5, "axes.titlesize":12,
        "axes.titleweight":"bold", "axes.titlepad":11, "axes.titlelocation":"left",
        "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":LIGHT,
        "axes.labelcolor":SUB, "xtick.color":SUB, "ytick.color":SUB, "text.color":INK,
        "axes.axisbelow":True, "legend.frameon":False, "legend.fontsize":9.5,
        "grid.color":LIGHT, "grid.linewidth":.8, "figure.facecolor":"white",
        "savefig.facecolor":"white", "lines.linewidth":1.9,
    })


def finish(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def heading(fig, title, subtitle, x=.045, y=.945):
    fig.text(x,y,title,va="top",ha="left",fontsize=17,fontweight="bold",color=INK)
    fig.text(x,y-.076,subtitle,va="top",ha="left",fontsize=10,color=SUB)


def short_params(params):
    labels = {"lr":"学习率","kernel":"时间核","components":"分量","depth":"树深度",
              "k":"邻居数","readout":"读出","C":"C"}
    names = {"last":"末时刻","mean":"均值",None:"不限"}
    return " · ".join(f"{labels[k]} {names.get(v,v)}" for k,v in params.items())


def blocks(name, params):
    x = [("脑电片段","64 × 480","160 Hz · 3 秒")]
    z = [("通道标准化","64 × 480","训练人群统计量")]
    power = [("Welch 功率谱","64 × 161","2 秒分段"),
             ("对数频带功率","256 维","64 通道 × 4 频段")]
    scaler = [("特征标准化","均值与标准差","仅在训练集拟合")]
    conv = [("时间卷积一","32 × 120","核 15 · 池化 4"),("时间卷积二","64 × 30","核 7 · 池化 4")]
    readout = "时间均值" if params.get("readout") == "mean" else "末时刻"
    if name == "band_svm":
        parts = power + scaler + [("RBF SVM",f"C = {params['C']:g}","类别加权")]
    elif name == "random_forest":
        depth = params["depth"] if params["depth"] is not None else "不限"
        parts = power + [("随机森林","300 棵树",f"最大深度 {depth}"), ("汇总叶节点概率","2 类","按较大值分类")]
    elif name == "knn":
        parts = power + scaler + [("K 近邻",f"k = {params['k']}","距离加权投票")]
    elif name == "csp_svm":
        parts = [("CSP 空间滤波",f"{params['components']} × 480","收缩系数 0.1"),
                 ("对数平均功率",f"{params['components']} 维","每分量一个特征")] + scaler + [
                 ("RBF SVM",f"C = {params['C']:g}","类别加权")]
    elif name == "ts_lr":
        parts = [("OAS 协方差","64 × 64","收缩估计"),("黎曼切空间","2080 维","仅训练集计算基点")] + scaler + [
                 ("逻辑回归",f"C = {params['C']:g}","类别加权")]
    elif name == "eegnet":
        parts = z + [("时间卷积","8 × 64 × 480",f"时间核 {params['kernel']}"),
                     ("分组空间卷积","16 × 1 × 120","D = 2 · 池化 4"),
                     ("可分离卷积","16 × 1 × 15","核 16 · 池化 8"),("全连接","240 → 2","Softmax")]
    elif name == "shallow":
        parts = z + [("时间＋空间卷积","40 × 465","时间核 16 · 64 通道"),
                     ("批归一化与平方","40 × 465","非线性功率变换"),
                     ("均值池化与对数","40 × 42","窗 48 · 步长 10"),("全连接","1680 → 2","Softmax")]
    elif name == "cnn":
        parts = z + conv + [("时间均值","64 维","沿时间轴聚合"),("全连接","64 → 2","Softmax")]
    elif name == "lstm":
        parts = z + [("序列重排","480 × 64","时间步 × 通道"),("单层 LSTM","480 × 32","隐状态 32"),
                     (readout,"32 维","Dropout 0.5"),("全连接","32 → 2","Softmax")]
    elif name == "cnn_lstm":
        parts = z + conv + [("单层 LSTM","30 × 32","隐状态 32"),(readout+"与分类","32 → 2","Dropout 0.5")]
    else:
        raise ValueError(name)
    return x + parts + [("左右手分类","左手 / 右手","0 / 1")]


def architecture(name, folder, split="r1f1"):
    spec = read(STUDY / split / name / "selection.json")["spec"]
    structure = blocks(name, spec["params"])
    fig = plt.figure(figsize=(13.8, 3.4))
    ax = fig.add_axes([.02,.03,.96,.95])
    ax.axis("off")
    ax.text(.013,.94,f"{METHODS[name]}    模型结构",fontsize=17,weight="bold",va="top")
    ax.text(.013,.77,"第 1 次划分 · 第 1 折的实际配置     "+short_params(spec["params"]),fontsize=10,color=SUB)
    n = len(structure)
    width = 1/n - .024
    for i,(header,body,note) in enumerate(structure):
        left = i/n + .012
        bg = INK if i==0 else JADE if i==n-1 else PALE
        fg = "white" if i in (0,n-1) else INK
        gray = "#cef0ee" if fg == "white" else SUB
        ax.add_patch(FancyBboxPatch((left,.235),width,.40,boxstyle="round,pad=0.004,rounding_size=0.014",
                                    linewidth=.7,facecolor=bg,edgecolor=bg if fg=="white" else LIGHT))
        for text,y,fs,col,w in [(header,.54,10.5,fg,"bold"),(body,.419,10.5,fg,"normal"),(note,.31,8.8,gray,"normal")]:
            ax.text(left+width/2,y,text,ha="center",va="center",fontsize=fs,color=col,fontweight=w)
        if i<n-1:
            ax.annotate("",xy=(left+width+.022,.44),xytext=(left+width+.002,.44),
                        arrowprops=dict(arrowstyle="-|>",color=SUB,lw=1))
    foot = "除批次维外的张量形状。卷积模块的输出尺寸包含池化。"
    if name in ("cnn","cnn_lstm"):
        foot += "两级卷积均含批归一化、ELU、平均池化和 Dropout 0.25。"
    elif name == "shallow":
        foot += "保留时间和空间两组参数，计算时合并等价的线性卷积。"
    elif name not in NEURAL:
        foot = "输入经过连续 4–40 Hz 离线滤波。每个外层折只用本折训练人群拟合变换和分类器。"
    ax.text(.013,.075,foot,color=SUB,fontsize=9.3)
    finish(fig, folder/"architecture.png")


def learning(name, folder):
    root = STUDY/"r1f1"/name
    selection = read(root / "selection.json")
    i = selection["selected"]
    spec = selection["spec"]
    candidate = short_params(spec["params"])
    if name in NEURAL:
        fig, axes = plt.subplots(1,2,figsize=(12.5,4.7))
        fig.subplots_adjust(left=.069, right=.975, bottom=.182,top=.68,wspace=.23)
        heading(fig, f"{METHODS[name]}    内层训练与验证",
                f"首个外层折  /  入选配置 {candidate}   /   虚线为选中轮次 {spec['epochs']}")
        histories = [read(root/f"inner_{j}"/f"candidate_{i}"/"history.json") for j in range(3)]
        for ax, cols, title in zip(axes,[("train_loss","val_loss"),("train_accuracy","val_accuracy")],
                                   ["交叉熵","试次准确率"]):
            for key,color,label in zip(cols,[BLUE,JADE],["训练","内层验证"]):
                data = np.asarray([[r[key] for r in h] for h in histories])
                x = np.arange(1, data.shape[1]+1)
                ax.fill_between(x,data.min(axis=0),data.max(axis=0),color=color,alpha=.10,linewidth=0)
                ax.plot(x,data.mean(axis=0),color=color,label=label,lw=1.5)
            ax.axvline(spec["epochs"],color=WARM,ls="--",lw=1.5)
            ax.set_xlabel("训练轮次")
            ax.set_xlim(1,len(x))
            ax.set_title(title)
            ax.grid(axis="y")
            if title=="试次准确率":
                ax.set_ylim(.35,1.02)
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.legend(loc="best",ncol=2)
        fig.text(.045,.034,"实线与阴影表示三个内层折的均值及范围。训练损失按类别加权，验证损失未加权。选轮依据为按人平均的 BA。",color=SUB,fontsize=9.2)
    else:
        folds = [s["key"] for s in read(REG)["protocol"]["folds"]]
        table = [read(STUDY/k/name/"selection.json")["candidates"] for k in folds]
        vals = np.asarray([[v["ba"] for v in row] for row in table])
        fig, ax = plt.subplots(figsize=(12.5,4.7))
        fig.subplots_adjust(left=.253,right=.96,bottom=.18,top=.71)
        heading(fig,f"{METHODS[name]}    候选配置比较", "每个点为一个外层训练人群内的三折验证均值，菱形为 15 折的描述性平均")
        for j, params in enumerate(SEARCH[name]):
            y = np.arange(len(vals))*.022 - .154 + j
            ax.scatter(vals[:,j], y, s=30, alpha=.55,color=BLUE,edgecolors="none")
            ax.scatter(np.mean(vals[:,j]),j,marker="D",color=JADE,edgecolor="white",s=85,zorder=4)
        ax.set_yticks(np.arange(len(SEARCH[name])),[short_params(p) for p in SEARCH[name]])
        ax.set_ylim(len(SEARCH[name])-.55,-.5)
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.grid(axis="x")
        ax.set_xlabel("内层被试平均 BA")
        fig.text(.045,.035,f"第 1 次划分的第 1 折选中 {candidate}。外层折之间共享训练数据。",color=SUB,fontsize=9.2)
    finish(fig,folder/"learning.png")


def reference_predictions(name):
    pieces = []
    for f in range(1,6):
        path = STUDY/f"r1f{f}"/name/"base"/f"s{SEEDS[0]}"/"predictions.npz"
        with np.load(path,allow_pickle=False) as data:
            pieces.append({k:data[k] for k in data.files})
    check(len({i for d in pieces for i in d["trial_ids"]}) == sum(len(d["trial_ids"]) for d in pieces) == 4917,
          "Reference predictions must cover every trial once")
    return pieces


def diagnostics(name, folder):
    parts = reference_predictions(name)
    combined = sum(confusion(p["truth"],p["pred"]) for p in parts)
    values = stats(combined)
    fig, axes = plt.subplots(1,3,figsize=(13.8,5.2),gridspec_kw={"width_ratios":[.89,1,1]})
    fig.subplots_adjust(left=.07,right=.973,bottom=.23,top=.69,wspace=.35)
    heading(fig,f"{METHODS[name]}    折外预测诊断","第 1 次划分 · 固定种子 113 · 109 人 · 每个试次只计算一次 · 右手为正类")
    ax = axes[0]
    proportions = combined / combined.sum(axis=1, keepdims=True)
    for i in range(2):
        for j in range(2):
            p = proportions[i,j]
            fg = "white" if p > .55 else INK
            color = JADE if p > .55 else "#e7f2f1" if p < .4 else "#c9e1e2"
            ax.add_patch(plt.Rectangle((j-.49,i-.49),.98,.98,color=color))
            ax.text(j,i-.084,str(combined[i,j]),ha="center",va="center",color=fg,fontsize=16,fontweight="bold")
            ax.text(j,i+.163,f"{p:.1%}",ha="center",va="center",color=fg,fontsize=10)
    ax.set_xticks([0,1],["左手","右手"])
    ax.set_yticks([0,1],["左手","右手"])
    ax.set_xlim(-.5,1.5)
    ax.set_ylim(1.5,-.5)
    ax.set_aspect("equal")
    ax.tick_params(length=0)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title("混淆矩阵 · 按行归一")
    auc, ap = [], []
    for j, part in enumerate(parts):
        truth, score = part["truth"], part["score"]
        fpr, tpr, _ = roc_curve(truth,score)
        precision, recall, _ = precision_recall_curve(truth,score)
        axes[1].plot(fpr,tpr,color=COLORS[j],lw=1.55,label=f"折 {j+1}")
        axes[2].step(recall,precision,where="post",color=COLORS[j],lw=1.2)
        auc.append(float(roc_auc_score(truth,score)))
        ap.append(float(average_precision_score(truth,score)))
    axes[1].plot([0,1],[0,1],ls="--",color=SUB,lw=1)
    axes[2].axhline(combined[1].sum()/combined.sum(),ls="--",color=SUB,lw=1)
    axes[1].set_title(f"ROC · 折均 AUC {np.mean(auc):.3f}")
    axes[2].set_title(f"PR · 折均 AP {np.mean(ap):.3f}")
    axes[1].set_xlabel("假阳性率")
    axes[1].set_ylabel("真阳性率")
    axes[2].set_xlabel("召回率")
    axes[2].set_ylabel("精确率")
    for ax in axes[1:]:
        ax.set(xlim=(0,1.01),ylim=(0,1.02))
        ax.grid()
    handles,labels = axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower right",bbox_to_anchor=(.98,.014),ncol=5,columnspacing=1.1)
    fig.text(.04,.044,f"本示例的试次准确率为 {values['acc']:.2%}。曲线逐折计算，主表另汇总全部划分和种子。",fontsize=9.3,color=SUB)
    finish(fig,folder/"diagnostics.png")
    return {"seed":SEEDS[0],"repeat":1,"trials":int(combined.sum()),"confusion":combined.tolist(),
            "trial_metrics":values,"auc_by_fold":auc,"ap_by_fold":ap}


def main():
    style()
    check(read(OUT / "verification.json")["state"] == "passed", "Complete the audit first")
    for name in ALL_MODELS:
        folder = OUT/"models"/name
        architecture(name, folder)
        learning(name, folder)
        info = diagnostics(name, folder)
        save(folder/"example.json",info)
        print("Figure set",name,flush=True)


if __name__ == "__main__":
    main()
