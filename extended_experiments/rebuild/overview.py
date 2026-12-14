"""Overview charts for the repeated evaluation, paired differences and follow-up controls."""
import numpy as np

from rebuild.plan import SPECIAL, NEURAL, SIZES, REG
from rebuild.analysis import load_csv, METHODS
from rebuild.replay import OUT, read, check
from rebuild.plots import (plt, style, heading, finish, INK, JADE, SUB, BLUE, WARM,
                           PercentFormatter, MaxNLocator, COLORS)


def interval_panel(ax, values, names):
    for i,(r,name) in enumerate(zip(values,names)):
        color = JADE if name in NEURAL else BLUE
        ax.hlines(i,r["low"],r["high"],color=color,lw=2.2)
        ax.scatter(r["mean"],i,edgecolor="white",linewidth=.9,s=68,zorder=3,color=color)
        ax.text(1.045,i,f"{r['mean']:.2%}",va="center",ha="right",transform=ax.get_yaxis_transform(),
                fontsize=10.5,color=color,weight="bold")
    lower = min(.49,min(r["low"] for r in values))
    upper = max(r["high"] for r in values)
    ax.set_xlim(lower-.01,upper+.065)
    ax.axvline(.5,ls="--",lw=1.1,color=SUB)
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis="x")
    ax.set_yticks(np.arange(len(names)),[METHODS[n] for n in names])
    ax.set_ylim(len(names)-.45,-.55)
    ax.set_title("被试平均平衡准确率及 95% 描述区间")
    ax.set_xlabel("平衡准确率 · 虚线表示 50%")


def overview(result):
    models = result["models"]
    names = result["ranked_by_mean"]
    fig,axes = plt.subplots(1,2,figsize=(13.9,6.9),gridspec_kw={"width_ratios":[1.12,1]})
    fig.subplots_adjust(left=.121,right=.953,bottom=.196,top=.749,wspace=.278)
    heading(fig,"跨被试表现与个体差异","109 人 · 4,917 个试次 · 3 次外层五折 · 内层三折选参。绿色代表神经网络，蓝色代表传统方法。")
    interval_panel(axes[0],[models[n] for n in names],names)
    ax = axes[1]
    scores = load_csv(OUT/"subject_scores.csv")
    rng = np.random.default_rng(938)
    for i,n in enumerate(names):
        v = np.asarray([float(r["ba"]) for r in scores if r["model"]==n])
        check(len(v)==109 and abs(v.mean()-models[n]["mean"])<1e-12,"Missing subject")
        color = JADE if n in NEURAL else BLUE
        ax.scatter(v,i+rng.uniform(-.245,.245,len(v)),color=color,s=11,alpha=.38,edgecolors="none")
        ax.scatter(np.median(v),i,color=INK,s=46,marker="D",edgecolors="white",linewidth=.7,zorder=4)
        ax.text(1.02,i,str((v<=.5).sum())+" 人",va="center",fontsize=9.3,color=SUB,
                transform=ax.get_yaxis_transform())
    ax.axvline(.5,color=SUB,lw=1,ls="--")
    ax.set_xlim(max(0,min(.35, min(float(r["ba"]) for r in scores)-.025)),1.01)
    ax.set_ylim(len(names)-.45,-.55)
    ax.set_yticks([])
    ax.grid(axis="x")
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_title("每点一名被试 · 菱形为中位数")
    ax.set_xlabel("个人 BA · 右侧人数为 BA 不超过 50% 的被试数")
    fig.text(.045,.071,"每人先计算左右手召回率的均值，再对种子和划分取均值。每名被试在总体结果中权重相同。",fontsize=9.5,color=SUB)
    fig.text(.045,.039,"对同一批 109 人重采样 20,000 次。区间只反映给定拟合结果下的被试差异，未覆盖重新招募训练人群与重新训练的不确定性。",fontsize=9.5,color=SUB)
    finish(fig,OUT/"overview.png")


def compare(result):
    pairs = result["comparisons"]
    names = [METHODS[r["first"]]+"  −  "+METHODS[r["second"]] for r in pairs]
    fig, ax = plt.subplots(figsize=(12.6,5.0))
    heading(fig,"同一名被试上，两个模型相差多少","预先指定的五组比较 · 每人先在各自模型内平均全部划分和种子，再计算差值。")
    fig.subplots_adjust(left=.25,right=.689,top=.706,bottom=.229)
    for i,r in enumerate(pairs):
        color = JADE if r["mean"]>=0 else WARM
        ax.hlines(i,100*r["low"],100*r["high"],color=color,lw=2.4)
        ax.scatter(100*r["mean"],i,color=color,edgecolors="white",s=70,zorder=5)
        t = f"{100*r['mean']:+.2f}    [{100*r['low']:+.2f}, {100*r['high']:+.2f}]"
        ax.text(1.056,i,t,transform=ax.get_yaxis_transform(),va="center",fontsize=10.2,color=INK)
        ax.text(1.465,i,f"{r['positive']} / {r['tie']} / {r['negative']}",
                transform=ax.get_yaxis_transform(),va="center",fontsize=10.2,color=SUB)
    ax.text(1.056,1.08,"平均差与 95% 描述区间",transform=ax.transAxes,weight="bold",fontsize=9.4)
    ax.text(1.465,1.08,"赢 / 平 / 输",transform=ax.transAxes,weight="bold",fontsize=9.4)
    ax.set_ylim(len(pairs)-.5,-.5)
    ax.axvline(0,color=SUB,ls="--",lw=1.1)
    ax.set_yticks(np.arange(len(pairs)),names)
    ax.grid(axis="x")
    ax.set_xlabel("左边模型减去右边模型的 BA / 百分点")
    fig.text(.045,.045,"正差表示左边模型平均分较高。赢、平、输为 109 人中的人数。共享训练人群，未进行多重显著性检验。",color=SUB,fontsize=9.6)
    finish(fig,OUT/"paired.png")


def metrics(result):
    names = result["ranked_by_mean"]
    x = np.arange(len(names))
    columns = [("acc","准确率"),("precision","宏精确率"),("recall","宏召回率 / BA"),("f1","宏 F1")]
    fig,ax = plt.subplots(figsize=(13.75,5.38))
    heading(fig,"四项分类指标","每名被试分别计算指标后等权平均。两类召回率等权时，宏召回率与平衡准确率相同。")
    fig.subplots_adjust(left=.082,right=.976,top=.73,bottom=.197)
    for i,(key,label) in enumerate(columns):
        values = [result["models"][n][key] for n in names]
        ax.bar(x+.189*(i-1.5),values,width=.174,color=COLORS[i],label=label)
    ax.set_xticks(x,[METHODS[n] for n in names],fontsize=9.4)
    ax.set_xlim(-.56,len(x)-.44)
    ax.set_ylim(0,1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.grid(axis="y")
    ax.legend(ncol=4,loc="upper left")
    fig.text(.045,.05,"主表按被试平均 BA 排序。精确率和 F1 都使用宏平均，某一类没有预测时，该类精确率按 0 计算。",color=SUB,fontsize=9.4)
    finish(fig,OUT/"metrics.png")


def paired_heat(result):
    contrasts = {(r["model"],r["condition"],r["reference"]):100*r["mean"] for r in result["contrasts"]}
    studies = [
        ("运动区 15 减全通道","motor15","base"), ("后部 15 减全通道","posterior15","base"),
        ("中央 3 减全通道","central3","base"), ("后部 15 减运动区 15","posterior15","motor15"),
        ("1–4 秒减 0–3 秒","t1_4","base"), ("1–3 秒减 0–2 秒","t1_3","t0_2"),
        ("0–2 秒减 0–3 秒","t0_2","base"), ("1–4 秒减 1–3 秒","t1_4","t1_3"),
        ("20 dB 噪声减原始","noise20","base"),("10 dB 噪声减原始","noise10","base"),
        ("置零 1 通道减原始","drop1","base"),("置零 4 通道减原始","drop4","base")]
    matrix = np.array([[contrasts[n,a,b] for n in SPECIAL] for _,a,b in studies])
    fig,ax = plt.subplots(figsize=(11.85,7.75))
    heading(fig,"通道、时间窗和输入扰动的配对效果","第 1 次五折 · 109 人 · 单位为 BA 百分点。蓝绿色表示均值升高，橙色表示降低。")
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("difference", [WARM,"#f8faf9",JADE],256)
    fig.subplots_adjust(left=.265,right=.944,top=.756,bottom=.145)
    limit = max(float(np.max(np.abs(matrix))),.01)
    ax.imshow(matrix,cmap=cm,aspect="auto",vmin=-limit,vmax=limit)
    ax.set_yticks(np.arange(len(studies)),[r[0] for r in studies])
    ax.set_xticks(np.arange(4),[METHODS[n] for n in SPECIAL])
    ax.xaxis.tick_top()
    ax.tick_params(axis="both",length=0,pad=9)
    for y in (3.5,7.5):
        ax.axhline(y,color="white",lw=5)
    for i,row in enumerate(matrix):
        for j,v in enumerate(row):
            ax.text(j,i,f"{v:+.2f}",ha="center",va="center",
                    color="white" if abs(v)>.76*limit else INK,weight="bold",fontsize=10.6)
    for j,t in enumerate(("通道","时窗","扰动")):
        ax.text(-.304,1-(j+.5)/3,t,transform=ax.transAxes,va="center",fontsize=11,color=SUB,weight="bold")
    fig.text(.045,.067,"通道和时窗组重新拟合，扰动组只更改折外输入。前两行时窗比较保持长度一致，后两行保持起点一致。",fontsize=9.6,color=SUB)
    fig.text(.045,.038,"同一行的差异均为同一模型内的配对结果。汇总表另列每项区间，颜色仅表示平均差值。",fontsize=9.6,color=SUB)
    finish(fig,OUT/"effects.png")


def samples_and_controls(result):
    lookup = {(r["model"],r["condition"]):r for r in result["conditions"]}
    fig,axes = plt.subplots(1,2,figsize=(13.7,6.1))
    heading(fig,"训练人数与提示时间","第 1 次五折 · 109 人。两图使用的训练参数不同，每张图内各组的训练设置保持配对。")
    fig.subplots_adjust(left=.084,right=.975,top=.714,bottom=.25,wspace=.20)
    for j,n in enumerate(SPECIAL):
        series = [lookup[n,f"size{k}"]["mean"] for k in SIZES]+[lookup[n,"size_full"]["mean"]]
        axes[0].plot([*SIZES,87.2],series,marker="o",color=COLORS[j],ms=5.7,label=METHODS[n])
        controls = [lookup[n,k] for k in ("pre","early","late")]
        means = np.array([r["mean"] for r in controls])
        errors = np.array([[r["mean"]-r["low"],r["high"]-r["mean"]] for r in controls]).T
        axes[1].errorbar(np.arange(3)+(j-1.5)*.14,means,yerr=errors,fmt="o",color=COLORS[j],
                         markersize=5.7,lw=1.7,capsize=3)
    axes[0].set_xticks([*SIZES,87.2],[*map(str,SIZES),"87 或 88"])
    axes[0].set_title("固定训练轮数 · 改变人数")
    axes[0].set_xlabel("训练人数 / 人")
    axes[0].set_ylabel("被试平均 BA")
    axes[1].set_xticks([0,1,2],["−1.25 至 −0.25","0 至 1","1 至 2"])
    axes[1].set_title("独立截取的 1 秒信号及 95% 描述区间")
    axes[1].set_xlabel("提示前后时间 / 秒")
    axes[1].set_xlim(-.52,2.52)
    low = max(0,min(.45, min(ax.get_ylim()[0] for ax in axes))-.01)
    high = min(1,max(ax.get_ylim()[1] for ax in axes)+.02)
    for ax in axes:
        ax.set_ylim(low,high)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.axhline(.5,ls="--",lw=1,color=SUB)
        ax.grid(axis="y")
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc="lower center",bbox_to_anchor=(.52,.087),columnspacing=2)
    fig.text(.045,.058,"左图固定参数，神经网络训练 50 轮。10 至 60 人组用两套嵌套抽样，全部训练池只需一套。训练人数改变时优化步数也会变。",fontsize=9.5,color=SUB)
    fig.text(.045,.025,"右图先截取原始时窗再滤波，沿用 3 秒基线的选参。提示后结果可能包含视觉提示等信号，不能单独证明运动想象机制。",fontsize=9.5,color=SUB)
    finish(fig,OUT/"controls.png")


def main():
    style()
    results = read(OUT/"results.json")
    check(results["design"] == read(REG)["sha256"], "Changed results")
    for task in (overview,compare,metrics,paired_heat,samples_and_controls):
        task(results)
        print("Rendered",task.__name__)


if __name__=="__main__":
    main()
