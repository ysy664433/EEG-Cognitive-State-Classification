"""Exploratory input dependence illustrations. Never selects parameters or refits models."""
import mne
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from rebuild.analysis import METHODS
from rebuild.inference import Predictor, Epochs, find_fold
from rebuild.engine import classification_summary
from rebuild.plan import STUDY, REG, THREADS, SEEDS
from rebuild.plots import plt, style, heading, finish, SUB, JADE, BLUE, PercentFormatter
from rebuild.replay import OUT, check, read, save
from rebuild.signals import GROUPS, LABELS, COLS
from rebuild.reconcile import csv_save


def oof_forest(data, folds):
    rows = []
    for f in folds:
        for seed in SEEDS:
            fitted = Predictor("random_forest",f,seed,data.channels)
            a = fitted.model.feature_importances_
            check(a.shape == (64*4,) and np.isclose(a.sum(),1.0), "Random forest layout")
            rows.append(a.reshape(64,4))
    matrix = np.stack(rows)
    check(len(matrix)==45, "Missing random forest fits")
    avg = matrix.mean(axis=0)
    csv_save(OUT/"forest_features.csv",[
        dict(channel=ch,band_hz=GROUPS[k],mean_importance=float(avg[i,k]),
             min_importance=float(matrix[:,i,k].min()),max_importance=float(matrix[:,i,k].max()))
        for i,ch in enumerate(data.channels) for k in range(4)])
    return avg


def permutations(subjects, runs, seed):
    # Use exactly the same trial mapping for all four bands and both classifiers.
    rng = np.random.default_rng(seed)
    idx = np.arange(len(runs))
    for subject in np.unique(subjects):
        for run in (4,8,12):
            take = (subjects==subject) & (runs==run)
            idx[take] = rng.permutation(idx[take])
    check(np.all(subjects[idx]==subjects) and np.all(runs[idx]==runs)
          and np.array_equal(np.sort(idx),np.arange(len(idx))), "Bad permutation")
    return idx


def permuted_features(data, folds):
    results = []
    for f in [v for v in folds if v["repeat"]==0]:
        batch = data.load(f["outer"],power=True)
        y, people = batch["y"],batch["subjects"]
        x = batch["X"]
        check(x.shape==(len(y),256), "Wrong feature count")
        for name in ("band_svm","random_forest"):
            model = Predictor(name,f,SEEDS[0],data.channels)
            _,expected,truth = model.reference(batch["trial_ids"])
            pred = model.model.predict(x)
            check(np.array_equal(y,truth) and np.array_equal(pred,expected), "Baseline mismatch")
            base = classification_summary(y,people,pred)["ba"]
            for draw in range(5):
                perm = permutations(people,batch["runs"],32001+draw*100+f["fold"])
                for band in range(4):
                    z = x.copy()
                    z[:,band::4] = x[perm,band::4]
                    p = model.model.predict(z)
                    ba = classification_summary(y,people,p)["ba"]
                    results.append(dict(model=name,split=f["key"],draw=draw,band=band,
                                        n_subjects=len(f["outer"]),baseline=base,permuted=ba,
                                        decrease_pp=100*(base-ba)))
            print("Permutation checks",name,f["key"],flush=True)
    check(len(results)==200, "Partial feature permutation experiment")
    csv_save(OUT/"permutations.csv",results)
    summary = {}
    for name in ("band_svm","random_forest"):
        summary[name] = []
        for k in range(4):
            draws = []
            for draw in range(5):
                rows = [r for r in results if r["draw"]==draw and r["model"]==name and r["band"]==k]
                check(sum(r["n_subjects"] for r in rows)==109 and len(rows)==5,"Incomplete permutation")
                draws.append(sum(r["decrease_pp"]*r["n_subjects"] for r in rows)/109)
            summary[name].append(dict(band_hz=GROUPS[k],decrease_pp=float(np.mean(draws)),draws=draws))
    return summary


def forest_chart(channels, importance, summary):
    top = np.argsort(-importance.sum(axis=1))[:12]
    fig,axes = plt.subplots(1,2,figsize=(13.3,6.1),gridspec_kw={"width_ratios":[1,1.05]})
    fig.subplots_adjust(left=.083,right=.958,bottom=.247,top=.735,wspace=.245)
    heading(fig,"两种看待频带贡献的方式","左图汇总随机森林 45 次拟合。右图固定已训练好的模型，只在折外输入中打乱某一频带。")
    first,second = axes
    start = np.zeros(len(top))
    for i,color in enumerate([*COLS,"#88718e"]):
        values = importance[top,i]
        first.barh(np.arange(len(top)),values,left=start,height=.65,color=color,label=GROUPS[i]+" Hz")
        start += values
    first.set_yticks(np.arange(len(top)),[channels[i] for i in top])
    first.invert_yaxis()
    first.set_title("森林分裂贡献总和最高的 12 个通道")
    first.set_xlabel("不纯度下降占全部特征的比例")
    first.xaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    first.xaxis.set_major_locator(plt.MultipleLocator(.005))
    first.grid(axis="x")
    first.legend(ncol=4,loc="upper center",bbox_to_anchor=(.5,-.23),columnspacing=.85,fontsize=8.8,handlelength=1.15)
    for i,name in enumerate(("band_svm","random_forest")):
        y = np.arange(4)+(-.135 if not i else .135)
        vals = np.array([row["draws"] for row in summary[name]])
        color = [BLUE,JADE][i]
        second.hlines(y,vals.min(axis=1),vals.max(axis=1),color=color,lw=2)
        second.scatter(vals.mean(axis=1),y,c=color,s=47,label=METHODS[name],zorder=5)
    second.set_yticks(np.arange(4),[g+" Hz" for g in GROUPS])
    second.set_ylim(3.55,-.95)
    second.axvline(0,ls="--",color=SUB,lw=1)
    second.grid(axis="x")
    second.set_title("同一被试、同一轮次内置换整组频带特征")
    second.set_xlabel("原始 BA 减去置换后 BA / 百分点")
    second.legend(ncol=2,loc="upper right")
    fig.text(.043,.058,"右图使用第一次五折划分和种子 113。点与线为五次置换的均值与范围。数值越大，打乱该组特征后表现下降越多。",color=SUB,fontsize=9.5)
    fig.text(.043,.025,"两种量的单位和含义不同。相关特征会影响贡献分配，置换可能改变特征间关系。图中数值不能用于脑源定位。",color=SUB,fontsize=9.5)
    finish(fig,OUT/"importance.png")


@torch.inference_mode()
def responses(data):
    examples = read(OUT/"signal_examples.json")["examples"]
    person = examples[0]["trial"][:4]
    fold = find_fold(person)
    batch = data.person(person)
    ids = [v["trial"] for v in examples]
    take = [list(batch["trial_ids"]).index(t) for t in ids]
    check(batch["y"][take].tolist()==[0,1],"Need a left and right trial")
    model = Predictor("cnn",fold,SEEDS[0],data.channels)
    x = batch["X"][take]
    z = torch.from_numpy((x-model.mean)/model.std)
    first = model.model.features[:5](z)
    second = model.model.features[5:](first)
    check(first.shape==(2,32,120) and second.shape==(2,64,30),"CNN response shape")
    scores,label,info = model.compare(x,np.array(ids),batch["y"][take])
    logits = model.model.classifier(second.mean(-1))
    check(np.allclose(logits.softmax(1)[:,1].numpy(),scores),"CNN response mismatch")
    fig,axes = plt.subplots(2,2,figsize=(13.15,6.6),sharex=True)
    fig.subplots_adjust(left=.077,right=.91,top=.72,bottom=.17,wspace=.166,hspace=.23)
    heading(fig,"CNN 在同一对试次上的中间输出",f"第 1 次划分 · 第 {fold['fold']+1} 折 · 种子 113。两个卷积模块均取平均池化后的特征，横轴按输出时间格绘制。")
    for j,trial in enumerate(ids):
        axes[0,j].set_title(f"真实为{LABELS[j]}    {trial}    CNN 预测{LABELS[label[j]]} ",fontsize=11.5)
        axes[1,j].set_xlabel("相对提示的时间 / 秒")
    for i,layer in enumerate((first,second)):
        vals = layer.numpy()
        limit = float(np.quantile(np.abs(vals),.99))
        for j in range(2):
            ax = axes[i,j]
            im = ax.imshow(vals[j],aspect="auto",origin="lower",interpolation="nearest",
                           extent=[0,3,.5,vals.shape[1]+.5],cmap="RdBu_r",vmin=-limit,vmax=limit)
            if j==0:
                ax.set_ylabel(f"模块 {i+1} · 滤波器编号")
        box = axes[i,1].get_position()
        fig.colorbar(im,cax=fig.add_axes([box.x1+.013,box.y0,.011,box.height]))
    fig.text(.042,.05,"每层左右图共用色标，范围取该层绝对值的第 99 百分位。红蓝分别代表正、负响应。输出时间格的感受野有重叠。",color=SUB,fontsize=9.25)
    fig.text(.042,.018,"这是单次折外预测的内部数值，不能直接解释为判别依据、通道贡献或生理机制。",color=SUB,fontsize=9.25)
    finish(fig,OUT/"cnn_response.png")
    return dict(trials=ids,split=fold["key"],reference_reload=info,labels=label.tolist(),
                right_weight=scores.tolist(),layer_shapes=[list(first.shape),list(second.shape)])


def main():
    style()
    torch.set_num_threads(THREADS)
    mne.set_log_level("WARNING")
    reg = read(REG)
    for key in ("cpu","gpu"):
        check(read(STUDY/f"{key}_main.json")["design"] == reg["sha256"], "Complete main fits first")
    with threadpool_limits(THREADS):
        data = Epochs()
        folds = reg["protocol"]["folds"]
        importance = oof_forest(data,folds)
        permuted = permuted_features(data,folds)
        forest_chart(data.channels,importance,permuted)
        cnn = responses(data)
        info = dict(scope="Exploratory after registration. No refitting or parameter selection.",
                    forest_band_shares=importance.sum(axis=0).tolist(),permutations=permuted,cnn=cnn)
        save(OUT/"features.json",info)
        print("Verified and rendered feature examples")


if __name__=="__main__":
    main()
