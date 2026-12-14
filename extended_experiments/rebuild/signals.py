"""Trace two fixed trials back to EDF samples and plot their actual input features."""
import mne
import numpy as np
from scipy.signal import welch, spectrogram, sosfiltfilt

from experiments.data import bandpower, BANDS
from rebuild.contexts import BASE, FILTER
from rebuild.replay import REPLAY, OUT, check, read, save, digest
from rebuild.plots import plt, style, heading, finish, SUB, JADE, BLUE, WARM

ELECTRODES = ["C3","CZ","C4"]
LABELS = ["左手","右手"]
COLS = [JADE,BLUE,WARM]
GROUPS = [f"{a}–{b}" for a,b in BANDS]


def extract():
    audit = read(REPLAY/"reports/data_audit.json")
    item = audit["subjects"][0]
    person = item["subject"]
    source = REPLAY / f"data/raw/eegmmidb/{person}/{person}R04.edf"
    cache = BASE / f"{person}.npz"
    check(person == "S001" and digest(cache) == audit["cache_hashes"][cache.name], "Cache changed")
    check(digest(source) == item["records"][0]["source_sha256"], "Changed example EDF")
    raw = mne.io.read_raw_edf(source,preload=True,verbose="ERROR").pick("eeg")
    check(raw.info["sfreq"] == 160, "Example must use native sampling rate")
    order = [c.rstrip(".").upper() for c in raw.ch_names]
    with np.load(cache,allow_pickle=False) as data:
        channels = data["channels"].tolist()
        indices = [channels.index(c) for c in ELECTRODES]
        microvolts = raw.get_data()[[order.index(c) for c in channels]]*1.e6
        continuous = sosfiltfilt(FILTER,microvolts,axis=-1)
        for label in (0,1):
            k = int(np.flatnonzero((data["y"] == label) & (data["runs"] == 4))[0])
            trial = str(data["trial_ids"][k])
            annotation = int(trial.split("_E")[1])
            check(raw.annotations.description[annotation] == f"T{1+label}",trial)
            onset = raw.annotations.onset[annotation] - raw.first_time
            start = int(np.rint(onset * 160))
            x = continuous[:,start:start+480].astype(np.float32)
            check(np.array_equal(x,data["X"][k]), "EDF mismatch")
            power = bandpower(x[None])[0]
            check(np.array_equal(power,data["features"][k]), "Frequency features changed")
            yield dict(trial=trial,label=label,seconds=float(onset),raw=microvolts[indices,start:start+480],
                       x=x[indices],power=power.reshape(64,4)[indices])


def trace_chart(samples):
    fig,axes = plt.subplots(3,2,figsize=(13.5,7.25),sharex=True,sharey="row")
    fig.subplots_adjust(left=.085,right=.974,top=.745,bottom=.15,wspace=.085,hspace=.16)
    heading(fig,"从连续记录到单次脑电输入","同一被试在第 4 轮首次出现的两种标签。灰线为原始电位，彩线为 4–40 Hz 连续滤波后的电位。")
    t = np.arange(480)/160
    for j,s in enumerate(samples):
        axes[0,j].set_title(f"{LABELS[j]}运动想象    {s['trial']}")
        for i,(ch,color) in enumerate(zip(ELECTRODES,COLS)):
            ax = axes[i,j]
            ax.grid()
            ax.plot(t,s["raw"][i],color="#a0b1bb",lw=.9)
            ax.plot(t,s["x"][i],color=color,lw=1.05)
            if not j:
                ax.set_ylabel(f"{ch}  /  μV",color=color)
            ax.set_xlim(0,3)
            ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        axes[-1,j].set_xlabel("相对提示开始的时间 / 秒")
    fig.text(.045,.027,"原生采样率为 160 Hz。这里取 64 个输入通道中的 3 个作图，每列是一个不同的试次，不能据此判断人群规律。",
             color=SUB,fontsize=9.5)
    finish(fig,OUT/"signals.png")


def spectra(samples):
    fig,axes = plt.subplots(3,2,figsize=(13.5,10.2),gridspec_kw={"height_ratios":[1,.8,1]})
    fig.subplots_adjust(left=.087,right=.916,top=.83,bottom=.112,hspace=.55,wspace=.17)
    heading(fig,"频谱、频带特征与时间变化","上图为 Welch 功率谱，中图为模型输入的四个对数频带功率，下图为 C3 通道的短时功率谱。",y=.962)
    fig.subplots_adjust(top=.823)
    maps = []
    for s in samples:
        freq,ts,pxx = spectrogram(s["x"][0],fs=160,window="hann",nperseg=80,noverlap=76,nfft=160)
        take = (freq>=4)&(freq<=40)
        maps.append(10*np.log10(pxx[take].clip(min=1e-10)))
    lo,hi = np.quantile(maps,[.02,.98])
    for j,s in enumerate(samples):
        col = axes[:,j]
        f,p = welch(s["x"],fs=160,nperseg=320,axis=-1)
        visible = f <= 50
        for k,(channel,color) in enumerate(zip(ELECTRODES,COLS)):
            col[0].plot(f[visible],10*np.log10(p[k,visible].clip(min=1e-10)),lw=1.3,color=color,label=channel)
            col[1].bar(np.arange(4)+(k-1)*.23,s["power"][k],.215,color=color,label=channel)
        col[0].set_title(f"{LABELS[j]}运动想象    {s['trial']}")
        col[0].legend(ncol=3,loc="lower center")
        col[0].set_xlim(0,50)
        col[0].set_xlabel("频率 / Hz")
        col[1].set_xticks(np.arange(4),GROUPS)
        col[1].set_xlabel("频段 / Hz")
        col[0].grid()
        col[1].grid(axis="y")
        spec = col[2].pcolormesh(ts,freq[take],maps[j],vmin=lo,vmax=hi,cmap="viridis",shading="auto")
        col[2].set_xlabel("窗中心时间 / 秒")
        col[2].set_xticks(np.arange(.5,3,.5))
        col[2].set_title("C3 时频分布",fontsize=11)
    for i,y in enumerate(("功率谱密度 / dB","log10(功率 / μV²)","频率 / Hz")):
        axes[i,0].set_ylabel(y)
        limits = [a.get_ylim() for a in axes[i]]
        for ax in axes[i]:
            ax.set_ylim(min(v[0] for v in limits),max(v[1] for v in limits))
    bar = axes[2,1].get_position()
    fig.colorbar(spec,cax=fig.add_axes([bar.x1+.016,bar.y0,.0115,bar.height]),label="dB")
    fig.text(.045,.035,"功率谱以 1 μV²/Hz 为参考。时频图用 0.5 秒 Hann 窗，步长 25 ms，统一色标取两图的第 2 至 98 百分位。",color=SUB,fontsize=9.4)
    fig.text(.045,.012,"仅演示信号处理。频带 SVM、随机森林和 KNN 用 64 × 4 个特征，时频图未作为模型输入。",color=SUB,fontsize=9.4)
    finish(fig,OUT/"spectra.png")


def main():
    style()
    samples = list(extract())
    trace_chart(samples)
    spectra(samples)
    rows = [dict(trial=s["trial"],label=s["label"],onset=s["seconds"],features=s["power"].tolist())
            for s in samples]
    save(OUT/"signal_examples.json",dict(electrodes=ELECTRODES,bands=BANDS,examples=rows))
    print("Checked raw samples and features for",*[r["trial"] for r in rows])


if __name__ == "__main__":
    main()
