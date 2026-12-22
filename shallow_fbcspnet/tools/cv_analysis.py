"""运行 python -m tools.cv_analysis，使用 cv_probe 的输出；仅重绘权重及原预测可加 --basic。"""
import argparse
from .cv_probe import CV,OUT,CACHE,FOLDS,NAMES,BANDS,PATCH,tag,INPUT_DIR
import csv,json
import numpy as np
import torch
import mne
from .style import BLUE,ORANGE,INK,plt,save,WIDTH
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Circle
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import confusion_matrix,roc_auc_score
FIG=OUT/'figures'
TAB=OUT/'tables'
TEAL='#168379'
COL=[BLUE,ORANGE,TEAL]
def table(name,head,rows):
    with (TAB/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.writer(fp)
        w.writerow(head.split())
        w.writerows(rows)

def plot(title,rows=1,cols=2,height=2.7,widths=None):
    fig,axes=plt.subplots(rows,cols,figsize=(WIDTH,height*rows),layout='constrained',
                          width_ratios=widths,squeeze=False)
    fig.suptitle(title,fontsize=11,weight='bold',color=INK)
    return fig,axes.ravel()

def title(ax,s):
    ax.set_title(s,loc='left',pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.16)

def rates(y,p):
    a,b,c,d=confusion_matrix(y,p,labels=[0,1]).ravel()
    l,r=a/(a+b),d/(c+d)
    return [l,r,(l+r)/2,(l-r),a,b,c,d]

def performance():
    subjects,folds,reps=[],[],[]
    for i in range(3):
        ys,ps,ss,pr=[],[],[],[]
        for p in FOLDS[i*5:i*5+5]:
            with np.load(p/'predictions.npz') as z:
                y,pred,s,prob=[z[k] for k in ('y','pred','subjects','prob')]
                ys.append(y); ps.append(pred); ss.append(s); pr.append(prob[:,1])
                folds.append([tag(p),*rates(y,pred)])
        y,pred,s,prob=map(np.concatenate,(ys,ps,ss,pr))
        assert len(y)==4917 and len(set(s))==109
        reps.append([i+1,*rates(y,pred),roc_auc_score(y,prob),prob.mean(),pred.mean()])
        subjects.append([[k,(s==k).sum(),*rates(y[s==k],pred[s==k])[:3]] for k in np.unique(s)])
    head='left_recall right_recall BA left_minus_right LL LR RL RR'
    table('class_by_fold','model '+head,folds)
    table('class_by_repeat','repeat '+head+' auc mean_right_prob right_fraction',reps)
    ids=np.array([v[0] for v in subjects[0]])
    assert all([v[:2] for v in z]==[v[:2] for v in subjects[0]] for z in subjects)
    vals=np.array([[v[2:] for v in z] for z in subjects])
    ba=vals[:,:,2].T
    avg=ba.mean(1); order=avg.argsort()
    table('subjects','subject trials BA_R1 BA_R2 BA_R3 mean_BA min_BA max_BA left_mean right_mean',
          [[ids[j],subjects[0][j][1],*ba[j],avg[j],ba[j].min(),ba[j].max(),*vals[:,j,:2].mean(0)] for j in order])
    # 每名被试的三次结果一起重采样，避免把相同被试当成三个独立个体。
    boot=np.random.default_rng(2026).choice(avg,(10000,len(avg))).mean(1)
    ci=np.quantile(boot,[.025,.975])
    fig,(a,b,c)=plot('Cross-subject performance   /   109 participants',3,1,2.05)
    x=np.arange(1,110)
    title(a,'a    Mean balanced accuracy and range across three repeats')
    a.vlines(x,ba.min(1)[order],ba.max(1)[order],color='#a5bccd',lw=.9)
    a.scatter(x,avg[order],s=8,color=BLUE,zorder=3)
    a.axhline(.5,color=ORANGE,ls='--',lw=.8)
    a.set(xlim=(-1,111),xlabel='Participant rank',ylabel='Balanced accuracy',ylim=(.25,1.03))
    a.yaxis.set_major_formatter(PercentFormatter(1))
    title(b,'b    Distribution of participant means')
    count,_,bars=b.hist(avg,bins=np.linspace(.5,1,11),color=TEAL,rwidth=.92)
    b.bar_label(bars,fmt='%d',fontsize=7,padding=2)
    b.set(ylabel='Participants',xlabel='Balanced accuracy',ylim=(0,max(count)*1.2))
    b.xaxis.set_major_formatter(PercentFormatter(1))
    title(c,'c    Participant distributions by repeat')
    import inspect
    direction=dict(orientation='horizontal') if 'orientation' in inspect.signature(c.boxplot).parameters else dict(vert=False)
    c.boxplot([ba[:,j] for j in range(3)],showfliers=False,widths=.45,**direction)
    for j in range(3):
        c.scatter(ba[:,j],j+1+np.random.default_rng(j).uniform(-.17,.17,len(ba)),s=6,color=COL[j],alpha=.48)
    c.set(yticks=[1,2,3],yticklabels=['R1','R2','R3'],xlabel='Participant balanced accuracy')
    c.xaxis.set_major_formatter(PercentFormatter(1))
    save(fig,FIG,'01_subjects')
    fig,(a,b,c,d)=plot('Left and right imagery   /   held-out predictions',2)
    title(a,'a    Recall by repeat')
    title(b,'b    Recall by outer fold')
    for ax,rows in [(a,reps),(b,folds)]:
        v=np.array([z[1:3] for z in rows])
        x=np.arange(len(v))
        ax.vlines(x,v.min(1),v.max(1),color='#9db1bd')
        for j,label in enumerate(['Left','Right']):
            ax.scatter(x,v[:,j],s=18,color=COL[j],label=label)
        ax.set(ylim=(.4,1),ylabel='Recall')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks(x,['R'+str(q[0]) if ax is a else q[0].replace('_','.') for q in rows],rotation=0 if ax is a else 65)
    b.annotate('R2 F1',xy=(5,.94),xytext=(2,.955),fontsize=7,color=INK)
    a.legend(ncol=2,loc='lower center')
    title(c,'c    Confusion matrix, pooled repeats')
    mat=np.array([z[5:9] for z in reps]).sum(0).reshape(2,2)
    c.imshow(mat/mat.sum(1,keepdims=True),vmin=0,vmax=1,cmap='Blues')
    c.grid(False)
    for i,j in np.ndindex(2,2):
        c.text(j,i,f'{mat[i,j]:,}\n{mat[i,j]/mat[i].sum():.1%}',ha='center',va='center',color='white' if i==j else INK)
    c.set(xticks=[0,1],xticklabels=['Left','Right'],yticks=[0,1],yticklabels=['Left','Right'],xlabel='Prediction',ylabel='True class')
    title(d,'d    Right-class probability, pooled repeats')
    with_data=[]
    for p in FOLDS:
        with np.load(p/'predictions.npz') as z: with_data.append(np.c_[z['y'],z['prob'][:,1]])
    data=np.vstack(with_data)
    for i in range(2):
        d.hist(data[data[:,0]==i,1],bins=np.linspace(0,1,21),histtype='step',color=COL[i],label=['Left','Right'][i],lw=1.5)
    d.axvline(.5,color=INK,ls=':',lw=1)
    d.legend(loc='upper center'); d.set(xlabel='Predicted P(right)',ylabel='Predictions')
    save(fig,FIG,'02_classes')
    worst=max(folds,key=lambda z:abs(z[4]))
    return f"""109 人每人有三次折外测试。先按人对三次平衡准确率（BA）取平均，再对人等权平均为 **{avg.mean():.2%}**，中位数 {np.median(avg):.2%}，四分位区间 {np.quantile(avg,.25):.2%}–{np.quantile(avg,.75):.2%}。最低 {ids[order[0]]}（{avg.min():.2%}），最高 {ids[order[-1]]}（{avg.max():.2%}）。{sum(avg<.6)} 人低于 60%，{sum(avg>=.9)} 人达到 90%。每人约 45 次试验，个体排名有抽样波动。低分不能直接归因为信号质量差。

按人重采样 10,000 次的描述性 95% 百分位区间为 {ci[0]:.2%}–{ci[1]:.2%}。此区间以现有模型和划分为条件，未计入重新训练及共享模型造成的依赖。与 15 折等权 BA 的差别来自加权方式。

![被试分布](figures/01_subjects.png)

|重复|左手召回|右手召回|左减右（百分点）|预测为右手的比例|
|---|---:|---:|---:|---:|
"""+'\n'.join(f'|R{z[0]}|{z[1]:.2%}|{z[2]:.2%}|{100*z[4]:+.2f}|{z[-1]:.2%}|' for z in reps)+f"""

{worst[0]} 折差距最大，左手召回 {worst[1]:.2%}，右手召回 {worst[2]:.2%}（{worst[7]+worst[8]} 条右手中 {worst[7]} 条错判为左手）。R2 整体偏向左手，R1 和 R3 的右手召回更高。偏向随划分变化，不能据此认定某只手固定更容易识别。图中 01.03 表示第 1 次重复第 3 折。混淆矩阵和直方图计入三次预测，共 14,751 次，对应 4,917 条不同试次。

![类别](figures/02_classes.png)"""


def weights():
    with np.load(INPUT_DIR/'S001.npz') as z:
        labels=[s.strip('.').upper() for s in z['channels']]
    freq=np.arange(801)/10
    valid=(freq>=4)&(freq<=40)
    gains=[]; totals=[]; grams=[]; kernels=[]; costs=[]
    for p in FOLDS:
        state=torch.load(p/'refit.pth',map_location='cpu',weights_only=True)
        w={k:t.numpy().astype(float) for k,t in state['state'].items()}
        t=w['conv_time_spat.conv_time.weight'][:,0,:,0]
        s=w['conv_time_spat.conv_spat.weight'][:,:,0,:]
        assert t.shape==(40,25) and s.shape==(40,40,64)
        kernels.append(t)
        h=np.abs(np.fft.rfft(t,n=1600))
        gains.append(h/h[:,valid].max(1,keepdims=True))
        # K[o,c,t] 为时间和空间卷积串联后的线性核。BN 常量偏置不影响交流增益。
        k=np.einsum('oic,it->oct',s,t,optimize=True)
        k*= (w['bnorm.weight']/np.sqrt(w['bnorm.running_var']+1e-5))[:,None,None]
        # 逐频点的增益平方和与电极 Gram 矩阵，0.5 Hz 采样。
        H=np.fft.rfft(k,n=320)[:,:,8:81].transpose(2,0,1)
        G=(H.conj().transpose(0,2,1)@H).real
        gain=np.sqrt(G.trace(axis1=1,axis2=2))
        totals.append(gain/gain.max())
        grams.append([G[(np.arange(8,81)/2>=l)&(np.arange(8,81)/2<h)].mean(0) for l,h in BANDS[:4]])
        info=state['info']
        costs.append([tag(p),info['parameters'],(p/'refit.pth').stat().st_size,info['epochs_run'],info['training_seconds']])
    gg=np.stack(gains)
    kernels=np.stack(kernels)
    f=freq[valid]; g=gg[:,:,valid]; peaks=f[g.argmax(2)]
    table('kernels','model filter peak_4_40_Hz '+' '.join(f'w{i}' for i in range(25)),
          [[tag(FOLDS[i]),j+1,peaks[i,j],*kernels[i,j]] for i,j in np.ndindex(15,40)])
    table('temporal_curves','Hz '+' '.join('F%02d'%j for j in range(1,41))+' mean_all600',
          [[hz,*gg[0,:,i],gg[:,:,i].mean()] for i,hz in enumerate(freq)])
    np.savez_compressed(OUT/'filter_bank.npz',kernels=kernels,hz=freq,relative_gain=gg,models=[tag(p) for p in FOLDS])
    fig,(a,b,c)=plot('Temporal filter bank   /   160 Hz sampling, 25 taps',3,1,2.05)
    title(a,'a    R1 F1   /   40 learned amplitude responses')
    a.plot(f,g[0].T,lw=.65,color=BLUE,alpha=.28)
    a.plot(f,g[0].mean(0),color=INK,lw=1.8,label='Mean of 40')
    a.legend(loc='lower right')
    a.set(xlim=(4,40),ylabel='Relative gain',ylim=(0,1.06))
    title(b,'b    Four example kernels from R1 F1, selected by nearest in-band peak')
    for j,target in enumerate([11,16,22,35]):
        idx=np.argmin(abs(peaks[0]-target))
        b.plot(f,g[0,idx],label=f'F{idx+1:02}   {peaks[0,idx]:.1f} Hz',color=[*COL,'#8c5791'][j])
    b.legend(ncol=4,loc='upper center'); b.set(xlim=(4,40),ylim=(0,1.28),ylabel='Relative gain')
    title(c,'c    All 600 kernels   /   sorted by in-band peak')
    im=c.imshow(g.reshape(-1,len(f))[peaks.ravel().argsort()],aspect='auto',origin='lower',extent=(3.95,40.05,.5,600.5),cmap='viridis')
    c.grid(False);c.set(xlabel='Frequency (Hz)',ylabel='Kernel rank')
    fig.colorbar(im,ax=c,label='Relative gain',shrink=.85)
    save(fig,FIG,'03_filter_bank')
    fig,(a,b)=plot('Frequency response before and after spatial mixing',2,1,2.25)
    f2=np.arange(8,81)/2
    table('joint_response','Hz '+' '.join(tag(p) for p in FOLDS),zip(f2,*totals))
    for ax,hz,v,name in [(a,f,g.mean(1),'a    Temporal kernels only   /   mean of 40 normalized curves per model'),
                         (b,f2,np.array(totals),'b    Temporal + spatial + batch normalization   /   linear gain before squaring')]:
        title(ax,name)
        ax.axvspan(8,13,color=TEAL,alpha=.13)
        ax.axvspan(13,30,color=ORANGE,alpha=.09)
        ax.fill_between(hz,v.min(0),v.max(0),color=BLUE,alpha=.16,label='15-model range')
        ax.plot(hz,v.mean(0),color=BLUE,label='Mean')
        ax.set(xlim=(4,40),ylabel='Relative gain',ylim=(0,1.09),xlabel='Frequency (Hz)')
        ax.legend(loc='lower right',ncol=2)
    save(fig,FIG,'04_joint_response')
    summary=f"""每个模型有 40 个共享时间核，每个核有 25 个参数，覆盖约 156 ms。图 03 为 25 个权重的离散傅里叶变换幅值，按各自在 4–40 Hz 的最大值归一化。PyTorch 采用互相关，反转实数核不改变幅频曲线。R1 F1 作为固定示例，其余 14 个模型全部纳入总体分析。图 03b 图例给出核编号与带内峰值。不同折之间不假设相同编号的核一一对应。

**600 个核的平均相对增益在 {f[g.mean((0,1)).argmax()]:.1f} Hz 最高**。加入空间卷积和推理时 BN 缩放后，按输入电极和输出通道求频响矩阵的 Frobenius 范数，各模型带内归一化再平均，**峰值为 {f2[np.mean(totals,0).argmax()]:.1f} Hz**。绿色底为 8–13 Hz，橙色底为 13–30 Hz。预处理已做 4–40 Hz 带通。零填充仅加密曲线，短核不能据此分辨相隔 0.1 Hz 的成分。两幅图均未包含平方、池化、对数及最终分类层，不能当成端到端分类器的传递函数。

![时间核](figures/03_filter_bank.png)

![联合增益](figures/04_joint_response.png)"""
    return summary,space(np.array(grams),labels),costs

def space(grams,labels):
    # 标准电极坐标，仅表示示意位置。方位角等距投影，鼻尖朝上。
    pos={k.upper():v for k,v in mne.channels.make_standard_montage('colin27_1005' if 'colin27_1005' in mne.channels.get_builtin_montages() else 'standard_1005').get_positions()['ch_pos'].items()}
    xyz=np.stack([pos[k] for k in labels])
    center=np.linalg.lstsq(np.c_[2*xyz,np.ones(64)],(xyz**2).sum(1),rcond=None)[0][:3]
    xyz-=center
    radius=np.arccos(xyz[:,2]/np.linalg.norm(xyz,axis=1))
    xy=xyz[:,:2]/np.linalg.norm(xyz[:,:2],axis=1)[:,None]*radius[:,None]/radius.max()*.94
    def head(ax,v,norm,cmap):
        ax.add_patch(Circle((0,0),1,fill=False,color=INK,lw=.8))
        ax.plot([-.09,0,.09],[1,1.11,1],color=INK,lw=.8)
        ax.scatter(*xy.T,c=v,s=102,cmap=cmap,norm=norm,edgecolor='white',lw=.4)
        for (x,y),k,z in zip(xy,labels,v):
            rgb=plt.get_cmap(cmap)(norm(z))
            ax.text(x,y,k,fontsize=4.6,ha='center',va='center',color='white' if np.dot(rgb[:3],[.3,.59,.11])<.52 else INK)
        ax.set(aspect='equal',xlim=(-1.04,1.04),ylim=(-1.04,1.14));ax.axis('off')
    fig,axes=plot('Spatial response   /   schematic electrode positions, nose up',2,2,3.05)
    rows=[];notes=[];details=[]
    norm=Normalize(0,1); signed=Normalize(-1,1)
    for j,band in enumerate([1,2]):
        v=grams[:,band]
        v=v/v.trace(axis1=1,axis2=2)[:,None,None]
        mat=v.mean(0)
        mag=np.sqrt(np.diag(mat));mag/=mag.max()
        ev,Q=np.linalg.eigh(mat)
        u=Q[:,-1];u/=u[abs(u).argmax()]
        name=NAMES[band+1]
        top=mag.argsort()[::-1][:5]
        for i,k in enumerate(labels):
            rows.append([name,k,mag[i],u[i],ev[-1]/ev.sum(),xy[i,0],xy[i,1]])
        for m,z in enumerate(v):
            details.extend([[tag(FOLDS[m]),name,k,np.sqrt(z[i,i]/z.diagonal().max())] for i,k in enumerate(labels)])
        a,b=axes[j*2:j*2+2]
        a.set_title(f'{name} Hz    |    Single electrodes')
        b.set_title(f'{name} Hz    |    Strongest joint input')
        head(a,mag,norm,'viridis');head(b,u,signed,'RdBu_r')
        for ax,n,c in [(a,norm,'viridis'),(b,signed,'RdBu_r')]:
            fig.colorbar(ScalarMappable(norm=n,cmap=c),ax=ax,shrink=.68,aspect=22)
        fmt=lambda ix:'、'.join(f'{labels[k]} ({u[k]:+.2f})' for k in ix)
        notes.append(f"**{name} Hz** 单电极响应前五为 {'、'.join(labels[k] for k in top)}。主组合正侧为 {fmt(u.argsort()[::-1][:3])}，负侧为 {fmt(u.argsort()[:3])}。该方向占归一化响应矩阵迹的 {ev[-1]/ev.sum():.1%}。")
    table('spatial','band channel relative_gain combination eigen_share x y',rows)
    table('spatial_by_model','model band channel relative_gain',details)
    save(fig,FIG,'05_spatial')
    return '\n\n'.join(notes)+"""

![空间响应](figures/05_spatial.png)

先把时间核与空间核串联并计入 BN 缩放，得到从 64 个电极到 40 个输出的复频响 H。对每个频带内的 Re(HᴴH) 取均值，按模型除以迹再跨模型平均。左图为对角线平方根（单电极输入增益），右图为最大特征值对应的实单位方向，展示时缩放到最大绝对值为 1。它给出相同波形按哪些相对系数组合输入时线性响应能量最大。正负代表相对同相和反相，整体翻转等价，不区分左右手类别。左右图分别归一化，颜色不能用来比较两个频带的绝对强度。电极为标准模板示意，图左为被试左侧，不能据此定位脑源。"""



def probes(costs):
    rows=[];lat=[];byrun=[]
    for p in FOLDS:
        with np.load(CACHE/(tag(p)+'.npz')) as z:
            y=z['y'];prob=z['prob'];runs=z['runs']
            assert z['names'].tolist()==NAMES and z['threads']==4
            lat.append(z['lat'])
            with np.load(p/'predictions.npz') as base:
                np.testing.assert_allclose(base['prob'][:,1],prob[0],atol=1e-5)
                assert np.array_equal(base['y'],y)
            for run in (4,8,12):
                m=runs==run
                byrun.append([tag(p),run,m.sum(),*rates(y[m],prob[0,m]>.5)[:3]])
            for name,v in zip(NAMES,prob):
                l,r,b,*_=rates(y,v>.5)
                rows.append([tag(p),name,l,r,b,roc_auc_score(y,v),np.mean(abs(v-prob[0])),np.mean((v>.5)!=(prob[0]>.5))])
    table('runs','model run trials left right BA',byrun)
    table('probes_by_fold','model condition left right BA AUC mean_abs_delta_P flip_rate',rows)
    data=np.array([z[2:] for z in rows]).reshape(15,len(NAMES),-1)
    delta=100*(data[:,0:1,2]-data[:,:,2])
    np.testing.assert_allclose(data[:,0,2].mean(),.7650076728017986)
    means=delta.mean(0)
    table('probes','condition BA drop_pp sd_pp declines AUC mean_abs_delta_P flip_rate',
          [[name,data[:,i,2].mean(),means[i],delta[:,i].std(ddof=1),sum(delta[:,i]>0),*data[:,i,3:].mean(0)] for i,name in enumerate(NAMES)])
    table('patches','center replaced reference',[[k,*v] for k,v in PATCH.items()])
    fig,axes=plot('Sensitivity to input changes   /   15 paired outer folds',3,1,2.1)
    desc=[]
    for ax,ix,name in zip(axes,[range(1,5),[2,5,6,7,8,9],range(10,15)],
           ['a    Band removal (Hz)   /   unequal bandwidths','b    Band removal (Hz)   /   six equal-width windows','c    Replacement of five nearby electrodes   /   group center']):
        title(ax,name)
        x=np.arange(len(ix))
        ax.axvline(0,color=INK,lw=.8)
        ax.grid(False);ax.grid(axis='x',alpha=.15)
        for i,j in enumerate(ix):
            ax.scatter(delta[:,j],i+np.linspace(-.12,.12,15),s=10,color=BLUE,alpha=.52,lw=0)
            ax.scatter(means[j],i,color=ORANGE,marker='D',s=26,zorder=4)
        ax.set(yticks=x,yticklabels=[NAMES[j] for j in ix],ylim=(len(ix)-.6,-.4),xlabel='Balanced accuracy loss (percentage points)     /     diamond = mean')
        ax.margins(x=.07)
        best=max(ix,key=lambda j:means[j])
        unit=' Hz' if best<10 else ' 邻域'
        desc.append(f'{NAMES[best]}{unit}（下降 {means[best]:.2f} 个百分点，{sum(delta[:,best]>0)}/15 折下降）')
    save(fig,FIG,'06_perturbations')
    win=max([2,5,6,7,8,9],key=lambda j:means[j])
    report=f"""原始预测在 15 折逐条核对通过。以每折原 BA 减去扰动后 BA，再对 15 折等权平均，正值表示变差。宽频带去除中影响最大的是 **{desc[0]}**。从 8 Hz 起比较六个连续的 5 Hz 窗口（含上图的 8–13 Hz），影响最大的是 **{NAMES[win]} Hz（下降 {means[win]:.2f} 个百分点）**。局部替换中影响最大的是 **{desc[2]}**。

![频带与局部扰动](figures/06_perturbations.png)

|去除频带或替换中心|扰动后 BA|BA 下降（百分点）|预测翻转比例|下降折数|
|---|---:|---:|---:|---:|
"""
    report+='\n'.join(f'|{n}|{data[:,i,2].mean():.2%}|{means[i]:+.2f}|{data[:,i,5].mean():.2%}|{sum(delta[:,i]>0)}/15|' for i,n in enumerate(NAMES) if i)
    report+="""

每次仅改变一项。对每条 3 秒试次的全部电极做实数 FFT，将指定区间（左闭右开）的频点置零再逆变换。宽频带覆盖的能量和带宽不同，不能直接比较每 Hz 的贡献。局部测试将中心和四个相邻电极同时替换为外围六个电极的逐时刻均值，分组见 tables/patches.csv。不同组可能共用电极。输入扰动会改变数据分布，也可能带来边界效应，不能把下降量相加或认作因果贡献。这里未删除网络层或重新训练。"""
    v=data.mean(0)
    table('recall_shift','condition left_recall right_recall BA AUC',[[n,*v[j,:4]] for j,n in enumerate(NAMES)])
    fig,(a,b)=plot('What changes after perturbation?',2,1,2.3)
    title(a,'a    Recall at the original decision threshold')
    title(b,'b    Balanced accuracy and ROC AUC')
    ix=[0,2,3,10,11,12,13,14]
    x=np.arange(len(ix))
    for ax,k,names in [(a,0,['Left','Right']),(b,2,['BA','AUC'])]:
        for j in range(2):
            ax.bar(x+(j-.5)*.36,v[ix,k+j],width=.35,color=COL[j],label=names[j])
        ax.set(xticks=x,xticklabels=['Original','8-13 Hz','13-30 Hz','C3','Cz','C4','Fz','Pz'],ylim=(0,1.17))
        ax.legend(ncol=2,loc='upper center')
    a.yaxis.set_major_formatter(PercentFormatter(1))
    b.set_xlabel('Removed band or center of replaced group')
    save(fig,FIG,'08_recall_shift')
    report+=f"""

### 局部替换为什么会降低准确率

![分类偏移](figures/08_recall_shift.png)

替换 C4、FC4、CP4、C2、C6 后，左手召回率从 {v[0,0]:.2%} 升到 {v[12,0]:.2%}，右手从 {v[0,1]:.2%} 降到 {v[12,1]:.2%}。替换 C3 邻域后方向相反，左手为 {v[10,0]:.2%}，右手为 {v[10,1]:.2%}。C4 邻域替换后 AUC 从 {v[0,3]:.4f} 降至 {v[12,3]:.4f}，表明排序区分能力仍有较多保留，固定决策阈值下的类别偏移很明显。不能将其简化为 C4 单个电极专门识别右手。

时间核在 22 Hz 左右响应突出，但等宽扰动中 8–13 Hz 更影响分类。卷积增益衡量单位输入在前端的放大程度，扰动衡量实际数据和完整网络共同产生的预测变化。两者回答不同问题。"""
    lat=np.array(lat)
    table('latency','model trial_index_in_benchmark ms',[[tag(p),j+1,v] for p,z in zip(FOLDS,lat) for j,v in enumerate(z)])
    table('cost','model parameters checkpoint_bytes epochs train_seconds latency_median_ms latency_p95_ms',
          [[*v,np.median(t),np.percentile(t,95)] for v,t in zip(costs,lat)])
    with (CV/'inner_validation.csv').open(encoding='utf-8-sig') as f:
        inner=sum(float(z['seconds']) for z in csv.DictReader(f))
    outer=sum(z[-1] for z in costs)
    mac=[456*64*40*25,456*40*40*64,2*40*26]
    table('mac','layer MAC_per_trial',zip(['temporal','spatial','classifier'],mac))
    fig,(a,b)=plot('Compute profile   /   CPU, four inference threads',2,1,2.15)
    x=np.arange(15)
    title(a,'a    Outer refit time')
    a.bar(x,[v[-1]/60 for v in costs],color=np.repeat(COL,5))
    a.set(ylabel='Minutes')
    title(b,'b    Single-trial latency   /   60 timed calls per model')
    b.boxplot(lat.T,positions=x,showfliers=False,whis=(5,95),widths=.45)
    b.set(ylabel='Milliseconds',xlabel='Repeat.fold   /   whiskers: 5th to 95th percentile')
    for ax in [a,b]:ax.set_xticks(x,[tag(p).replace('_','.') for p in FOLDS])
    save(fig,FIG,'07_cost')
    perf=f"""|项目|结果|
|---|---:|
|每个模型可训练参数|{costs[0][1]:,}|
|每个 refit.pth 平均大小（含元数据）|{np.mean([z[2] for z in costs])/1024:.1f} KiB|
|单条输入的卷积乘加|{sum(mac)/1e6:.2f} M MAC|
|单条推理中位数 / P95|{np.median(lat):.2f} / {np.percentile(lat,95):.2f} ms|
|45 次内层训练累计|{inner/3600:.2f} 小时|
|15 次外层重训累计|{outer/3600:.2f} 小时|
|外层单折平均训练时间|{outer/900:.2f} 分钟|
"""
    mem=OUT/'working_set.json'
    if mem.exists():
        z=json.loads(mem.read_text())
        perf+=f"|独立进程加载后 / 60 次单条推理后峰值工作集|{z['loaded']['peak_MiB']:.1f} / {z['after']['peak_MiB']:.1f} MiB|\n"
    perf+="""
单条为 64 × 480，CPU 4 线程，逐模型预热 10 次，各测 60 次，共 900 次。包含输入检查、前向、Softmax 与输出转换，排除文件读取、模型加载及 EEG 预处理。后台负载会影响延迟。工作集包含 Python、依赖和运行时，测 R1 F1，不能视为模型独占内存。训练时间由原日志累计，并行工作可能重叠。MAC 只统计时间卷积、空间卷积、最终分类卷积，未计 BN、池化和非线性。

![计算成本](figures/07_cost.png)"""
    return report,perf

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--basic',action='store_true')
    args=parser.parse_args()
    TAB.mkdir(parents=True,exist_ok=True)
    assert len(FOLDS)==15
    subjects=performance()
    temporal,spatial,costs=weights()
    tests,profile=probes(costs) if not args.basic else ('未运行','未运行')
    doc=f"""# ShallowFBCSPNet 02 组｜跨被试分类与模型解释

109 名被试，3 次重复 × 5 折。15 个外层模型的等权平均平衡准确率为 **76.50%**。所有分析都使用已有模型。02 组曾用首折的内层数据筛选，结果可能存在选参偏差。每次重复仅改变分组，训练种子固定为 42。下列扰动属于探索性分析，后续改进应在训练及验证数据中选择。

## 1　个体差异与左右手识别

{subjects}

## 2　时间卷积学到的滤波器

{temporal}

## 3　对哪些电极组合敏感

{spatial}

## 4　改变测试信号后分类如何变化

{tests}

## 5　模型成本

{profile}

## 复现与数据

从项目根目录用项目虚拟环境依次执行以下命令。需要原始项目的 NumPy、PyTorch、Braindecode、Matplotlib、scikit-learn、SciPy 和 MNE 环境。

~~~powershell
.venv/Scripts/python.exe -m tools.cv_probe
.venv/Scripts/python.exe -m tools.cv_memory
.venv/Scripts/python.exe -m tools.cv_analysis
~~~

第一步缓存每折推理到 probes，原模型和脚本未变时复用，若预处理数据变化需先另存并移走旧缓存。第二步限 Windows，可选。第三步生成图表和报告。figures 同时提供 PNG 和矢量 PDF。tables 下的 kernels.csv 保存 600 组原始权重，temporal_curves.csv 保存 R1 F1 及总体均值，filter_bank.npz 保存所有响应曲线。spatial.csv 保存组合系数。probes_by_fold.csv 记录各折的概率变化、翻转率及 AUC。subjects.csv 和 class_by_fold.csv 可追溯个体和类别表现。
"""
    (OUT/('basic.md' if args.basic else 'README.md')).write_text(doc,encoding='utf8')
    print(OUT)

if __name__=='__main__': main()
