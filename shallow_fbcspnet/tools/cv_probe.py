"""只读外层模型，测试频带与局部电极扰动。运行 python -m tools.cv_probe。"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='4'
import csv, json, time, hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.fft import rfft, irfft, rfftfreq
from predict import Predictor
import sys
from config import ROOT as MODULE_DIR
sys.path.insert(0, str(MODULE_DIR.parent))  # 团队公共 data/split.py
from data.split import INPUT_DIR
from config import OUTPUT

CV=OUTPUT/'cv_02'
OUT=OUTPUT/'cv_02_analysis'
CACHE=OUT/'probes'
FOLDS=sorted(CV.glob('repeat_??/fold_??/outer_test'))
BANDS=[(4,8),(8,13),(13,30),(30,40),(13,18),(18,23),(23,28),(28,33),(33,38)]
# 以中心及上下左右四个电极为一组，分别替换为周边六个电极的逐时刻均值。
PATCH={
 'C3':('C3 FC3 CP3 C1 C5','FC1 FC5 CP1 CP5 CZ T7'),
 'CZ':('CZ FCZ CPZ C1 C2','FC1 FC2 CP1 CP2 C3 C4'),
 'C4':('C4 FC4 CP4 C2 C6','FC2 FC6 CP2 CP6 CZ T8'),
 'FZ':('FZ AFZ FCZ F1 F2','AF3 AF4 FC1 FC2 F3 F4'),
 'PZ':('PZ CPZ POZ P1 P2','CP1 CP2 PO3 PO4 P3 P4')}
NAMES=['original']+[f'{l}-{h}' for l,h in BANDS]+list(PATCH)
def tag(p):
    return p.parents[1].name[-2:]+'_'+p.parent.name[-2:]

def load_data():
    people={}
    for p in sorted(INPUT_DIR.glob('S???.npz')):
        with np.load(p) as d:
            c=[s.strip('.').upper() for s in d['channels']]
            if people: assert c==channels
            channels=c
            assert d['fs']==160 and list(d['class_names'])==['left_fist','right_fist']
            people[p.stem]=(d['X'],d['y'],d['runs'])
    assert len(people)==109 and len(set(channels))==64
    return people,channels

def variants(x,channels):
    yield x
    f=rfftfreq(x.shape[-1],1/160)
    z=rfft(x,axis=-1)
    for l,h in BANDS:
        zz=z.copy()
        zz[:,:,(f>=l)&(f<h)]=0
        yield irfft(zz,n=x.shape[-1],axis=-1)
    del z,zz
    for group,around in PATCH.values():
        xx=x.copy()
        idx=lambda s:[channels.index(k) for k in s.split()]
        xx[:,idx(group)]=x[:,idx(around)].mean(1,keepdims=True)
        yield xx

def main():
    assert len(FOLDS)==15
    torch.set_num_threads(4)
    CACHE.mkdir(parents=True,exist_ok=True)
    people,channels=load_data()
    for p in FOLDS:
        dest=CACHE/(tag(p)+'.npz')
        ck=p/'refit.pth'
        digest=hashlib.sha256(ck.read_bytes()+Path(__file__).read_bytes()+(p/'predictions.npz').read_bytes()).hexdigest()
        if dest.exists():
            with np.load(dest) as d:
                if str(d['digest'])==digest: continue
        model=Predictor(ck)
        ids=model.info['cv']['test_ids']
        assert not set(ids)&set(model.info['train_ids'])
        x,y,runs=[np.concatenate(v) for v in zip(*(people[i] for i in ids))]
        with np.load(p/'predictions.npz') as d:
            assert np.array_equal(d['y'],y)
            assert np.array_equal(d['subjects'],np.repeat(ids,[len(people[i][1]) for i in ids]))
            saved=d['prob']
        print(tag(p),len(x),flush=True)
        start=time.perf_counter()
        probs=[]
        for i,xx in enumerate(variants(x,channels)):
            pred,prob=model.predict(xx)
            if i==0:
                assert np.array_equal(pred,saved.argmax(1))
                np.testing.assert_allclose(prob,saved,atol=1e-5)
            probs.append(prob[:,1])
        # 单条推理包括输入检查和 softmax，不含模型加载、磁盘和滤波。
        for j in range(10): model.predict(x[j])
        lat=[]
        for j in np.linspace(0,len(x)-1,60,dtype=int):
            t=time.perf_counter_ns()
            model.predict(x[j])
            lat.append((time.perf_counter_ns()-t)/1e6)
        tmp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,digest=digest,names=NAMES,channels=channels,runs=runs,
                            lat=lat,prob=np.stack(probs),y=y,threads=torch.get_num_threads())
        tmp.replace(dest)
        print('verified',tag(p),round(time.perf_counter()-start,1),'s',flush=True)

if __name__=='__main__': main()
