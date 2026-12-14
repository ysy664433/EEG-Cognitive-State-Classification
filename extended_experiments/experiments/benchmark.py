"""Local inference cost from a prefiltered epoch; no labels or test data used."""
import csv
import json
import time
import joblib
import mne
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from experiments.data import ROOT, CACHE, MANIFEST, bandpower, write_json
from experiments.models import ALL_MODELS, NEURAL
from experiments.study_models import neural
from experiments.final_evaluation import FINAL


def main():
    status=json.loads((FINAL/'status.json').read_text(encoding='utf-8'))
    assert status['state']=='completed', 'Benchmark only after all final training and evaluation'
    freeze=json.loads((FINAL/'freeze.json').read_text(encoding='utf-8'))
    split=json.loads(MANIFEST.read_text(encoding='utf-8'))
    subjects=sorted(split['train']+split['val'])[:2]
    assert not set(subjects)&set(split['test'])
    epochs=[]
    for subject in subjects:
        with np.load(CACHE/f'{subject}.npz') as data: epochs.append(data['X'])
    x=np.concatenate(epochs)[:64]; assert len(x)==64
    torch.set_num_threads(4); torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True; mne.set_log_level('WARNING')
    results=[]
    with threadpool_limits(4),torch.inference_mode():
        for name in ALL_MODELS:
            folder=FINAL/name/'seed_17'
            if name in NEURAL:
                model=neural(name,64,480,freeze['models'][name]['params']).cuda().eval()
                model.load_state_dict(torch.load(folder/'weights.pt',weights_only=True,map_location='cuda'))
                with np.load(folder/'scaler.npz') as scaler: mean,std=scaler['mean'],scaler['std']
                def predict(batch):
                    tensor=torch.from_numpy(np.ascontiguousarray((batch-mean)/std)).cuda()
                    return model(tensor).argmax(1).cpu().numpy()
                size=sum((folder/f).stat().st_size for f in ('weights.pt','scaler.npz'))
                parameters=sum(p.numel() for p in model.parameters())
            else:
                model=joblib.load(folder/'pipeline.joblib')
                def predict(batch):
                    features=bandpower(batch) if name in ('band_svm','random_forest','knn') else batch.astype(np.float64)
                    return model.predict(features)
                size=(folder/'pipeline.joblib').stat().st_size; parameters=None
            for batch_size in (1,64):
                batch=x[:batch_size]
                # A few calls may finish before the GPU leaves an idle power state.
                warm_started=time.perf_counter(); warm_count=0
                while warm_count<10 or time.perf_counter()-warm_started<2.0:
                    predict(batch); warm_count+=1
                times=[]
                for _ in range(15):
                    torch.cuda.synchronize()
                    started=time.perf_counter(); prediction=predict(batch)
                    torch.cuda.synchronize(); times.append((time.perf_counter()-started)*1000)
                    assert prediction.shape==(batch_size,)
                results.append({'model':name,'batch_size':batch_size,'device':'cuda' if name in NEURAL else 'cpu',
                                'median_ms':float(np.median(times)),'p10_ms':float(np.quantile(times,.1)),
                                'p90_ms':float(np.quantile(times,.9)),'artifact_bytes':size,
                                'trainable_parameters':parameters,'warmup_calls':warm_count,
                                'timing_raw_ms':times})
            del model; torch.cuda.empty_cache()
            print(f'BENCHMARK {name} completed',flush=True)
    output=ROOT/'reports/final_v1'
    write_json(output/'inference_cost.json',{'results':results,'subjects_from_development':subjects,
               'test_data_loaded':False,'gpu':torch.cuda.get_device_name(0),'threads':4,'warmup_min_calls':10,'warmup_min_seconds':2.0,'repeats':15,
               'boundary':'CPU prefiltered float32 EEG epoch to predicted labels; includes Welch for power-feature models, fitted transforms, neural normalization and CPU/GPU transfers; excludes EDF/filtering/model loading and 3-second observation time',
               'caution':'One local Windows host; CPU classical versus CUDA neural; no claim of hardware-independent algorithm speed'})
    with (output/'inference_cost.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    lines=['# 本机推理成本','',
           '输入为已经滤波的64通道、3秒脑电片段；输出为预测类别。包括频带方法的Welch特征计算、训练得到的变换，以及神经网络归一化和CPU/GPU复制。',
           '不包括EDF读取、滤波、模型加载和3秒观测等待；不是在线系统端到端延迟。训练结束后串行测量，每条件预热至少10次且至少2秒、计时15次，原始计时保存在JSON中。',
           '传统方法用CPU四线程，神经网络用本机GPU。结果受硬件、功耗及系统调度影响，不能直接解释为算法本身的通用速度排名。','',
           '| 方法 | 设备 | 单试次中位数ms | 64试次批量中位数ms | 模型及缩放器MiB | 可训练参数 |',
           '|---|---|---:|---:|---:|---:|']
    for name in ALL_MODELS:
        one,many=[r for r in results if r['model']==name]
        lines.append(f"| {name} | {one['device']} | {one['median_ms']:.2f} | {many['median_ms']:.2f} | {one['artifact_bytes']/2**20:.3f} | {one['trainable_parameters'] or '不适用'} |")
    (output/'INFERENCE_COST.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__': main()
