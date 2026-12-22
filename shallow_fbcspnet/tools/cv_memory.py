"""独立进程估计单条推理的进程工作集，Windows 专用。"""
import ctypes
import json
from .cv_probe import torch,OUT,FOLDS,Predictor,INPUT_DIR,np

def working_set():
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_uint32),('faults',ctypes.c_uint32)]+[
            (k,ctypes.c_size_t) for k in ['peak','current','a','b','c','d','e','f']]
    data=Counters()
    data.cb=ctypes.sizeof(data)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(data),data.cb):
        raise ctypes.WinError()
    return dict(peak_MiB=data.peak/2**20,current_MiB=data.current/2**20)

if __name__=='__main__':
    torch.set_num_threads(4)
    model=Predictor(FOLDS[0]/'refit.pth')
    with np.load(INPUT_DIR/(model.info['cv']['test_ids'][0]+'.npz')) as z:
        x=z['X'][0].copy()
    result={'loaded':working_set()}
    for i in range(60):
        model.predict(x)
    result['after']=working_set()
    print(result)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'working_set.json').write_text(json.dumps(result,indent=2),encoding='utf8')
