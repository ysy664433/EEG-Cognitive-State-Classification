"""Checks of exact convolution fusion, nested partitions, and real checkpoint boundary."""
import copy
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from experiments.data import ROOT, MANIFEST, write_json
from experiments.models import ShallowFBCSPNet
from experiments.run import seed_all
from experiments.selfcheck import synthetic
from experiments.study_models import FusedShallow
from experiments.study_data import folds, DataPool
from experiments.study import train_candidate, evaluate, STUDY_ROOT


def main():
    seed_all(17)
    reference = ShallowFBCSPNet(3,160).double().eval()
    fused = FusedShallow(3,160).double().eval()
    fused.load_state_dict(reference.state_dict())
    x = torch.randn(2,3,160,dtype=torch.float64,requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    a, b = reference(x), fused(y)
    torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
    a.square().sum().backward(); b.square().sum().backward()
    torch.testing.assert_close(x.grad,y.grad,atol=1e-9,rtol=1e-9)
    for pa,pb in zip(reference.parameters(),fused.parameters()):
        torch.testing.assert_close(pa.grad,pb.grad,atol=1e-8,rtol=1e-8)
    config=json.loads((ROOT/'configs/study.json').read_text(encoding='utf-8'))
    partition=folds(config)
    split=json.loads(MANIFEST.read_text(encoding='utf-8'))
    assert sorted(s for f in partition for s in f['outer'])==sorted(split['train']+split['val'])
    try:
        DataPool().load(split['test'][:1])
    except ValueError:
        pass
    else:
        raise AssertionError('Test guard missing')
    config.update(max_epochs=2,min_epochs=1,patience=1,batch_size=8)
    train,val,outer=synthetic(32,'TRAIN',1),synthetic(16,'INNER',2),synthetic(16,'OUTER',3)
    base=STUDY_ROOT/'software_check'
    base.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as temporary, threadpool_limits(4):
        for name,params in [('eegnet',{'lr':.001,'kernel':40}),('shallow',{'lr':.001}),
                            ('lstm',{'lr':.001,'readout':'mean'}),('cnn_lstm',{'lr':.001,'readout':'mean'})]:
            path=Path(temporary)/name
            result=train_candidate(name,train,val,params,17,config,path)
            evaluation=evaluate(name,path,outer,config,path/'outer',{'group':'synthetic_check'})
            assert np.isfinite(evaluation['subject_mean_balanced_accuracy'])
            try:
                evaluate(name,path,val,config,path/'bad_outer',{})
            except AssertionError:
                pass
            else:
                raise AssertionError('Outer overlap guard missing')
            print('PASS nested fit/evaluate/reload:',name,flush=True)
    write_json(ROOT/'reports/study_checks.json',{
        'evidence':'Software checks only, synthetic predictions are not EEG results',
        'fused_shallow_double_precision_logits_and_gradients':'passed',
        'five_folds_exact_development_coverage':'passed','test_loader_guard':'passed',
        'outer_overlap_guard':'passed','neural_fit_reload_evaluation':'passed'})
    print('PASS all study checks',flush=True)


if __name__=='__main__':
    main()
