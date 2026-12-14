"""Synthetic check of train-only final refitting and terminal holdout gates."""
import json
import tempfile
from pathlib import Path
import torch
from threadpoolctl import threadpool_limits
from experiments.data import ROOT, write_json
from experiments.selfcheck import synthetic
from experiments.final_evaluation import freeze, load_terminal_holdout, fit_final_neural
from experiments.study_models import neural


def main():
    try:
        freeze()
    except AssertionError:
        pass
    else:
        raise AssertionError("Run this gate check before development completes")
    try:
        load_terminal_holdout({})
    except AssertionError:
        pass
    else:
        raise AssertionError("Holdout was opened before final fitting")
    config=json.loads((ROOT/'configs/study.json').read_text(encoding='utf-8'))
    config['batch_size']=8
    spec={'params':{'lr':.001,'kernel':40},'epochs':2}
    train=synthetic(16,'SYNTHETIC',17)
    with tempfile.TemporaryDirectory() as directory,threadpool_limits(4):
        path=Path(directory)
        fit_final_neural('eegnet',train,spec,17,config,path)
        history=json.loads((path/'history.json').read_text(encoding='utf-8'))
        assert len(history)==2 and all(not any('val' in k or 'test' in k for k in row) for row in history)
        model=neural('eegnet',64,480,spec['params'])
        model.load_state_dict(torch.load(path/'weights.pt',map_location='cpu',weights_only=True))
    write_json(ROOT/'reports/final_gate_checks.json',{
        'evidence':'Synthetic software checks, no test data loaded',
        'incomplete_development_blocks_freeze':'passed','incomplete_refit_blocks_test_loading':'passed',
        'train_only_fixed_epochs_and_checkpoint_reload':'passed'})
    print('PASS final freeze/refit/evaluation gates',flush=True)


if __name__=='__main__': main()
