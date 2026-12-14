"""Independently recompute metrics and audit every prediction's subject boundary."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from experiments.data import ROOT, MANIFEST, CACHE, file_hash, write_json
from experiments.study import STUDY_ROOT, SOURCE_NAMES
from experiments.study_report import EXPECTED
from experiments.final_evaluation import FINAL


def recompute(path,result,truth):
    with path.open(encoding='utf-8') as stream: rows=list(csv.DictReader(stream))
    ids=[r['trial_id'] for r in rows]
    assert len(ids)==len(set(ids))
    assert all(truth[r['trial_id']]==(r['subject'],int(r['y_true'])) for r in rows)
    y=np.array([int(r['y_true']) for r in rows]); pred=np.array([int(r['y_pred']) for r in rows])
    scores=np.array([float(r['right_fist_score']) for r in rows]); assert np.isfinite(scores).all()
    assert abs(float(np.mean(y==pred))-result['accuracy'])<1e-12
    cm=[[int(np.sum((y==i)&(pred==j))) for j in (0,1)] for i in (0,1)]
    assert cm==result['confusion_matrix']
    assert abs(f1_score(y,pred,average='macro')-result['macro_f1'])<1e-12
    assert abs(roc_auc_score(y,scores)-result['roc_auc'])<1e-12
    subject_list=sorted(set(r['subject'] for r in rows))
    values=[]
    for subject in subject_list:
        mask=np.array([r['subject']==subject for r in rows])
        values.append(float(np.mean([np.mean(pred[mask&(y==k)]==k) for k in (0,1)])))
        recorded=next(r for r in result['per_subject'] if r['subject']==subject)
        assert recorded['n']==int(mask.sum())
        assert abs(values[-1]-recorded['balanced_accuracy'])<1e-12
    assert abs(float(np.mean(values))-result['subject_mean_balanced_accuracy'])<1e-12
    return subject_list,len(ids)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--include-final',action='store_true'); args=parser.parse_args()
    registration=json.loads((STUDY_ROOT/'registration.json').read_text(encoding='utf-8'))
    assert file_hash(MANIFEST)==registration['split_sha256']
    assert file_hash(ROOT/'reports/data_audit.json')==registration['data_audit_sha256']
    assert json.loads((ROOT/'configs/study.json').read_text(encoding='utf-8'))==registration['config']
    assert json.loads((ROOT/'configs/study_folds.json').read_text(encoding='utf-8'))==registration['folds']
    for name in SOURCE_NAMES:
        assert file_hash(ROOT/'experiments'/name)==registration['source_hashes'][name]
        assert file_hash(STUDY_ROOT/'source_snapshot'/name)==registration['source_hashes'][name]
    ablation=json.loads((STUDY_ROOT/'ablations_registration.json').read_text(encoding='utf-8'))
    assert file_hash(ROOT/'experiments/ablations.py')==ablation['source_hash']
    assert file_hash(ROOT/'experiments/window_data.py')==ablation['window_source_hash']
    split=json.loads(MANIFEST.read_text(encoding='utf-8'))
    window_audit=json.loads((ROOT/'reports/window_audit.json').read_text(encoding='utf-8'))
    assert set(r['subject'] for r in window_audit['subjects'])==set(split['train']+split['val'])
    for item in window_audit['subjects']:
        assert file_hash(ROOT/f"data/processed/windows4_v1/{item['subject']}.npz")==item['sha256']
        assert not item['excluded_from_common_set']
    names=split['train']+split['val']
    if args.include_final:
        assert json.loads((FINAL/'status.json').read_text(encoding='utf-8'))['state']=='completed'
        names+=split['test']
    truth={}; audit=json.loads((ROOT/'reports/data_audit.json').read_text(encoding='utf-8'))
    for subject in names:
        path=CACHE/f'{subject}.npz'
        assert file_hash(path)==audit['cache_hashes'][path.name]
        with np.load(path) as data:
            truth.update({i:(subject,int(y)) for i,y in zip(data['trial_ids'],data['y'])})
    paths=list(STUDY_ROOT.glob('fold_*/*/outer_seed_*/metrics.json'))+list((STUDY_ROOT/'ablations').rglob('metrics.json'))
    counts=Counter(); checked_rows=0
    for path in paths:
        result=json.loads(path.read_text(encoding='utf-8')); counts[result['group']]+=1
        subjects,n=recompute(path.parent/'outer_predictions.csv',result,truth); checked_rows+=n
        assert not set(subjects)&set(split['test'])
        identity=json.loads((STUDY_ROOT/result['checkpoint']/'selection.json').read_text(encoding='utf-8'))['identity']
        assert not set(subjects)&set(identity['train_subjects']+identity['val_subjects'])
        assert not set(identity['train_subjects'])&set(identity['val_subjects'])
        expected=[r for r,(s,y) in truth.items() if s in subjects]
        assert n==len(expected)
    assert dict(counts)==EXPECTED,(counts,EXPECTED)
    for draw in (17,42,73):
        previous=set()
        for n in (10,20,40,60):
            selected=json.loads((STUDY_ROOT/f'ablations/E5/n{n}_draw{draw}/eegnet/seed_{draw}/selection.json').read_text(encoding='utf-8'))
            current=set(selected['identity']['train_subjects'])
            assert len(current)==n and previous<=current
            previous=current
    final_count=0
    if args.include_final:
        freeze=json.loads((FINAL/'freeze.json').read_text(encoding='utf-8'))
        for name,digest in freeze['source_hashes'].items():
            assert file_hash(ROOT/'experiments'/name)==digest
        assert freeze['study_registration_sha256']==file_hash(STUDY_ROOT/'registration.json')
        assert freeze['ablation_registration_sha256']==file_hash(STUDY_ROOT/'ablations_registration.json')
        for path in FINAL.glob('*/seed_*/test_metrics.json'):
            result=json.loads(path.read_text(encoding='utf-8'))
            subjects,n=recompute(path.parent/'test_predictions.csv',result,truth)
            assert set(subjects)==set(split['test']) and n==765
            fitted=json.loads((path.parent/'fit_complete.json').read_text(encoding='utf-8'))
            assert fitted['freeze_sha256']==file_hash(FINAL/'freeze.json')
            assert fitted['n_train']==4152 and fitted['test_loaded'] is False
            final_count+=1; checked_rows+=n
        assert final_count==34
    report={'state':'passed','development_evaluations':dict(counts),'final_evaluations':final_count,
            'prediction_rows_checked':checked_rows,'checks':['source snapshot hashes','baseline/window cache hashes','registered config/splits/audit',
            'prediction IDs/labels','train/inner/outer disjointness','no test in development',
            'independent Accuracy/confusion/Macro-F1/AUC/each-subject BA recomputation','nested subject-count subsets'],
            'test_loaded_by_this_check':args.include_final}
    write_json(ROOT/'reports'/('final_verification.json' if args.include_final else 'study_verification.json'),report)
    print(json.dumps(report),flush=True)


if __name__=='__main__': main()
