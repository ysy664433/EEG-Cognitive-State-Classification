"""Aggregate paired subject results; never treat trials/seeds as independent people."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from experiments.data import ROOT, write_json
from experiments.models import ALL_MODELS
from experiments.study import STUDY_ROOT

EXPECTED={"E1":110,"E2":20,"E3":40,"E4":16,"E5":24,"E6":80}


def records():
    result=[]
    for path in sorted(STUDY_ROOT.glob("fold_*/*/outer_seed_*/metrics.json")):
        result.append(json.loads(path.read_text(encoding="utf-8")))
    for path in sorted((STUDY_ROOT/"ablations").rglob("metrics.json")):
        result.append(json.loads(path.read_text(encoding="utf-8")))
    return result


def per_subject(rows):
    values=defaultdict(list)
    for row in rows:
        for subject in row["per_subject"]:
            values[subject["subject"]].append(subject["balanced_accuracy"])
    return {s:float(np.mean(v)) for s,v in sorted(values.items())}


def bootstrap(values,seed=20261212):
    values=np.asarray(values,dtype=float)
    rng=np.random.default_rng(seed)
    means=np.mean(values[rng.integers(0,len(values),size=(10000,len(values)))],axis=1)
    return np.quantile(means,[.025,.975]).tolist()


def summarize(rows):
    subjects=per_subject(rows)
    values=list(subjects.values())
    return {"subject_mean_ba":float(np.mean(values)),"subject_bootstrap_95":bootstrap(values),
            "n_subjects":len(values),"n_evaluations":len(rows),"per_subject":subjects,
            "mean_run_accuracy":float(np.mean([r["accuracy"] for r in rows])),
            "mean_run_macro_f1":float(np.mean([r["macro_f1"] for r in rows])),
            "mean_run_auc":float(np.mean([r["roc_auc"] for r in rows]))}


def paired_change(current,reference):
    common=sorted(set(current['per_subject'])&set(reference['per_subject']))
    differences=np.array([current['per_subject'][s]-reference['per_subject'][s] for s in common])
    return {'mean_difference':float(differences.mean()),'paired_subject_95':bootstrap(differences),
            'n_subjects':len(common)}


def ablation_outputs(result,output):
    """Compare only paired subjects under the same evaluation protocol."""
    groups=result['groups']; effects=[]
    for group in ('E2','E3','E6'):
        for label,summary in groups[group].items():
            model=label.split('/')[0]
            baseline=groups['E1'].get(f'{model}/baseline')
            if baseline:
                effects.append({'group':group,'condition':label,'reference':f'{model}/E1_baseline',
                                **paired_change(summary,baseline)})
    for group,reference_condition in (('E4','start1_len1'),('E5','n60')):
        for label,summary in groups[group].items():
            model,condition=label.split('/')
            baseline=groups[group].get(f'{model}/{reference_condition}')
            if baseline and condition!=reference_condition:
                effects.append({'group':group,'condition':label,'reference':f'{model}/{reference_condition}',
                                **paired_change(summary,baseline)})
    for model in ('csp_svm','eegnet'):
        a,b=f'{model}/start1_len2',f'{model}/start0_len2'
        if a in groups['E4'] and b in groups['E4']:
            effects.append({'group':'E4','condition':a,'reference':b,
                            **paired_change(groups['E4'][a],groups['E4'][b])})
    write_json(output/'paired_ablation_changes.json',effects)
    fig,axes=plt.subplots(2,3,figsize=(15,8)); axes=axes.ravel()
    specifications=[('E2',['baseline','drop_0','drop_1','drop_2','drop_3'],['All','No 4-8','No 8-13','No 13-30','No 30-40'],['band_svm']),
                    ('E3',['baseline','motor15','central3'],['64','15 motor','3 central'],['csp_svm','eegnet']),
                    ('E4',['start0_len2','start1_len1','start1_len2','start1_len3'],['0-2 s','1-2 s','1-3 s','1-4 s'],['csp_svm','eegnet']),
                    ('E5',['n10','n20','n40','n60'],['10','20','40','60'],['csp_svm','eegnet']),
                    ('E6',['baseline','noise20','noise10','drop1','drop4'],['Clean','20 dB','10 dB','Drop 1','Drop 4'],['csp_svm','eegnet'])]
    for ax,(group,conditions,labels,models) in zip(axes,specifications):
        for model in models:
            ys=[]
            for condition in conditions:
                source=groups['E1'] if condition=='baseline' else groups[group]
                item=source.get(f'{model}/{condition}')
                ys.append(item['subject_mean_ba'] if item else np.nan)
            ax.plot(range(len(conditions)),ys,marker='o',label=model)
        ax.set_xticks(range(len(conditions)),labels,rotation=25,ha='right')
        ax.set_ylim(.4,.9); ax.axhline(.5,color='gray',linestyle='--',alpha=.5)
        titles={'E2':'E2: Band removal (Hz)','E3':'E3: Electrode channels','E4':'E4: Observation windows',
                'E5':'E5: Number of training subjects','E6':'E6: Input perturbations'}
        ax.set_ylabel('Subject-mean BA'); ax.set_title(titles[group]); ax.legend(fontsize=8)
    axes[-1].axis('off')
    axes[-1].text(0,.9,'E2/E3/E6: 92 outer subjects\nE4/E5: 16 sensitivity subjects\n\nMeans shown; paired subject intervals\nare saved in paired_ablation_changes.json.\n\nCurves connect conditions only;\nthey do not imply a continuous relationship.',va='top',fontsize=11)
    fig.tight_layout(); fig.savefig(output/'ablations.png',dpi=160); plt.close(fig)
    return effects


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--allow-partial",action="store_true")
    args=parser.parse_args()
    rows=records()
    counts={group:sum(r["group"]==group for r in rows) for group in EXPECTED}
    if not args.allow_partial:
        assert counts==EXPECTED, (counts,EXPECTED)
    output=ROOT/"reports/study_v1"
    output.mkdir(parents=True,exist_ok=True)
    result={"counts":counts,"expected":EXPECTED,"test_evaluated":False,"groups":{}}
    for group in EXPECTED:
        conditions=defaultdict(list)
        for row in rows:
            if row["group"]==group:
                conditions[(row["model"],row.get("condition","baseline"))].append(row)
        result["groups"][group]={f"{m}/{c}":summarize(v) for (m,c),v in sorted(conditions.items())}
    main_rows=result["groups"]["E1"]
    comparisons=[]
    for a,b in (("eegnet","shallow"),("eegnet","csp_svm"),("cnn_lstm","cnn")):
        if f"{a}/baseline" not in main_rows or f"{b}/baseline" not in main_rows:
            continue
        av=main_rows[f"{a}/baseline"]["per_subject"]; bv=main_rows[f"{b}/baseline"]["per_subject"]
        common=sorted(set(av)&set(bv))
        differences=np.array([av[s]-bv[s] for s in common])
        comparisons.append({"comparison":f"{a} minus {b}","mean_difference":float(differences.mean()),
                            "paired_subject_bootstrap_95":bootstrap(differences),"n_subjects":len(common)})
    result["paired_comparisons"]=comparisons
    result['paired_ablation_changes']=ablation_outputs(result,output)
    result['seed_means']={}
    for name in ALL_MODELS:
        selected=[r for r in rows if r['group']=='E1' and r['model']==name]
        result['seed_means'][name]={str(seed):float(np.mean(list(per_subject([r for r in selected if r['seed']==seed]).values())))
                                    for seed in sorted(set(r['seed'] for r in selected))}
    selected_runs=[]
    for row in rows:
        if row['group']!='E1': continue
        fit=json.loads((STUDY_ROOT/row['checkpoint']/'selection.json').read_text(encoding='utf-8'))
        selected_runs.append({'fold':row['fold'],'model':row['model'],'seed':row['seed'],
                              'params':json.dumps(fit['identity']['params'],sort_keys=True),
                              'best_epoch':fit.get('best_epoch'),'epochs_run':fit.get('epochs_run'),
                              'inner_subject_ba':fit['validation']['subject_mean_balanced_accuracy'],
                              'trainable_parameters':fit.get('trainable_parameters')})
    if selected_runs:
        with (output/'selected_parameters.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(selected_runs[0])); writer.writeheader(); writer.writerows(selected_runs)
    result['best_epoch_at_cap']=[r for r in selected_runs if r['best_epoch']==100]
    write_json(output/"summary.json",result)
    ordered=sorted(main_rows.items(),key=lambda item:item[1]["subject_mean_ba"],reverse=True)
    if ordered:
        labels=[k.split('/')[0] for k,v in ordered]
        means=np.array([v['subject_mean_ba'] for k,v in ordered])
        bounds=np.array([v['subject_bootstrap_95'] for k,v in ordered])
        fig,ax=plt.subplots(figsize=(10,5))
        ax.barh(labels,means,color='#316b8e')
        ax.errorbar(means,np.arange(len(labels)),xerr=np.stack([means-bounds[:,0],bounds[:,1]-means]),fmt='none',color='black',capsize=3)
        ax.invert_yaxis(); ax.set_xlim(0,1); ax.axvline(.5,color='gray',linestyle='--')
        ax.set_xlabel('Subject-mean balanced accuracy; subject bootstrap 95% interval')
        ax.set_title('Nested subject holdout | development-only evaluation')
        fig.tight_layout(); fig.savefig(output/'main_comparison.png',dpi=160); plt.close(fig)
    table=[]
    for group,items in result['groups'].items():
        for label,summary in items.items():
            table.append({'group':group,'method_condition':label,'mean_ba':summary['subject_mean_ba'],
                          'ci_low':summary['subject_bootstrap_95'][0],'ci_high':summary['subject_bootstrap_95'][1],
                          'subjects':summary['n_subjects'],'evaluations':summary['n_evaluations']})
    with (output/'all_conditions.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    text=['# 五折、多种子与消融实验报告','',
          '本报告只汇总开发阶段实际保存的外层预测，不含终端测试成绩。终端测试状态和结果另见最终报告。完成数量：',
          '', '| 组别 | 已完成/预定评价 |','|---|---:|']
    text += [f'| {g} | {counts[g]}/{EXPECTED[g]} |' for g in EXPECTED]
    text += ['', '## E1：跨被试主实验','',
             '每折用58/59名被试训练、15名被试进行内层选择，18/19名独立被试外层评价。'
             '五折覆盖92名开发被试。神经网络与随机森林3种子，确定性方法不制造重复。',
             '', '| 方法 | 被试平均BA | 描述性95%区间 | 被试数 |','|---|---:|---:|---:|']
    for label,s in ordered:
        low,high=s['subject_bootstrap_95']
        text.append(f"| {label.split('/')[0]} | {s['subject_mean_ba']:.2%} | {low:.2%}–{high:.2%} | {s['n_subjects']} |")
    text += ['', '种子先在被试内平均，再对被试平均。bootstrap按被试重采样，不能当作对全部未来用户的保证；不同折训练集共享数据。',
             '', '![Main comparison](main_comparison.png)', '', '## 配对差异','']
    for r in comparisons:
        lo,hi=r['paired_subject_bootstrap_95']
        text.append(f"- {r['comparison']}：{r['mean_difference']*100:.2f}个百分点，配对被试区间[{lo*100:.2f}, {hi*100:.2f}]。")
    for group in ('E2','E3','E4','E5','E6'):
        text += ['', f'## {group}','', '| 方法/条件 | 平均BA | 被试数 |','|---|---:|---:|']
        for label,s in result['groups'][group].items():
            text.append(f"| {label} | {s['subject_mean_ba']:.2%} | {s['n_subjects']} |")
    text += ['', '![Ablations](ablations.png)', '',
             '条件间配对差异和描述性区间见 `paired_ablation_changes.json`；不将大量未校正比较解释为显著性证据。各随机种子的跨折均值见 `summary.json` 的seed_means。',
             '', '每折选中的参数、轮数及神经网络参数量见 `selected_parameters.csv`。',
             f"选中运行中，最佳内层轮数恰在100轮上限的有{len(result['best_epoch_at_cap'])}次；名单保存在summary.json。该检查本身不证明模型已充分收敛或达到最优。"]
    text += ['', '## 边界','',
             '- E2/E3/E6使用五折外层被试。E4/E5使用固定原验证16人作外层敏感性分析，其余76人内再留16人做早停/选择，最多60人拟合。不能把它们混为同一个评估协议。',
             '- E5的三组重复同时包含训练人群抽样和初始化变化；同一人的重复评价不是新增独立被试。',
             '- 所有条件的选参发生在内层。搜索空间有限，不宣称各模型已达到最优。',
             '- CNN/CNN-LSTM共用卷积前端，但读出、参数量及分类头Dropout不同；这是结构对照，不是仅改变一个因素的严格消融。',
             '- EEGNet/Shallow是经过结构核对的本地适配；不同框架、优化器、采样率和数据协议不等同于原论文精确复现。',
             '- 当前离线双向滤波不代表实时系统。噪声/通道置零是受控扰动，不等同于真实电极故障、眼电或肌电。',
             '- 初轮结果已用于制定开发方案；主实验属于开发研究。终端测试必须在方案冻结及全部重训后开启，另见最终报告。']
    (output/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(counts),flush=True)


if __name__=='__main__':
    main()
