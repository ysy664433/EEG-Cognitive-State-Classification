"""Create the completed study report, preserving the pre-test model choice."""
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from experiments.data import ROOT, write_json
from experiments.models import ALL_MODELS
from experiments.final_evaluation import FINAL
from experiments.study_report import summarize, bootstrap


def main():
    freeze=json.loads((FINAL/'freeze.json').read_text(encoding='utf-8'))
    status=json.loads((FINAL/'status.json').read_text(encoding='utf-8'))
    assert status['state']=='completed' and status['evaluations']==34
    rows=json.loads((FINAL/'summary.json').read_text(encoding='utf-8'))
    dev=json.loads((ROOT/'reports/study_v1/summary.json').read_text(encoding='utf-8'))
    table=[]; summaries={}
    for name in ALL_MODELS:
        selected=[r for r in rows if r['model']==name]
        summary=summarize(selected); summaries[name]=summary
        summary['seed_subject_ba']={str(r['seed']):r['subject_mean_balanced_accuracy'] for r in selected}
        summary['seed_mean_std']=float(np.std(list(summary['seed_subject_ba'].values()),ddof=1)) if len(selected)>1 else None
        cv=dev['groups']['E1'][f'{name}/baseline']
        table.append({'model':name,'development_subject_ba':cv['subject_mean_ba'],
                      'test_subject_ba':summary['subject_mean_ba'],'test_ci_low':summary['subject_bootstrap_95'][0],
                      'test_ci_high':summary['subject_bootstrap_95'][1],
                      'test_macro_f1':summary['mean_run_macro_f1'],'test_auc':summary['mean_run_auc'],
                      'n_test_subjects':summary['n_subjects'],'n_seeds':len(selected)})
    # Display in DEVELOPMENT order to avoid silently changing the selected model.
    table.sort(key=lambda r:r['development_subject_ba'],reverse=True)
    output=ROOT/'reports/final_v1'; output.mkdir(parents=True,exist_ok=True)
    with (output/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    paired={}
    for a,b in [('eegnet','shallow'),('eegnet','csp_svm'),('cnn_lstm','cnn')]:
        av,bv=summaries[a]['per_subject'],summaries[b]['per_subject']
        difference=np.array([av[s]-bv[s] for s in sorted(av)])
        paired[f'{a}_minus_{b}']={'mean':float(difference.mean()),'paired_subject_95':bootstrap(difference)}
    write_json(output/'summary.json',{'methods':summaries,'paired_differences':paired,
                                     'primary_selected_before_test':freeze['primary_model_selected_on_development'],
                                     'test_is_no_longer_blind':True})
    fig,ax=plt.subplots(figsize=(11,5))
    x=np.arange(len(table)); width=.38
    ax.bar(x-width/2,[r['development_subject_ba'] for r in table],width,label='5-fold development',color='#8baac1')
    ax.bar(x+width/2,[r['test_subject_ba'] for r in table],width,label='Frozen independent test',color='#2c7085')
    y=np.array([r['test_subject_ba'] for r in table]); lo=np.array([r['test_ci_low'] for r in table]); hi=np.array([r['test_ci_high'] for r in table])
    ax.errorbar(x+width/2,y,yerr=np.stack([y-lo,hi-y]),fmt='none',color='black',capsize=3)
    ax.set_xticks(x,[r['model'] for r in table],rotation=35,ha='right')
    ax.set_ylim(0,1); ax.axhline(.5,linestyle='--',color='gray'); ax.set_ylabel('Subject-mean balanced accuracy')
    ax.set_title('Frozen method comparison | test uncertainty resampled by subject')
    ax.legend(); fig.tight_layout(); fig.savefig(output/'comparison.png',dpi=170); plt.close(fig)
    # Choose diagnostics from development ranking and the predeclared seed.
    top=[r['model'] for r in table[:3]]
    fig,axes=plt.subplots(1,3,figsize=(11,3.5))
    for ax,name in zip(axes,top):
        row=next(r for r in rows if r['model']==name and r['seed']==17)
        cm=np.asarray(row['confusion_matrix'])
        ax.imshow(cm,cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>(cm.min()+cm.max())/2 else 'black')
        ax.set_xticks([0,1],['Left','Right']); ax.set_yticks([0,1],['Left','Right'])
        ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(f'{name} | seed 17')
    fig.tight_layout(); fig.savefig(output/'confusion_seed17.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4)); subjects=sorted(summaries[top[0]]['per_subject'])
    for name in top:
        ax.plot(subjects,[summaries[name]['per_subject'][s] for s in subjects],marker='o',label=name)
    ax.set_ylim(0,1); ax.set_ylabel('BA averaged within subject over seeds')
    ax.set_xticks(range(len(subjects)),subjects,rotation=45); ax.legend(); ax.axhline(.5,linestyle='--',color='gray')
    ax.set_title('Individual test subjects | three methods chosen by development rank')
    fig.tight_layout(); fig.savefig(output/'individual_subjects.png',dpi=160); plt.close(fig)
    text=['# 完成版：本地EEG模型比较与消融研究','',
          '已完成10套方法的五折跨被试开发评估、关键消融/敏感性分析，以及方案冻结后的独立测试。全部训练在本地进行，未推送或上传。','',
          '模型选择与解读见 [结果与建议](READOUT.md)，部署测量见 [本机推理成本](INFERENCE_COST.md)。','',
          f"在查看测试分数之前，依据开发集成绩选定的主模型是 **{freeze['primary_model_selected_on_development']}**，代表性单次运行固定seed=17，没有按测试成绩挑最好种子。",'',
          '## 独立测试','',
          '17名测试被试、765个试次。所有方法先在92名开发被试上完成重训，之后才统一加载测试数据。'
          '神经网络及随机森林5种子，确定性方法1次。种子在被试内平均，置信区间按17名被试重采样，不能把85次被试—种子组合当作85名独立被试。','',
          '| 方法 | 五折开发BA | 独立测试BA | 测试描述性95%区间 | 种子数 |','|---|---:|---:|---:|---:|']
    for r in table:
        text.append(f"| {r['model']} | {r['development_subject_ba']:.2%} | {r['test_subject_ba']:.2%} | {r['test_ci_low']:.2%}–{r['test_ci_high']:.2%} | {r['n_seeds']} |")
    text += ['', '表中不是种子集成模型的得分，而是各独立训练运行的被试成绩平均。开发折拟合58/59人，最终重训92人；两列训练规模与评价人群不同，不能把差值全部解释为过拟合或提升。',
             '', '![Comparison](comparison.png)','', '## 实验与证据入口','',
             '- 五折与E2–E6完整结果：[开发实验报告](../study_v1/RESULTS.md)。',
             '- 模型结构核对：[实现审计](../MODEL_AUDIT.md)。',
             '- 数据审计：[数据说明](../DATA_NOTES.md)。',
             '- [测试前冻结记录](frozen_protocol.json)已在打开测试集前提交到本地Git；原始顺序记录见 `runs/final_v1/freeze.json`、`all_training_complete.json`、`test_opened.json`。',
             '- 各模型权重、训练归一化参数、逐试次预测和逐被试指标保存在本地runs目录，不纳入Git。',
             '', '## 冻结配置与重复运行','',
             '| 方法 | 参数 | 固定训练轮数 | 测试BA种子间标准差 |',
             '|---|---|---:|---:|']
    for r in table:
        name=r['model']; spec=freeze['models'][name]; spread=summaries[name]['seed_mean_std']
        spread_text=f'{spread:.2%}' if spread is not None else '不适用（确定性方法）'
        text.append(f"| {name} | {json.dumps(spec['params'])} | {spec['epochs'] or '不适用'} | {spread_text} |")
    text += ['', '种子标准差反映相同17人上重复训练的波动，不是跨被试泛化的置信区间。',
             '', '![Individual subjects](individual_subjects.png)', '', '![Confusion matrices](confusion_seed17.png)',
             '', '以上三种方法按开发集排名选择展示，混淆矩阵统一取提前固定的seed=17。',
             '', '## 方法边界','',
             '- 测试集已完成终端评价，不再是盲测集。后续改模型不得继续拿这17人反复选型。',
             '- 超参数按内层候选投票固定，训练轮数取对应候选内层最佳轮数中位数；没有用测试结果选参数、阈值或轮数。',
             '- 搜索预算有限，低分不能证明某模型家族无效。EEGNet/Shallow是160Hz本地适配，不宣称精确复现原论文成绩。',
             '- 所有结果为该公开数据集的离线分类，不代表真实在线BCI、临床性能或方法创新。',
             '- 任务是左右手运动想象分类，不能扩展解释为注意力、情绪或任意认知状态识别。视觉提示和潜在眼动影响没有被单独排除；时间窗口实验也不足以证明模型只使用运动想象的神经活动。',
             '- 只有17名独立测试被试，个体差异和区间应与均值一起报告。',
             '- 训练期间存在共享GPU任务，训练秒数仅作运行记录，不用于公平硬件效率排名。']
    (output/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps({'primary':freeze['primary_model_selected_on_development'],'models':len(table),'test_subjects':17}),flush=True)


if __name__=='__main__': main()
