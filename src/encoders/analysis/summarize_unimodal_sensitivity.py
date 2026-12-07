"""Validation-only five-seed U09 sensitivity comparison. No encoder replacement."""
import json, math
import numpy as np
import pandas as pd
from scipy.stats import t
from src.evaluation.evaluator import binary_metrics
from src.training.unimodal_sensitivity import ROOT,RUNS,ANALYSIS,SEEDS,read,once,sha,load_plan

METRICS=['loss','AUROC','AUPRC','Brier','Sensitivity','Specificity','F1']
BASE={'cxr':'cxr_current_full','ecg':'ecg_current_weighted_lr001'}

def sample_summary(a):
    a=np.asarray(a,dtype=float)
    if a.shape!=(5,) or not np.isfinite(a).all():raise ValueError('Expected five finite seed values')
    return dict(mean=float(a.mean()),sample_sd=float(a.std(ddof=1)))

def paired_summary(a,b):
    d=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    out=sample_summary(d);margin=float(t.ppf(.975,4)*out['sample_sd']/math.sqrt(5))
    out.update(ci95_low=out['mean']-margin,ci95_high=out['mean']+margin,
               positive_seeds=int((d>0).sum()),zero_seeds=int((d==0).sum()),
               values=d.tolist())
    return out

def curve_stats(history,best_epoch):
    if not history or len({r['epoch'] for r in history})!=len(history):raise ValueError('History coverage')
    best=next(h for h in history if h['epoch']==best_epoch)
    first=history[:3];last=history[-3:]
    train_change=float(np.mean([r['train_loss'] for r in last])-np.mean([r['train_loss'] for r in first]))
    ap_change=float(np.mean([r['validation']['AUPRC'] for r in last])-best['validation']['AUPRC'])
    loss_change=float(np.mean([r['validation']['loss'] for r in last])-best['validation']['loss'])
    return dict(epochs=len(history),best_epoch=best_epoch,
        train_first3_mean=float(np.mean([r['train_loss'] for r in first])),
        train_last3_mean=float(np.mean([r['train_loss'] for r in last])),
        train_loss_change_last3_vs_first3=train_change,
        validation_AUPRC_last3_minus_best=ap_change,validation_loss_last3_minus_best=loss_change,
        late_overfit_flag=bool(best_epoch<len(history) and train_change<0 and (ap_change<0 or loss_change>0)),
        train_AUPRC_available=False)

def summarize(expected_sha):
    p=load_plan(expected_sha);rows=[];curves=[];identity=None
    for entry in p['runs']:
        run=RUNS/entry['run_id'];m=read(run/'run_manifest.json')
        if m['status']!='COMPLETE' or m['plan_sha256']!=expected_sha:raise ValueError('Incomplete/mixed-version run')
        for n,h in m['artifacts'].items():
            if sha(run/n)!=h:raise ValueError('Run artifact changed: '+str(run/n))
        result=read(run/'metrics.json')
        pred=pd.read_parquet(run/'predictions.parquet')
        if set(pred.split)!={'validation'} or len(pred)!=418 or not pred.sample_id_hash.is_unique:
            raise ValueError('Wrong split/prediction coverage')
        current=pred.set_index('sample_id_hash').label.sort_index()
        if identity is None:identity=current
        elif not current.equals(identity):raise ValueError('Unpaired patient/label comparison')
        metrics=binary_metrics(pred.label.to_numpy(),pred.probability.to_numpy(),threshold=.5)
        recorded=result['validation']
        for k in ['AUROC','AUPRC','Brier','F1','Sensitivity','Specificity']:
            if abs(metrics[k]-recorded[k])>1e-12:raise ValueError('Metric recompute mismatch')
        hist=read(run/'history.json');best=int(result['best_epoch'])
        for h in hist:
            curves.append(dict(run_id=entry['run_id'],candidate=entry['candidate'],modality=entry['modality'],
                seed=entry['seed'],epoch=h['epoch'],train_loss=h['train_loss'],
                validation_loss=h['validation']['loss'],validation_AUPRC=h['validation']['AUPRC'],
                validation_Brier=h['validation']['Brier'],is_selected_epoch=h['epoch']==best,
                trainable_parameters=h.get('trainable_parameters'),seconds=h['seconds']))
        row=dict(run_id=entry['run_id'],candidate=entry['candidate'],modality=entry['modality'],
                 seed=entry['seed'],reused=entry['reuse'],**{k:recorded[k] for k in METRICS},
                 mean_probability=float(pred.probability.mean()),**curve_stats(hist,best))
        rows.append(row)
    raw=pd.DataFrame(rows)
    if len(raw)!=35:raise ValueError('Expected 7 x 5 records')
    groups={};summary_rows=[];comparisons={}
    for candidate,frame in raw.groupby('candidate',sort=True):
        frame=frame.sort_values('seed')
        if frame.seed.tolist()!=SEEDS:raise ValueError('Seed coverage mismatch')
        group={k:sample_summary(frame[k].to_numpy()) for k in METRICS+['mean_probability']}
        group.update(modality=frame.modality.iloc[0],late_overfit_seeds=int(frame.late_overfit_flag.sum()))
        groups[candidate]=group
        summary_rows.append(dict(candidate=candidate,modality=group['modality'],
            **{k+'_'+suffix:group[k][suffix] for k in METRICS+['mean_probability'] for suffix in ['mean','sample_sd']},
            late_overfit_seeds=group['late_overfit_seeds']))
    for candidate,frame in raw.groupby('candidate',sort=True):
        modality=frame.modality.iloc[0]
        base=raw[raw.candidate.eq(BASE[modality])].sort_values('seed')
        frame=frame.sort_values('seed')
        comp={k:paired_summary(frame[k],base[k]) for k in ['AUPRC','Brier','AUROC']}
        for k in ['AUPRC','Brier','AUROC']:
            denom=float(base[k].mean())
            comp[k]['relative_mean_change_percent']=100*comp[k]['mean']/denom if denom else None
        comp['clear_stable_improvement']=bool(candidate!=BASE[modality] and comp['AUPRC']['mean']>0
            and comp['AUPRC']['positive_seeds']>=4 and comp['AUPRC']['ci95_low']>0
            and comp['Brier']['mean']<=0)
        comp['baseline_candidate']=BASE[modality];comparisons[candidate]=comp
    decisions={}
    for modality in ['cxr','ecg']:
        ids=[c for c in groups if groups[c]['modality']==modality]
        ranked=sorted(ids,key=lambda c:(-groups[c]['AUPRC']['mean'],groups[c]['Brier']['mean'],c))
        best=ranked[0];positive=comparisons[best]['clear_stable_improvement']
        decisions[modality]=dict(best_validation_candidate=best,
            clear_stable_improvement=positive,ranked_candidates=ranked,
            action='RECOMMEND_USER_REVIEW_ONLY' if positive else 'KEEP_ORIGINAL_AND_STOP',
            encoder_replaced=False,additional_search_authorized=False)
    output=dict(status='COMPLETE',plan_sha256=expected_sha,selection_split='validation',
        evaluation_type='real_gt',n_admissions=418,n_positives=53,seeds=SEEDS,
        records=rows,groups=groups,paired_comparisons=comparisons,decisions=decisions,
        controls_reused=10,new_trainings=25,total_comparisons=35,
        original_models_replaced=False,test_used=False,Labs_retrained=False,
        limitations=['Small predeclared validation-only sensitivity; no test performance conclusion.',
          'Paired seed t intervals are descriptive and unadjusted for search multiplicity, not patient-level confidence intervals.',
          'Repeated historical use of validation and prior test exposure remain study limitations.',
          'Weighted training BCE is not directly comparable to unweighted validation BCE or across different class weights.'],
        downstream_if_later_replaced=['Encoder-dependent U10 embeddings and models, full-reference/teacher and dependent comparisons.',
          'U12 teacher targets, candidate search, selected five seeds, predictions and comparison statistics.',
          'U11 frozen masks are reused without regeneration.'])
    ANALYSIS.mkdir(parents=True,exist_ok=True)
    once(ANALYSIS/'sensitivity_statistics.json',output)
    for name,frame in [('per_seed_results.csv',raw),('five_seed_summary.csv',pd.DataFrame(summary_rows)),('training_curves.csv',pd.DataFrame(curves))]:
        with (ANALYSIS/name).open('x',encoding='utf-8-sig',newline='') as handle:frame.to_csv(handle,index=False)
    lines=['# U09独立敏感性实验结果','', '仅训练/验证，5种子均值±样本SD。全部旧模型保持不变。','',
           '|配置|验证AUPRC|验证Brier|后期过拟合种子|','|---|---:|---:|---:|']
    for c in sorted(groups):
        g=groups[c]
        lines.append(f"|{c}|{g['AUPRC']['mean']:.6f} ± {g['AUPRC']['sample_sd']:.6f}|{g['Brier']['mean']:.6f} ± {g['Brier']['sample_sd']:.6f}|{g['late_overfit_seeds']}/5|")
    lines.extend(['','## 决定',''])
    for mod,d in decisions.items():
        lines.append(f"- {mod}: {d['best_validation_candidate']}; {d['action']}。未替换encoder。")
    lines.extend(['','配对差及描述性95%区间见sensitivity_statistics.json；原始35行及全部曲线另存CSV。','未进行测试推理；失败/错误若存在则本汇总不会生成。',''])
    once(ANALYSIS/'results.md','\n'.join(lines))
    return output

