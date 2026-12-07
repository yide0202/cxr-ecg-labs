"""Summarize the matched-current-cohort 15 single-modality runs, validation only."""
import json,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import yaml
from scipy import stats
from src.data.features_checks import ROOT,digest,verify_lineage
from src.data.tri_modal_dataset import sample_hash
from src.evaluation.evaluator import binary_metrics
from src.training.run_temporal_labs import once

def main():
    c,h=verify_lineage();val=c[c.split.eq('validation')].copy()
    val['sample_id_hash']=[sample_hash(s) for s in val.sample_id]
    gt=val.set_index('sample_id_hash').hospital_expire_flag
    rows=[];protection={};preds={}
    plan=json.loads((ROOT/'05_configs/imaging_g3_seed_plan.json').read_text())
    entries=[(e['modality'],e['run_id'],e['seed']) for e in plan['runs']]
    entries += [('labs',f'labs_seed{n:02d}_g3_focal',20260903+n) for n in range(1,6)]
    for modality,run_id,seed in entries:
        p=ROOT/'06_runs'/run_id
        m=json.loads((p/'run_manifest.json').read_text())
        assert m['status']=='COMPLETE' and m['cohort_sha256']==h and m['seed']==seed
        assert m['test_evaluations']==0
        for name,sha in m['artifacts'].items():assert digest(p/name)==sha
        pred=pd.read_parquet(p/'predictions.parquet')
        assert pred.sample_id_hash.is_unique and set(pred.sample_id_hash)==set(gt.index)
        pred=pred.set_index('sample_id_hash').loc[gt.index]
        assert np.array_equal(pred.label.to_numpy(),gt.to_numpy())
        assert set(pred.split)=={'validation'}
        assert set(pred.modality_mask)=={{'cxr':'100','ecg':'010','labs':'001'}[modality]}
        a=binary_metrics(pred.label.to_numpy(),pred.probability.to_numpy())
        stored=json.loads((p/'metrics.json').read_text())['validation']
        for name in ['AUROC','AUPRC','Brier','F1','Sensitivity','Specificity']:
            assert abs(a[name]-stored[name])<1e-12
        history=json.loads((p/'history.json').read_text())
        config=yaml.safe_load((p/'config.yaml').read_text())
        assert all(z['train_samples']==5416 for z in history)
        assert all(np.isfinite([z['train_loss'],z['max_preclip_grad_norm'],z['validation']['loss']]).all() for z in history)
        row={'modality':modality,'run_id':run_id,'seed':seed,'status':m['status'],
            'epochs':len(history),'best_epoch':stored.get('best_epoch',m['best_epoch']),
            'cohort_sha256':h,'validation_n':len(pred),'test_evaluated':False,
            'mean_probability':float(pred.probability.mean()),'amp_skips':sum(z['amp_skips'] for z in history),
            'validation_loss':float(stored['loss']),
            'minimum_validation_loss':min(float(z['validation']['loss']) for z in history),
            'selected_loss_over_minimum':float(stored['loss'])/min(float(z['validation']['loss']) for z in history),
            'first3_train_loss_mean':float(np.mean([z['train_loss'] for z in history[:3]])),
            'last3_train_loss_mean':float(np.mean([z['train_loss'] for z in history[-3:]])),
            'last3_validation_loss_mean':float(np.mean([z['validation']['loss'] for z in history[-3:]])),
            'selected_before_CXR_unfreeze':bool(modality=='cxr' and m['best_epoch']<=config['freeze_epochs']),
            'early_stopped':bool(len(history)<config['max_epochs']),
            **{k:a[k] for k in ['AUROC','AUPRC','Brier','F1','Sensitivity','Specificity','prevalence']}}
        rows.append(row);preds[run_id]=pred.probability.to_numpy()
        for file in ['run_manifest.json','config.yaml','history.json','metrics.json','predictions.parquet','best.ckpt']:
            protection[str((p/file).relative_to(ROOT)).replace('\\','/')]=digest(p/file)
    table=pd.DataFrame(rows);summary=[]
    for modality,g in table.groupby('modality',sort=False):
        assert len(g)==5 and set(g.seed)==set(range(20260904,20260909))
        s={'modality':modality,'seeds':5,'all_AUPRC_above_prevalence':bool((g.AUPRC>g.prevalence).all())}
        for metric in ['AUPRC','AUROC','Brier','Sensitivity','Specificity','F1','mean_probability','validation_loss']:
            x=g[metric].to_numpy();sd=float(x.std(ddof=1))
            s[metric]={'mean':float(x.mean()),'sample_sd':sd,'minimum':float(x.min()),'maximum':float(x.max()),
                'seed_mean_t95_ci':([float(x.mean()),float(x.mean())] if sd==0 else list(map(float,stats.t.interval(.95,4,loc=x.mean(),scale=sd/np.sqrt(5)))))}
        s['AUPRC']['relative_above_prevalence']=float(g.AUPRC.mean()/g.prevalence.iloc[0]-1)
        summary.append(s)
    ordered=sorted(summary,key=lambda s:(-s['AUPRC']['mean'],s['Brier']['mean'],-s['AUROC']['mean'],s['modality']))
    result={'status':'COMPLETE','recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'cohort_sha256':h,
        'scope':'15 matched-cohort unimodal runs; fixed recipes; train/validation only',
        'rows':rows,'summary':summary,'best_unimodal_by_locked_validation_rule':ordered[0]['modality'],
        'selection_rule':'Highest five-seed validation mean AUPRC; tie lower Brier, higher AUROC, modality name.',
        'test_evaluations':0,'G5_review':'PENDING','evidence_sha256':protection,
        'split_counts':{str(k):int(v) for k,v in c.groupby('split').size().items()},
        'patient_counts':{str(k):int(v) for k,v in c.groupby('split').subject_id.nunique().items()},
        'cohort_rows':len(c),'validation_prevalence':float(val.hospital_expire_flag.mean()),
        'summarizer_sha256':digest(Path(__file__)),
        'limitations':['No post-hoc numerical stability cutoff or calibration claim.',
            'Patient membership is common; modality-specific transforms are naturally different.',
            'Five seeds share one validation cohort; not five independent cohorts.',
            'Previously exposed historical test results remain a limitation. No new test tuning.']}
    out=ROOT/'06_runs/unimodal_g3';out.mkdir(exist_ok=False)
    table.to_csv(out/'run_index.csv',index=False)
    once(ROOT/'07_analysis/unimodal_g3_statistics.json',json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({'status':'COMPLETE','runs':15,'summary':summary,'best_unimodal':ordered[0]['modality']}),flush=True)
if __name__=='__main__':main()
