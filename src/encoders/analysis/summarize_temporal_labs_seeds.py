"""Summarize every locked G3 Labs seed without selecting seeds or touching test data."""
import json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, bootstrap
from sklearn.metrics import average_precision_score
import yaml
from src.data.features_checks import ROOT,digest
from src.data.tri_modal_dataset import sample_hash
from src.evaluation.evaluator import binary_metrics

def read(p):return json.loads(p.read_text(encoding='utf-8'))

def main():
    plan=read(ROOT/'05_configs/labs_g3_five_seed_plan.json')
    dest=ROOT/'06_runs/labs_g3_five_seed';output=ROOT/'07_analysis/labs_g3_five_seed_summary.json'
    if output.exists() or dest.exists():raise FileExistsError('Preserve existing five-seed summary')
    cohort=pd.read_parquet(ROOT/'02_cohort/g3_storetime/cohort_index_v1.parquet')
    val=cohort[cohort.split.eq('validation')]
    gt={sample_hash(s):int(y) for s,y in zip(val.sample_id,val.hospital_expire_flag)}
    rows=[];configs=[];evidence={};hash_sets=[];aligned_probabilities=[]
    for item in plan['runs']:
        run=ROOT/'06_runs'/item['run_id'];m=read(run/'run_manifest.json');h=read(run/'history.json')
        metrics=read(run/'metrics.json');cfg=yaml.safe_load((run/'config.yaml').read_text(encoding='utf-8'))
        assert m['status']=='COMPLETE' and all(m['acceptance'].values())
        assert cfg['seed']==item['seed'] and cfg['cohort_sha256']==plan['cohort_sha256']
        assert not metrics['test_evaluated'] and m['test_evaluations']==0
        for name,sha in m['artifacts'].items():assert digest(run/name)==sha
        for path,sha in m['source_hashes'].items():assert digest(run/'code_snapshot'/path)==sha
        pred=pd.read_parquet(run/'predictions.parquet')
        assert len(pred)==len(gt) and pred.sample_id_hash.is_unique and set(pred.sample_id_hash)==set(gt)
        assert all(gt[s]==int(y) for s,y in zip(pred.sample_id_hash,pred.label))
        assert set(pred.modality_mask)=={'001'} and set(pred.split)=={'validation'}
        assert set(pred.model_id)=={item['run_id']} and set(pred.seed)=={item['seed']}
        rec=binary_metrics(pred.label.to_numpy(),pred.probability.to_numpy())
        aligned_probabilities.append(pred.set_index('sample_id_hash').loc[list(gt),'probability'].to_numpy())
        for k in ['AUROC','AUPRC','F1','Sensitivity','Specificity','Brier']:
            assert abs(rec[k]-metrics['validation'][k])<1e-12
        assert len(h)==m['epochs'] and m['best_epoch']==int(np.argmax([x['validation']['AUPRC'] for x in h]))+1
        assert all(x['train_samples']==5416 and x['amp_skips']==0 for x in h)
        row={'run_id':item['run_id'],'seed':item['seed'],'seed_label':item['seed_label'],'reused':item['reused'],
             'status':m['status'],'epochs':m['epochs'],'best_epoch':m['best_epoch'],'elapsed_seconds':m['elapsed_seconds'],
             'cohort_sha256':cfg['cohort_sha256'],'validation_n':len(pred),'death_prevalence':rec['prevalence'],
             'mean_probability':float(pred.probability.mean()),'first_train_loss':h[0]['train_loss'],'last_train_loss':h[-1]['train_loss'],
             'max_preclip_grad_norm':max(x['max_preclip_grad_norm'] for x in h),'test_evaluated':False}
        row.update({k:rec[k] for k in ['AUROC','AUPRC','F1','Sensitivity','Specificity','Brier']})
        rows.append(row);configs.append(cfg);hash_sets.append(digest(run/'predictions.parquet'))
        for name in ['config.yaml','run_manifest.json','metrics.json','history.json','predictions.parquet','best.ckpt']:
            evidence[str((run/name).relative_to(ROOT)).replace('\\','/')]=digest(run/name)
    excluded_metadata={'run_id','seed','seed_label','step','scope'}
    recipe=lambda c:{k:v for k,v in c.items() if k not in excluded_metadata}
    assert all(recipe(c)==recipe(configs[0]) for c in configs)
    assert len({r['seed'] for r in rows})==5 and len(set(hash_sets))==5
    summary={}
    for key in ['AUPRC','AUROC','Brier','Sensitivity','Specificity','F1','mean_probability']:
        a=np.array([r[key] for r in rows]);sd=float(a.std(ddof=1));mean=float(a.mean());half=float(t.ppf(.975,4)*sd/math.sqrt(5))
        summary[key]={'mean':mean,'sample_sd':sd,'minimum':float(a.min()),'maximum':float(a.max()),
                      'mean_seed_t95_ci':[mean-half,mean+half]}
    baseline=rows[0]['death_prevalence'];summary['AUPRC']['absolute_above_prevalence']=summary['AUPRC']['mean']-baseline
    summary['AUPRC']['relative_above_prevalence']=summary['AUPRC']['mean']/baseline-1
    # Reuse the original step74 patient-cluster percentile-bootstrap protocol.
    bp=read(ROOT/'05_configs/unimodal_seed_plan.json')['bootstrap']
    y=np.array(list(gt.values()));ps=np.asarray(aligned_probabilities)
    subjects=val.subject_id.to_numpy();unique=pd.unique(subjects)
    groups=[np.flatnonzero(subjects==subject) for subject in unique]
    invalid=[0]
    def statistic(cluster_ids):
        ix=np.concatenate([groups[int(i)] for i in cluster_ids])
        if not y[ix].sum():invalid[0]+=1;return np.nan
        return float(np.mean([average_precision_score(y[ix],p[ix]) for p in ps]))
    boot=bootstrap((np.arange(len(groups)),),statistic,vectorized=False,method='percentile',
                   n_resamples=bp['repetitions'],random_state=bp['seed'])
    patient_ci={'metric':'AUPRC mean across the same five fixed models','repetitions':bp['repetitions'],
                'seed':bp['seed'],'unit':'subject_id clusters','patients':len(groups),'admissions':len(val),
                'method':'scipy.stats.bootstrap percentile','invalid_draws':invalid[0],
                'interval':[float(boot.confidence_interval.low),float(boot.confidence_interval.high)]}
    assert invalid[0]==0 and np.isfinite(patient_ci['interval']).all()
    sourceplan=read(ROOT/'05_configs/labs_seed02_g3_focal_plan.json')
    for section in ['preservation_hashes','data_hashes']:
        for path,sha in sourceplan[section].items():assert digest(ROOT/path)==sha
    result={'status':'COMPLETE','recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'scope':'G3 repaired Labs fixed Focal recipe; all five original fixed seeds; validation only.',
            'runs':rows,'summary':summary,'checks':{'five_seeds':True,'same_recipe_except_seed':True,
            'all_runs_acceptance_pass':True,'all_AUPRC_above_prevalence':all(r['AUPRC']>baseline for r in rows),
            'prediction_label_alignment':True,'raw_metrics_recomputed':True,'old_files_and_data_preserved':True},
            'G5_verdict':'PENDING_REVIEW','test_evaluations':0,'evidence_sha256':evidence,'patient_bootstrap_95ci':patient_ci,
            'uncertainty_note':'t intervals describe seed-mean uncertainty on one fixed validation cohort, not patient-bootstrap confidence intervals or external generalization.',
            'limitations':['No post-hoc numerical stability cutoff.','Five seeded validations are not five independent patient cohorts.',
            'Raw focal probability calibration must be assessed separately from discrimination.',
            'CXR and ECG retain their earlier training cohorts; no newly matched full-modality comparison.',
            'No new test evaluations or test-based configuration selection.']}
    dest.mkdir()
    pd.DataFrame(rows).to_csv(dest/'run_index.csv',index=False)
    output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps({'status':'COMPLETE','summary':summary,'run_index':str(dest/'run_index.csv')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
