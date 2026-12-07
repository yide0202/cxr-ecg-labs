"""Transparent reuse of two archived seeds plus three adaptive confirmation runs."""
import json,time
import numpy as np,pandas as pd
from src.data.features_checks import ROOT,digest
from src.training.trainer import write_json
from src.training.run_transformer_postln_confirmation import PLAN,AUDIT,RUNS,load_plan
from src.analysis.compare_transformer_lr_revision import stats

def folder_for(n):
    base=ROOT/'06_runs/complete_runs/transformer_revision_v1' if n in [1,3] else RUNS
    return base/f'complete_transformer_postln2_seed{n:02d}'

def main():
    p=load_plan(digest(PLAN));dest=AUDIT/'five_seed_comparison.json'
    if dest.exists():raise FileExistsError('No overwrite')
    rows=[]
    for n in range(1,6):
        path=folder_for(n);m=json.loads((path/'run_manifest.json').read_text())
        expected=p['v1_plan_sha256'] if n in [1,3] else digest(PLAN)
        if m['status']!='COMPLETE' or m['plan_sha256']!=expected or m['test_evaluations']!=0:raise ValueError('Run status/plan')
        if m['seed']!=p['seeds'][n-1] or m['recipe']!='postln2' or m['cohort_sha256']!=p['cohort_sha256']:raise ValueError('Run identity')
        if digest(path/'config.json')!=m['configuration_sha256']:raise ValueError('Config')
        for name,sha in m['artifacts'].items():
            if digest(path/name)!=sha:raise ValueError('Artifact changed: '+name)
        rows.append({'recipe':'postln2','seed_label':f'seed{n:02d}','run_id':m['run_id'],'run_path':str(path.relative_to(ROOT)).replace('\\','/'),
          **{'validation_'+k:m['validation'][k] for k in ['AUPRC','Brier','Sensitivity','AUROC']},
          'validation_BCE':m['validation']['loss'],'epochs':m['epochs'],'best_epoch':m['best_epoch'],
          'head_parameters':m['head_parameters'],'seconds':m['elapsed_seconds'],'run_manifest_sha256':digest(path/'run_manifest.json')})
    prior=json.loads((ROOT/'01_inventory/u10/transformer_revision_v1/five_seed_comparison.json').read_text())
    rows+=prior['rows'];summary=stats(rows);c=summary['postln2'];ref=summary['original_transformer']
    checks={'mean_validation_AUPRC_improves':c['validation_AUPRC']['mean']>ref['validation_AUPRC']['mean'],
            'mean_validation_Brier_no_worse':c['validation_Brier']['mean']<=ref['validation_Brier']['mean']}
    pairs=[]
    for n in range(1,6):
        label=f'seed{n:02d}';a=next(r for r in rows if r['recipe']=='postln2' and r['seed_label']==label)
        for family in ['postln1','preln2','original_transformer','original_concat']:
            b=next(r for r in rows if r['recipe']==family and r['seed_label']==label)
            pairs.append({'seed_label':label,'comparison':'postln2_minus_'+family,
                          'AUPRC_difference':a['validation_AUPRC']-b['validation_AUPRC'],
                          'Brier_difference':a['validation_Brier']-b['validation_Brier']})
    result={'status':'TARGET_MET' if all(checks.values()) else 'TARGET_NOT_MET','candidate':'postln2','checks':checks,
      'plan_sha256':digest(PLAN),'rows':rows,'summary':summary,'paired_seed_differences':pairs,'test_access':False,
      'analysis_source_sha256':digest(__file__),'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
      'scope':'Adaptive validation-only confirmation of a previously evaluated alternative after v1/v2 failures. Not an independent patient holdout, not a test-confirmed improvement.'}
    write_json(dest,result);pd.DataFrame(rows).to_csv(dest.with_suffix('.csv'),index=False)
    pd.DataFrame(pairs).to_csv(AUDIT/'paired_seed_differences.csv',index=False)
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
