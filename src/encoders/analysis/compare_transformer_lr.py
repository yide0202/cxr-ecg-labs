"""Frozen rules and transparent train/validation-only v2 comparisons."""
import argparse,json,time
import numpy as np,pandas as pd
from src.data.features_checks import ROOT,digest
from src.training.trainer import write_json
from src.training.run_transformer_lr_revision import PLAN,AUDIT,RUNS,load_plan
from src.analysis.compare_transformer_revision import historical

def checked(recipe,n):
    path=RUNS/f'complete_transformer_{recipe}_seed{n:02d}';m=json.loads((path/'run_manifest.json').read_text());p=load_plan(digest(PLAN))
    if m['status']!='COMPLETE' or m['plan_sha256']!=digest(PLAN) or m['test_evaluations']!=0:raise ValueError('Run status/plan')
    if m['seed']!=p['seeds'][n-1] or m['recipe']!=recipe or m['cohort_sha256']!=p['cohort_sha256']:raise ValueError('Identity')
    if digest(path/'config.json')!=m['configuration_sha256']:raise ValueError('Configuration')
    for name,sha in m['artifacts'].items():
        if digest(path/name)!=sha:raise ValueError('Artifact hash: '+name)
    return {'recipe':recipe,'seed_label':f'seed{n:02d}','run_id':m['run_id'],
      **{'validation_'+k:m['validation'][k] for k in ['AUPRC','Brier','Sensitivity','AUROC']},
      'validation_BCE':m['validation']['loss'],'epochs':m['epochs'],'best_epoch':m['best_epoch'],
      'head_parameters':m['head_parameters'],'seconds':m['elapsed_seconds'],'run_manifest_sha256':digest(path/'run_manifest.json')}

def stats(rows):
    return {recipe:{key:{'mean':float(np.mean([r[key] for r in rows if r['recipe']==recipe])),
                          'sample_sd':float(np.std([r[key] for r in rows if r['recipe']==recipe],ddof=1))}
           for key in ['validation_AUPRC','validation_Brier','validation_Sensitivity','validation_AUROC','validation_BCE']}
           for recipe in sorted(set(r['recipe'] for r in rows))}

def main(action):
    p=load_plan(digest(PLAN));dest=AUDIT/('pilot_comparison.json' if action=='pilot' else 'five_seed_comparison.json')
    if dest.exists():raise FileExistsError('Never overwrite')
    if action=='pilot':
        rows=[checked(r,n) for r in p['recipes'] for n in [1,3]]+[historical('original_transformer',n) for n in [1,3]]
        summary=stats(rows);ref=summary['original_transformer']
        eligible=[r for r in p['recipes'] if summary[r]['validation_Brier']['mean']<=ref['validation_Brier']['mean'] and summary[r]['validation_AUPRC']['mean']>ref['validation_AUPRC']['mean']]
        eligible.sort(key=lambda r:(-summary[r]['validation_AUPRC']['mean'],summary[r]['validation_Brier']['mean'],r))
        candidate=eligible[0] if eligible else None;status='CANDIDATE_LOCKED' if candidate else 'NO_QUALIFYING_CANDIDATE';checks={}
    else:
        lock=json.loads((AUDIT/'candidate_lock.json').read_text())
        if lock['plan_sha256']!=digest(PLAN) or lock['pilot_comparison_sha256']!=digest(AUDIT/'pilot_comparison.json'):raise ValueError('Stale lock')
        candidate=lock['recipe'];rows=[checked(candidate,n) for n in range(1,6)]
        old=json.loads((ROOT/'01_inventory/u10/transformer_revision_v1/five_seed_comparison.json').read_text())
        rows += old['rows'];summary=stats(rows);c=summary[candidate];ref=summary['original_transformer']
        checks={'mean_validation_AUPRC_improves':c['validation_AUPRC']['mean']>ref['validation_AUPRC']['mean'],
                'mean_validation_Brier_no_worse':c['validation_Brier']['mean']<=ref['validation_Brier']['mean']}
        status='TARGET_MET' if all(checks.values()) else 'TARGET_NOT_MET'
    result={'status':status,'candidate':candidate,'checks':checks,'plan_sha256':digest(PLAN),'rows':rows,'summary':summary,
            'test_access':False,'analysis_source_sha256':digest(__file__),'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'scope':'Exploratory LR-only follow-up after failed v1. Same repeatedly inspected validation split, no new test, no independent confirmatory claim.'}
    write_json(dest,result);pd.DataFrame(rows).to_csv(dest.with_suffix('.csv'),index=False)
    if action=='pilot' and candidate:
        write_json(AUDIT/'candidate_lock.json',{'recipe':candidate,'plan_sha256':digest(PLAN),'pilot_comparison_sha256':digest(dest),'test_access':False})
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['pilot','summarize']);main(a.parse_args().action)
