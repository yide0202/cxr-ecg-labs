"""Compare prespecified U10 Transformer ablations without reading test results."""
import argparse,json,time
import numpy as np,pandas as pd
from src.data.features_checks import ROOT,digest
from src.training.trainer import write_json
from src.training.run_transformer_revision import AUDIT,PLAN,RUNS,load_plan

def checked(recipe,n,p):
    folder=RUNS/f'complete_transformer_{recipe}_seed{n:02d}'
    m=json.loads((folder/'run_manifest.json').read_text())
    if m['status']!='COMPLETE' or m['plan_sha256']!=digest(PLAN) or m['cohort_sha256']!=p['cohort_sha256']:
        raise ValueError('Incomplete/unmatched run: '+str(folder))
    if m['test_evaluations']!=0 or m['seed']!=p['seeds'][n-1] or m['recipe']!=recipe:raise ValueError('Run identity changed')
    if digest(folder/'config.json')!=m['configuration_sha256']:raise ValueError('Config changed')
    for name,sha in m['artifacts'].items():
        if digest(folder/name)!=sha:raise ValueError('Run artifact changed: '+name)
    return {'recipe':recipe,'seed_label':f'seed{n:02d}','seed':m['seed'],'run_id':m['run_id'],
      'validation_AUPRC':m['validation']['AUPRC'],'validation_Brier':m['validation']['Brier'],
      'validation_BCE':m['validation']['loss'],'validation_Sensitivity':m['validation']['Sensitivity'],
      'validation_AUROC':m['validation']['AUROC'],'best_epoch':m['best_epoch'],
      'epochs':m['epochs'],'head_parameters':m['head_parameters'],'seconds':m['elapsed_seconds'],
      'run_manifest_sha256':digest(folder/'run_manifest.json')}

def historical(family,n):
    rid=('complete_transformer_staged' if n==1 else f'complete_transformer_staged_seed{n:02d}') if family=='original_transformer' else ('complete_concat' if n==1 else f'complete_concat_frozen_seed{n:02d}')
    m=json.loads((ROOT/'06_runs/complete_runs'/rid/'run_manifest.json').read_text())
    return {'recipe':family,'seed_label':f'seed{n:02d}','run_id':rid,
       **{'validation_'+k:m['validation'][k] for k in ['AUPRC','Brier','Sensitivity','AUROC']},
       'validation_BCE':m['validation']['loss'],'best_epoch':m['best_epoch']}

def pilot():
    sha=digest(PLAN);p=load_plan(sha)
    dest=AUDIT/'pilot_comparison.json'
    if dest.exists() or (AUDIT/'candidate_lock.json').exists():raise FileExistsError('Never overwrite pilot selection')
    rows=[checked(recipe,n,p) for recipe in p['recipes'] for n in [1,3]]
    ref=[historical('original_transformer',n) for n in [1,3]]
    bound=float(np.mean([r['validation_Brier'] for r in ref]))
    summary=[]
    for recipe in p['recipes']:
        group=[r for r in rows if r['recipe']==recipe]
        summary.append({'recipe':recipe,
          'mean_validation_AUPRC':float(np.mean([r['validation_AUPRC'] for r in group])),
          'mean_validation_Brier':float(np.mean([r['validation_Brier'] for r in group])),
          'eligible_for_confirmation':bool(recipe!='postln1' and np.mean([r['validation_Brier'] for r in group])<=bound)})
    eligible=[r for r in summary if r['eligible_for_confirmation']]
    eligible.sort(key=lambda r:(-r['mean_validation_AUPRC'],r['mean_validation_Brier'],r['recipe']))
    result={'status':'CANDIDATE_LOCKED' if eligible else 'NO_QUALIFYING_CANDIDATE',
      'plan_sha256':sha,'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
      'selection_split':'validation','test_evaluations':0,'reference_Brier_bound':bound,
      'rows':rows,'reference_rows':ref,'summary':summary,
      'analysis_source_sha256':digest(__file__),'scope':'2-seed mechanism pilot, not final performance or causal proof.'}
    write_json(dest,result);pd.DataFrame(rows).to_csv(AUDIT/'pilot_comparison.csv',index=False)
    if eligible:
        lock={'status':'LOCKED','recipe':eligible[0]['recipe'],'plan_sha256':sha,
          'pilot_comparison_sha256':digest(dest),'test_access':False,'analysis_source_sha256':digest(__file__)}
        write_json(AUDIT/'candidate_lock.json',lock)
    print(json.dumps(result),flush=True)

def summarize():
    sha=digest(PLAN);p=load_plan(sha);lock=json.loads((AUDIT/'candidate_lock.json').read_text())
    if lock['plan_sha256']!=sha or digest(AUDIT/'pilot_comparison.json')!=lock['pilot_comparison_sha256']:
        raise ValueError('Selection changed')
    dest=AUDIT/'five_seed_comparison.json'
    if dest.exists():raise FileExistsError('Do not overwrite comparison')
    candidate=lock['recipe'];rows=[checked(recipe,n,p) for recipe in ['postln1',candidate] for n in range(1,6)]
    rows += [historical(family,n) for family in ['original_transformer','original_concat'] for n in range(1,6)]
    summary={}
    for recipe in ['postln1',candidate,'original_transformer','original_concat']:
        group=[r for r in rows if r['recipe']==recipe]
        summary[recipe]={k:{'mean':float(np.mean([r[k] for r in group])),
                          'sample_sd':float(np.std([r[k] for r in group],ddof=1))}
                        for k in ['validation_AUPRC','validation_Brier','validation_BCE','validation_Sensitivity','validation_AUROC']}
    c=summary[candidate];o=summary['original_transformer'];control=summary['postln1']
    checks={'mean_validation_AUPRC_improves':c['validation_AUPRC']['mean']>o['validation_AUPRC']['mean'],
       'mean_validation_Brier_no_worse':c['validation_Brier']['mean']<=o['validation_Brier']['mean']}
    result={'status':'TARGET_MET' if all(checks.values()) else 'TARGET_NOT_MET','candidate':candidate,
      'plan_sha256':sha,'candidate_lock_sha256':digest(AUDIT/'candidate_lock.json'),
      'checks':checks,'test_access':False,'rows':rows,'summary':summary,
      'relative_AUPRC_improvement_over_original':(c['validation_AUPRC']['mean']/o['validation_AUPRC']['mean']-1),
      'relative_AUPRC_improvement_over_control':(c['validation_AUPRC']['mean']/control['validation_AUPRC']['mean']-1),
      'scope':'Exploratory validation-selected five-seed comparison on one repeatedly inspected validation split; no test-confirmed gain and no probability ensemble.',
      'analysis_source_sha256':digest(__file__),'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    write_json(dest,result);pd.DataFrame(rows).to_csv(AUDIT/'five_seed_comparison.csv',index=False)
    print(json.dumps(result),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['pilot','summarize'])
    args=a.parse_args();globals()[args.action]()
