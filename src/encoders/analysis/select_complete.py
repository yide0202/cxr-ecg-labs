"""U10/79-80: summarize strategy evidence, then lock only after curve review."""
import argparse,json,time
import numpy as np,pandas as pd,yaml
from src.data.features_checks import ROOT,digest
from src.training.trainer import write_json
from src.training.run_temporal_labs import once
from src.training.complete_locked import PLAN,RUN_ROOT,AUDIT,SELECTION,STRATEGIES,read_plan,require_step,config_for,save_config

TABLE=ROOT/'07_analysis/finetuning_strategy.csv'
DRAFT=AUDIT/'finetuning_strategy_pre_review.csv'
REVIEW=AUDIT/'step79_curve_review.json'

def verified_run(config):
    run=RUN_ROOT/config['run_id'];manifest=json.loads((run/'run_manifest.json').read_text())
    if manifest['status']!='COMPLETE' or manifest['cohort_sha256']!=config['cohort_sha256']:
        raise ValueError('Incomplete or mismatched U10 run')
    if manifest['test_evaluations']!=0 or yaml.safe_load((run/'config.yaml').read_text())!=config:
        raise ValueError('U10 recipe or test boundary violated')
    for name,sha in manifest['artifacts'].items():
        if digest(run/name)!=sha:raise ValueError('U10 artifact changed: '+name)
    return run,manifest

def summarize():
    plan=read_plan();require_step(78)
    if DRAFT.exists() or TABLE.exists():raise FileExistsError('Do not overwrite strategy evidence')
    rows=[]
    for family in ('complete_concat','complete_transformer'):
        for strategy in STRATEGIES:
            config=config_for(plan,family,strategy,1);run,m=verified_run(config)
            metrics=json.loads((run/'metrics.json').read_text())
            history=json.loads((run/'history.json').read_text());best=m['best_epoch']
            minimum_val=min(row['validation']['loss'] for row in history)
            rows.append({'family':family,'strategy':strategy,'run_id':config['run_id'],'seed':config['seed'],
                'cohort_sha256':plan['cohort_sha256'],'status':m['status'],'epochs':len(history),'best_epoch':best,
                **{'validation_'+k:v for k,v in metrics['validation'].items() if k in ('loss','AUPRC','AUROC','Brier','Sensitivity','Specificity')},
                **{'train_at_best_'+k:v for k,v in metrics['train_at_best'].items() if k in ('loss','AUPRC','AUROC','Brier')},
                'train_minus_validation_AUPRC':metrics['train_minus_validation_AUPRC'],
                'validation_minus_train_BCE':metrics['validation_minus_train_BCE'],
                'minimum_validation_BCE_over_training':minimum_val,
                'selected_BCE_over_minimum_ratio':metrics['validation']['loss']/minimum_val,
                'last3_validation_BCE_mean':float(np.mean([r['validation']['loss'] for r in history[-3:]])),
                'last3_train_loss_mean':float(np.mean([r['train_loss'] for r in history[-3:]])),
                'elapsed_seconds':m['elapsed_seconds'],'peak_cuda_allocated_bytes':m['peak_cuda_allocated_bytes'],
                'test_evaluated':False,'curve_review_status':'PENDING',
                'run_manifest_sha256':digest(run/'run_manifest.json')})
    frame=pd.DataFrame(rows);frame['candidate_by_validation_rule']=False
    candidates={}
    for family,g in frame.groupby('family'):
        ordered=g.sort_values(['validation_AUPRC','validation_Brier','validation_AUROC','strategy'],ascending=[False,True,False,True])
        idx=ordered.index[0];frame.loc[idx,'candidate_by_validation_rule']=True
        candidates[family]=str(frame.loc[idx,'run_id'])
    frame.to_csv(DRAFT,index=False)
    once(AUDIT/'step79_candidates.json',json.dumps({'status':'PENDING_CURVE_REVIEW','candidates':candidates,
        'table_sha256':digest(DRAFT),'cohort_sha256':plan['cohort_sha256'],
        'note':'No numerical overfitting cutoff invented; actual best-checkpoint train/validation diagnostics require explicit review.'},indent=2))
    print(json.dumps({'status':'PENDING_CURVE_REVIEW','candidates':candidates,'rows':rows}),flush=True)

def lock():
    plan=read_plan();require_step(78)
    if SELECTION.exists():raise FileExistsError('Selection already frozen')
    candidates=json.loads((AUDIT/'step79_candidates.json').read_text());review=json.loads(REVIEW.read_text())
    if digest(DRAFT)!=candidates['table_sha256'] or review['table_sha256']!=digest(DRAFT):
        raise ValueError('Curve review does not match the actual evidence table')
    if review.get('accepted') is not True:
        raise ValueError('Step79 curve review did not release the strategy comparison')
    if not review.get('reasoning'):raise ValueError('Curve review requires evidence-backed reasoning')
    frame=pd.read_csv(DRAFT);selected={};main_runs=[]
    eligibility=review['eligibility']
    if set(eligibility)!=set(frame.run_id):raise ValueError('Every strategy requires an eligibility assessment')
    if any(type(item.get('eligible')) is not bool or not item.get('reason') for item in eligibility.values()):
        raise ValueError('Each strategy needs an explicit eligibility decision and reason')
    frame['eligible_after_curve_review']=[eligibility[r]['eligible'] for r in frame.run_id]
    frame['curve_review_reason']=[eligibility[r]['reason'] for r in frame.run_id]
    frame['curve_review_status']='REVIEWED';frame['selected']=False
    chosen={}
    for family,group in frame.groupby('family'):
        eligible=group[group.eligible_after_curve_review]
        if eligible.empty:raise ValueError('No non-overfitting eligible strategy for '+family)
        ordered=eligible.sort_values(['validation_AUPRC','validation_Brier','validation_AUROC','strategy'],ascending=[False,True,False,True])
        chosen[family]=str(ordered.iloc[0].run_id)
    if review['accepted_run_ids']!=chosen:raise ValueError('Selection is not validation-best among eligible strategies')
    for family,run_id in chosen.items():
        row=frame[frame.run_id.eq(run_id)].iloc[0]
        frame.loc[frame.run_id.eq(run_id),'selected']=True
        selected[family]={'strategy':row.strategy,'seed01_run_id':run_id,
            'validation_AUPRC':float(row.validation_AUPRC),'validation_Brier':float(row.validation_Brier)}
        for n in range(1,6):
            cfg=config_for(plan,family,row.strategy,n)
            if n>1:save_config(cfg)
            main_runs.append({'family':family,'strategy':row.strategy,'seed_label':cfg['seed_label'],
                'seed':cfg['seed'],'run_id':cfg['run_id'],'reuse_seed01':n==1,
                'config_sha256':digest(ROOT/'05_configs'/(cfg['run_id']+'.yaml'))})
    if TABLE.exists():raise FileExistsError('Final finetuning_strategy.csv already exists')
    frame.to_csv(TABLE,index=False)
    result={'status':'LOCKED','recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'cohort_sha256':plan['cohort_sha256'],'plan_sha256':digest(PLAN),'selected':selected,'main_runs':main_runs,
        'finetuning_strategy_sha256':digest(TABLE),'curve_review_sha256':digest(REVIEW),'test_evaluations':0}
    once(SELECTION,json.dumps(result,indent=2))
    once(AUDIT/'step79_acceptance.json',json.dumps({'status':'PASS','step':79,'selected':selected,
        'selection_lock_sha256':digest(SELECTION),'curve_review_sha256':digest(REVIEW)},indent=2))
    print(json.dumps({'status':'STEP79_PASS','selected':selected,'main_runs':main_runs}),flush=True)

def index():
    plan=read_plan();require_step(79)
    lock=json.loads(SELECTION.read_text());rows=[]
    path=RUN_ROOT/'run_index.csv'
    if path.exists():raise FileExistsError('Step80 index already exists')
    for entry in lock['main_runs']:
        n=plan['seeds'].index(entry['seed'])+1
        config=config_for(plan,entry['family'],entry['strategy'],n)
        run,m=verified_run(config)
        rows.append({**entry,'status':m['status'],'cohort_sha256':m['cohort_sha256'],
            'best_epoch':m['best_epoch'],'epochs':m['epochs'],
            **{'validation_'+k:m['validation'][k] for k in ('AUPRC','AUROC','Brier','Sensitivity','Specificity','F1')},
            'test_evaluated':False,'run_manifest_sha256':digest(run/'run_manifest.json'),
            'checkpoint_sha256':digest(run/'best.ckpt'),'predictions_sha256':digest(run/'predictions.parquet')})
    frame=pd.DataFrame(rows)
    if len(frame)!=10 or not frame.run_id.is_unique:raise ValueError('Expected ten distinct main runs')
    for _,group in frame.groupby('family'):
        if len(group)!=5 or set(group.seed)!=set(plan['seeds']):raise ValueError('Five seeds incomplete')
    frame.to_csv(path,index=False)
    once(AUDIT/'step80_acceptance.json',json.dumps({'status':'PASS','step':80,'main_runs':10,
        'cohort_sha256':plan['cohort_sha256'],'run_index_sha256':digest(path),
        'selection_lock_sha256':digest(SELECTION),'test_evaluations':0},indent=2))
    print(json.dumps({'status':'STEP80_PASS','main_runs':10,'runs':rows}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['summarize','lock','index'])
    globals()[parser.parse_args().action]()
