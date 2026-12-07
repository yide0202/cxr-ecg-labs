"""Step72: execute only the seven predeclared Labs configurations, then lock."""
import json,subprocess,sys
import pandas as pd
import yaml
from src.data.features_checks import ROOT
from src.training.run_labs import PLAN_SHA
from src.training.ecg_filter_loader import digest
from src.training.trainer import write_json

def main():
    inv=ROOT/'01_inventory/u09'
    if json.loads((inv/'step71_acceptance.json').read_text())['status']!='PASS':
        raise RuntimeError('Step71 not accepted')
    plan_path=ROOT/'05_configs/labs_model_selection_plan.json'
    if digest(plan_path)!=PLAN_SHA:raise ValueError('Locked plan changed')
    plan=json.loads(plan_path.read_text())
    base_path=ROOT/'05_configs/labs_seed01.yaml'
    if digest(base_path)!=plan['base_config_sha256']:raise ValueError('Base configuration changed')
    base=yaml.safe_load(base_path.read_text())
    target=ROOT/'09_tables/labs_model_selection.csv'
    if target.exists():raise FileExistsError('Historical selection table must not be overwritten')
    rows=[]
    for variant in plan['variants']:
        run_id=variant['run_id'];run=ROOT/'06_runs'/run_id
        if not run.exists():
            if variant['factor']=='initial':raise RuntimeError('Accepted initial run missing')
            subprocess.run([sys.executable,'-B','-u','-m','src.training.run_labs','--config',
                str(ROOT/'05_configs'/f'{run_id}.yaml')],cwd=ROOT,check=True)
        m=json.loads((run/'run_manifest.json').read_text())
        if m['status']!='COMPLETE' or m['test_evaluations']!=0 or m['plan_sha256']!=PLAN_SHA:
            raise RuntimeError('Run incomplete or differs from locked search: '+run_id)
        for name,sha in m['artifacts'].items():
            if digest(run/name)!=sha:raise ValueError('Result artifact changed: '+run_id+'/'+name)
        for name,sha in m['source_hashes'].items():
            if digest(run/'code_snapshot'/name)!=sha:raise ValueError('Source snapshot changed: '+name)
        cfg=yaml.safe_load((run/'config.yaml').read_text())
        expected={**base,**variant['changes'],'run_id':run_id,'step':71 if variant['factor']=='initial' else 72}
        if cfg!=expected or digest(run/'config.yaml')!=m['configuration_sha256']:
            raise ValueError('Run configuration mismatch')
        a=m['acceptance'];metric=m['validation']
        if not (a['finite_loss_and_gradients'] and a['validation_metrics_finite'] and
                a['all_epochs_full_training_coverage'] and a['total_amp_skips']==0):
            raise RuntimeError('Numerical acceptance failed')
        rows.append(dict(run_id=run_id,factor=variant['factor'],seed=m['seed'],
            hidden_dim=cfg['hidden_dim'],hidden_layers=cfg['hidden_layers'],
            total_linear_layers=cfg['total_linear_layers'],dropout=cfg['dropout'],
            loss=cfg['loss'],pos_weight=cfg['pos_weight'],pos_weight_scheme=cfg['pos_weight_scheme'],
            focal_alpha=cfg['focal_alpha'] if cfg['loss']=='official_sigmoid_focal' else None,
            focal_gamma=cfg['focal_gamma'] if cfg['loss']=='official_sigmoid_focal' else None,
            epochs=m['epochs'],best_epoch=m['best_epoch'],parameters=m['parameters'],
            **{'validation_'+k:metric[k] for k in ['loss','AUPRC','AUROC','F1','Sensitivity','Specificity','Brier','prevalence','n','positives']},
            finite_gradients=a['finite_loss_and_gradients'],amp_skips=a['total_amp_skips'],
            elapsed_seconds=m['elapsed_seconds'],peak_cuda_allocated_bytes=m['peak_cuda_allocated_bytes'],
            test_evaluations=0,configuration_sha256=m['configuration_sha256'],
            plan_sha256=PLAN_SHA,manifest_sha256=digest(run/'run_manifest.json')))
        print(json.dumps(dict(selection_progress=len(rows),total=plan['max_runs'],run=run_id,
            validation_AUPRC=metric['AUPRC'],validation_Brier=metric['Brier'])),flush=True)
    df=pd.DataFrame(rows)
    if len(df)!=plan['max_runs'] or df.seed.nunique()!=1:raise RuntimeError('Incomplete comparison')
    ranked=df.sort_values(['validation_AUPRC','validation_Brier','validation_AUROC','run_id'],
        ascending=[False,True,False,True])
    best=ranked.iloc[0];best_id=str(best.run_id)
    df['auprc_rank']=df.validation_AUPRC.rank(method='min',ascending=False).astype(int)
    df['brier_rank']=df.validation_Brier.rank(method='min',ascending=True).astype(int)
    df['pareto_nondominated']=[not (((df.validation_AUPRC>=r.validation_AUPRC)&
        (df.validation_Brier<=r.validation_Brier))&((df.validation_AUPRC>r.validation_AUPRC)|
        (df.validation_Brier<r.validation_Brier))).any() for r in df.itertuples()]
    df['selected']=df.run_id.eq(best_id)
    brier_best=df.sort_values(['validation_Brier','validation_AUPRC','run_id'],ascending=[True,False,True]).iloc[0]
    if not bool(df.loc[df.selected,'pareto_nondominated'].iloc[0]):raise RuntimeError('Selected result dominated')
    df.to_csv(target,index=False)
    write_json(inv/'step72_acceptance.json',dict(step=72,status='PASS',runs=len(df),seeds=1,
        selected_run=best_id,selection_metric='validation_AUPRC',
        brier_review=dict(selected_brier=float(best.validation_Brier),
            selected_brier_rank=int(df.loc[df.selected,'brier_rank'].iloc[0]),
            minimum_brier_run=str(brier_best.run_id),minimum_brier=float(brier_best.validation_Brier),
            minimum_brier_auprc=float(brier_best.validation_AUPRC),
            calibration_tradeoff=best_id!=str(brier_best.run_id),pareto_nondominated=True,
            decision=plan['brier_review']),
        test_evaluations=0,cohort_sha256=plan['cohort_sha256'],plan_sha256=PLAN_SHA,
        table_sha256=digest(target),scope='Seven fixed configurations; admission-level validation only.'))
    print(json.dumps(dict(step72='PASS',selected_run=best_id,brier_review_run=str(brier_best.run_id))),flush=True)

if __name__=='__main__':main()
