"""Step70 locked six-configuration comparison; never launch before step69 PASS."""
import json,subprocess,sys
import pandas as pd
from src.data.features_checks import ROOT
from src.training.ecg_filter_loader import digest
from src.training.trainer import write_json

def main():
    inv=ROOT/'01_inventory/u09'
    if json.loads((inv/'step69_acceptance.json').read_text())['status']!='PASS':raise RuntimeError('Step69 not accepted')
    plan=json.loads((ROOT/'05_configs/ecg_model_selection_plan.json').read_text())
    table_path=ROOT/'09_tables/ecg_model_selection.csv'
    if table_path.exists():raise FileExistsError('Final selection table already exists')
    rows=[]
    for variant in plan['variants']:
        run_id=variant['run_id'];run=ROOT/'06_runs'/run_id
        if not run.exists():
            if variant['factor']=='initial':raise RuntimeError('Missing accepted initial run')
            subprocess.run([sys.executable,'-B','-m','src.training.run_ecg','--config',str(ROOT/'05_configs'/f'{run_id}.yaml')],
                cwd=ROOT,check=True)
        m=json.loads((run/'run_manifest.json').read_text())
        if m['status']!='COMPLETE' or m['test_evaluations']!=0:raise RuntimeError('Run not complete/eligible: '+run_id)
        for name,sha in m['artifacts'].items():
            if digest(run/name)!=sha:raise ValueError('Changed result: '+run_id+'/'+name)
        import yaml
        cfg=yaml.safe_load((run/'config.yaml').read_text())
        if digest(run/'config.yaml')!=m['configuration_sha256']:raise ValueError('Run config changed')
        metric=m['validation']
        rows.append(dict(run_id=run_id,factor=variant['factor'],seed=m['seed'],kernel_size=cfg['kernel_size'],
            channels=json.dumps(cfg['channels']),n_blocks=cfg['n_blocks'],dropout=cfg['dropout'],filter_mode=cfg['filter_mode'],
            epochs=m['epochs'],best_epoch=m['best_epoch'],parameters=m['parameters'],
            **{'validation_'+k:metric[k] for k in ['loss','AUPRC','AUROC','F1','Sensitivity','Specificity','Brier','prevalence','n','positives']},
            amp_skips=m['acceptance']['total_amp_skips'],finite_gradients=m['acceptance']['finite_loss_and_gradients'],
            elapsed_seconds=m['elapsed_seconds'],peak_cuda_allocated_bytes=m['peak_cuda_allocated_bytes'],
            test_evaluations=0,manifest_sha256=digest(run/'run_manifest.json')))
        print(json.dumps({'selection_progress':len(rows),'total':len(plan['variants']),'run':run_id,'validation_AUPRC':metric['AUPRC']}),flush=True)
    df=pd.DataFrame(rows)
    best=df.sort_values(['validation_AUPRC','validation_AUROC','validation_Brier','run_id'],ascending=[False,False,True,True]).iloc[0].run_id
    df['selected']=df.run_id.eq(best)
    if len(df)!=plan['max_runs'] or df.seed.nunique()!=1 or not df.finite_gradients.all():raise RuntimeError('Incomplete comparison')
    df.to_csv(table_path,index=False)
    write_json(inv/'step70_acceptance.json',dict(step=70,status='PASS',runs=len(df),seeds=1,
        selected_run=best,selection_metric='validation_AUPRC',test_evaluations=0,
        cohort_sha256=plan['cohort_sha256'],table_sha256=digest(table_path),
        scope='Best of the six locked configurations only; admission-level validation selection, not test performance'))
    print(json.dumps({'step70':'PASS','selected_run':best}),flush=True)
if __name__=='__main__':main()

