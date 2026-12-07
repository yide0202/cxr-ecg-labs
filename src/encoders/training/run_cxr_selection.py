"""Execute the locked, bounded step68 matrix sequentially on one local GPU."""
from pathlib import Path
import argparse,copy,hashlib,json,subprocess,sys
import pandas as pd
import yaml
from src.data.features_checks import ROOT
from src.training.trainer import write_json

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if read(ROOT/'01_inventory/u09/step67_acceptance.json')['status']!='PASS': raise RuntimeError('Step67 not passed')
    plan=read(ROOT/'05_configs/cxr_model_selection_plan.json')
    base=yaml.safe_load((ROOT/plan['base_config']).read_text())
    for entry in plan['runs'][1:]:
        cfg=copy.deepcopy(base);cfg.update(entry['overrides']);cfg.update(run_id=entry['run_id'],step=68)
        cfg['comparison_factor']=entry['factor'];cfg['selection_plan']='05_configs/cxr_model_selection_plan.json'
        cfg['recipe_basis']['comparison_override']=entry['overrides']
        p=ROOT/'05_configs'/(entry['run_id']+'.yaml')
        if p.exists():
            if yaml.safe_load(p.read_text())!=cfg: raise ValueError('Existing planned configuration changed')
        else: p.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True),encoding='utf-8')
    if args.prepare_only: print('Four step68 configurations locked; no training launched.',flush=True);return
    rows=[]
    for entry in plan['runs']:
        run=ROOT/'06_runs'/entry['run_id']
        if run.exists():
            if read(run/'run_manifest.json')['status']!='COMPLETE': raise RuntimeError(f'Unfinished/failed historical run requires inspection: {run.name}')
        else:
            subprocess.run([sys.executable,'-B','-m','src.training.run_cxr','--config',str(ROOT/'05_configs'/(entry['run_id']+'.yaml'))],cwd=ROOT,check=True)
        manifest=read(run/'run_manifest.json');metric=read(run/'metrics.json')['validation'];cfg=yaml.safe_load((run/'config.yaml').read_text())
        if manifest['status']!='COMPLETE' or manifest['test_evaluations']!=0: raise RuntimeError('Run acceptance failed')
        for file,expected in manifest['artifacts'].items():
            if hashlib.sha256((run/file).read_bytes()).hexdigest()!=expected: raise RuntimeError('Run artifact changed')
        rows.append(dict(run_id=entry['run_id'],factor=entry['factor'],status=manifest['status'],
            learning_rate=cfg['learning_rate'],freeze_strategy=cfg['freeze_strategy'],resolution=cfg['resolution'],
            augmentation=cfg['augmentation'],seed=cfg['seed'],epochs=manifest['epochs'],best_epoch=manifest['best_epoch'],
            validation_loss=metric['loss'],validation_AUROC=metric['AUROC'],validation_AUPRC=metric['AUPRC'],
            validation_F1=metric['F1'],validation_Sensitivity=metric['Sensitivity'],validation_Specificity=metric['Specificity'],
            validation_Brier=metric['Brier'],validation_prevalence=metric['prevalence'],
            elapsed_seconds=manifest['elapsed_seconds'],peak_cuda_allocated_bytes=manifest['peak_cuda_allocated_bytes'],
            amp_skips=manifest['acceptance']['total_amp_skips'],test_evaluations=0,run_path=str(run.relative_to(ROOT))))
    table=pd.DataFrame(rows)
    ordered=table.sort_values(['validation_AUPRC','validation_AUROC','validation_Brier','run_id'],ascending=[False,False,True,True])
    winner=ordered.iloc[0].run_id;table['selected']=table.run_id.eq(winner)
    table.to_csv(ROOT/'09_tables/cxr_model_selection.csv',index=False)
    write_json(ROOT/'01_inventory/u09/step68_acceptance.json',dict(step=68,status='PASS',runs=len(table),seeds=1,
        selected_run=winner,selection_metric='validation_AUPRC',test_evaluations=0,
        cohort_sha256=base['cohort_sha256'],scope='best of this locked five-configuration comparison only',
        table_sha256=hashlib.sha256((ROOT/'09_tables/cxr_model_selection.csv').read_bytes()).hexdigest()))
    print(table.to_string(index=False),flush=True)

if __name__=='__main__':main()
