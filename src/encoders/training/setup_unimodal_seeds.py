"""Freeze step73 seeds/recipes before launching new runs or opening test inputs."""
import json
import yaml
from src.data.features_checks import ROOT
from src.training.ecg_filter_loader import digest
from src.training.trainer import write_json
from src.training.unimodal_locked import PLAN_PATH,SOURCE_PATHS,seed_config

def main():
    if PLAN_PATH.exists():raise FileExistsError('Historical seed plan must not be overwritten')
    gates={s:ROOT/f'01_inventory/u09/step{s}_acceptance.json' for s in [68,70,71,72]}
    for path in gates.values():
        if json.loads(path.read_text())['status']!='PASS':raise RuntimeError('Previous step not accepted')
    models={};runs=[];pending_configs=[]
    for modality,step in [('cxr',68),('ecg',70),('labs',72)]:
        selected=json.loads(gates[step].read_text())['selected_run']
        run=ROOT/'06_runs'/selected
        m=json.loads((run/'run_manifest.json').read_text());base=yaml.safe_load((run/'config.yaml').read_text())
        if m['status']!='COMPLETE' or m['test_evaluations']!=0 or base['seed']!=20260904:
            raise RuntimeError('Ineligible selected seed01')
        if digest(run/'config.yaml')!=m['configuration_sha256']:raise ValueError('Selected config changed')
        for name,sha in m['artifacts'].items():
            if digest(run/name)!=sha:raise ValueError('Selected artifact changed: '+name)
        for name,sha in m['source_hashes'].items():
            if digest(run/'code_snapshot'/name)!=sha:raise ValueError('Selected snapshot changed: '+name)
            if digest(ROOT/name)!=sha:raise ValueError('Source differs from selected run: '+name)
        models[modality]=dict(source_run_id=selected,source_config=f'06_runs/{selected}/config.yaml',
            config_sha256=digest(run/'config.yaml'),manifest_sha256=digest(run/'run_manifest.json'),
            best_checkpoint_sha256=digest(run/'best.ckpt'),selection_step=step)
        for i,seed in enumerate(range(20260904,20260909),1):
            label=f'seed{i:02d}';run_id=selected if i==1 else f'{modality}_{label}'
            entry=dict(modality=modality,seed_label=label,seed=seed,run_id=run_id,reuse_seed01=i==1)
            if i>1:
                target=ROOT/'05_configs'/f'{run_id}.yaml'
                if target.exists() or (ROOT/'06_runs'/run_id).exists():raise FileExistsError('Seed output already exists')
                config=seed_config(base,entry)
                pending_configs.append((target,config,entry))
            runs.append(entry)
    sources={s:digest(ROOT/s) for s in SOURCE_PATHS}
    for target,config,entry in pending_configs:
        with target.open('x',encoding='utf-8') as f:yaml.safe_dump(config,f,sort_keys=False,allow_unicode=True)
        entry['configuration_sha256']=digest(target)
    plan=dict(scope='U09 step73 three selected recipes, five fixed seeds each',
        seeds=list(range(20260904,20260909)),models=models,runs=runs,
        gate_hashes={str(k):digest(v) for k,v in gates.items()},
        source_hashes=sources,
        labs_user_selection=json.loads(gates[72].read_text())['selection_approval'],
        labs_user_selection_sha256=json.loads(gates[72].read_text())['selection_approval_sha256'],
        cohort_sha256=digest(ROOT/'02_cohort/cohort_index_v1.parquet'),
        checkpoint_selection='Validation AUPRC only, same early stopping and schedule as selected seed01',
        best_modality_selection='Mean validation AUPRC across five seeds; tie: lower mean validation Brier, then higher mean AUROC, then modality name. Freeze before test evaluation.',
        test_policy='Evaluate every selected best checkpoint once after all 15 training runs complete; no retuning or best-seed selection from test.',
        prediction_unit='One frozen admission per sample; patient-level bootstrap clusters all admissions of a patient.',
        bootstrap=dict(repetitions=2000,seed=20260909,unit='subject_id clusters',
            implementation='Official scipy.stats.bootstrap (SciPy 1.15.3), method=percentile; cluster IDs are resampled and expanded to admissions.',
            method='Paired patient-cluster resampling with replacement within each split; percentile 2.5/97.5 of the mean metric across the same five fixed models. Undefined draws recorded, not replaced.',
            seed_sd='Sample standard deviation across five runs, ddof=1; distinct from patient-sampling CI.',
            model_uncertainty='CI is conditional on the five fitted models and does not include hyperparameter-selection uncertainty.',
            best_modality='Selected on validation only; any different test ranking remains descriptive.'),
        historical_seed01_policy='Reuse selected seed01 directory; retain initial and nonselected search trials unchanged and exclude them from the 15 main runs.')
    write_json(PLAN_PATH,plan)
    print(json.dumps(dict(status='LOCKED',plan_sha256=digest(PLAN_PATH),new_runs=12,total_main_runs=15)),flush=True)

if __name__=='__main__':main()
