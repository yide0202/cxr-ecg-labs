"""Final U09 ECG output inventory. No new training or evaluation."""
from pathlib import Path
import argparse,datetime,json
import pandas as pd
import yaml
from src.data.features_checks import ROOT
from src.training.ecg_filter_loader import digest
from src.training.trainer import write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--complete',action='store_true');args=p.parse_args()
    inv=ROOT/'01_inventory/u09'
    for step in [69,70]:
        if json.loads((inv/f'step{step}_acceptance.json').read_text())['status']!='PASS':raise RuntimeError('Incomplete ECG step')
    plan_path=ROOT/'05_configs/ecg_model_selection_plan.json'
    plan=json.loads(plan_path.read_text())
    pinned_plan='0e74376a22c2f635c9accf1c11b34327d619e41bb5e8556895b7b820e9d93739'
    if digest(plan_path)!=pinned_plan:raise ValueError('Locked plan changed since stage-one review')
    base_path=ROOT/'05_configs/ecg_seed01.yaml'
    if digest(base_path)!=plan['base_config_sha256']:raise ValueError('Base configuration changed')
    base=yaml.safe_load(base_path.read_text())
    stage1=json.loads((inv/'ecg_audit/stage1_review.json').read_text())
    if stage1['stage_two_required_plan_sha256']!=pinned_plan:raise ValueError('Stage-one plan pin mismatch')
    # These two dependencies were not snapshotted by the runner. Current hashes
    # can establish continuity since the stage-one inspection, not past runtime bytes.
    unsnapshotted={}
    for name in ['src/data/u08_audit.py','src/data/collate.py']:
        current=digest(ROOT/name)
        if current!=stage1['audited_input_hashes'][name+'_current_unsnapshotted']:
            raise ValueError('Unsnapshotted dependency changed since stage-one inspection: '+name)
        unsnapshotted[name]=dict(current_sha256=current,runtime_snapshot_available=False,
            verified_since='stage-one read-only inspection only')
    table=pd.read_csv(ROOT/'09_tables/ecg_model_selection.csv')
    if table.run_id.tolist()!=[v['run_id'] for v in plan['variants']] or table.selected.sum()!=1:raise ValueError('Incomplete selection table')
    cohort=digest(ROOT/'02_cohort/cohort_index_v1.parquet')
    if cohort!=plan['cohort_sha256']:raise ValueError('Cohort changed')
    cache=ROOT/'03_processed/ecg/v1/ecg_5000.npy';cache_sha=digest(cache)
    if cache_sha!=cache.with_suffix('.sha256').read_text().split()[0]:raise ValueError('ECG cache differs from U06 freeze')
    initial=json.loads((ROOT/'06_runs/cxr_seed01/run_manifest.json').read_text())
    unchanged=['src/training/trainer.py','src/evaluation/evaluator.py','src/data/tri_modal_dataset.py',
        'src/data/dataloader_factory.py','src/data/cxr_train_transform.py','src/data/cxr_val_transform.py']
    for name in unchanged:
        if digest(ROOT/name)!=initial['source_hashes'][name]:raise ValueError('Existing CXR/shared source changed: '+name)
    outputs=['09_tables/ecg_model_selection.csv','05_configs/ecg_model_selection_plan.json',
        'src/models/ecg_baseline.py','src/models/ribeiro_official.py','src/training/run_ecg.py',
        'src/training/run_ecg_selection.py','src/training/ecg_filter_loader.py',
        'src/training/finalize_u09_ecg.py','tests/test_ecg_baseline.py','tests/test_ecg_filter_loader.py',
        '01_inventory/u09/step69_ecg_tests.log','01_inventory/u09/step69_ecg_tests.xml',
        '01_inventory/u09/step70_filter_loader_tests.log','01_inventory/u09/step70_filter_loader_tests.xml',
        '01_inventory/u09/step69_acceptance.json','01_inventory/u09/step70_acceptance.json',
        '01_inventory/u09/ecg_audit/stage1_review.json',
        '06_runs/ecg_seed01_bandpass/ecg_filter_cache_manifest.json',
        '06_runs/ecg_seed01_bandpass/ecg_filtered_index.parquet']
    for run_id in table.run_id:
        m=json.loads((ROOT/'06_runs'/run_id/'run_manifest.json').read_text())
        if m['status']!='COMPLETE' or m['test_evaluations'] or not m['acceptance']['finite_loss_and_gradients']:raise ValueError('Invalid completed run')
        if m['plan_sha256']!=pinned_plan:raise ValueError('Cross-run plan hash mismatch: '+run_id)
        variant=next(v for v in plan['variants'] if v['run_id']==run_id)
        expected={**base,**variant['changes'],'run_id':run_id,'step':69 if variant['factor']=='initial' else 70}
        configuration=ROOT/'06_runs'/run_id/'config.yaml'
        frozen=ROOT/'05_configs'/f'{run_id}.yaml'
        if yaml.safe_load(configuration.read_text())!=expected:raise ValueError('Run configuration differs from plan: '+run_id)
        expected_hash=stage1['audited_input_hashes'][f'05_configs/{run_id}.yaml']
        if digest(configuration)!=expected_hash or digest(frozen)!=expected_hash or m['configuration_sha256']!=expected_hash:
            raise ValueError('Cross-run configuration hash mismatch: '+run_id)
        for name,sha in m['source_hashes'].items():
            if digest(ROOT/name)!=sha or digest(ROOT/'06_runs'/run_id/'code_snapshot'/name)!=sha:
                raise ValueError('Runtime source snapshot mismatch: '+run_id+':'+name)
        for name,sha in m['artifacts'].items():
            if digest(ROOT/'06_runs'/run_id/name)!=sha:raise ValueError('Run artifact hash mismatch: '+run_id+':'+name)
        for name in ['config.yaml','environment.txt','train.log','best.ckpt','predictions.parquet','metrics.json','run_manifest.json']:
            path=f'06_runs/{run_id}/{name}'
            if not (ROOT/path).is_file() or not (ROOT/path).stat().st_size:raise FileNotFoundError(path)
            outputs.append(path)
    status='TRAINING_COMPLETE_AUDIT_PENDING'
    if args.complete:
        audit_path=inv/'ecg_audit/EXPERIMENT_AUDIT.json'
        audit=json.loads(audit_path.read_text())
        if audit['verdict'].upper()=='FAIL':raise RuntimeError('Unresolved integrity blocker')
        outputs.extend(['01_inventory/u09/ecg_audit/EXPERIMENT_AUDIT.json','01_inventory/u09/ecg_audit/EXPERIMENT_AUDIT.md'])
        status='COMPLETE_WITH_DOCUMENTED_LIMITATIONS'
    m=dict(unit='U09_ECG',scope='steps69-70 only',status=status,completed_training_steps=[69,70],
        remaining_U09_steps=[71,72,73,74],auto_continue=False,selected_run=table.loc[table.selected,'run_id'].item(),
        configurations=len(table),seeds=int(table.seed.nunique()),test_evaluations=0,
        cohort_sha256=cohort,ecg_tensor_sha256=cache_sha,ecg_tensor_matches_U06=True,
        existing_CXR_and_shared_sources_unchanged=True,
        locked_plan_sha256=pinned_plan,all_six_runs_match_original_plan_and_configurations=True,
        runtime_dependency_snapshot_limitation=unsnapshotted,
        limitations=['One seed and validation selection only; no test/generalization claim.',
            'Prediction unit is admission, not an aggregate unique-patient probability.',
            'Two shared dependencies lacked contemporaneous runtime snapshots; no historical snapshots were altered.'],
        required_outputs={name:digest(ROOT/name) for name in outputs},
        recorded_at=datetime.datetime.now().astimezone().isoformat())
    write_json(inv/'u09_ecg_manifest.json',m)
    print(json.dumps({k:v for k,v in m.items() if k!='required_outputs'},ensure_ascii=False))
if __name__=='__main__':main()
