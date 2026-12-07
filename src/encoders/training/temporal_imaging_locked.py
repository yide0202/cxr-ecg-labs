"""Locked CXR/ECG retraining on the user-approved repaired cohort; no search."""
import json,hashlib,importlib.metadata,sys,time
from pathlib import Path
import yaml,torch
from src.data.features_checks import ROOT,digest,verify_lineage
from src.data.dataloader_factory_temporal import make_dataloader
from src.training.unimodal_locked import build_model,build_optimizer,set_criterion
from src.training.run_temporal_labs import once

PLAN_PATH=ROOT/'05_configs/imaging_g3_seed_plan.json'
SOURCE_PATHS=[
 'src/training/g3_imaging_locked.py','src/training/run_g3_imaging.py',
 'src/training/unimodal_locked.py','src/training/run_g3_labs.py','src/training/trainer.py',
 'src/evaluation/evaluator.py','src/data/u08_audit.py','src/data/labs_revision.py',
 'src/data/tri_modal_dataset.py','src/data/tri_modal_dataset_g3.py',
 'src/data/dataloader_factory.py','src/data/dataloader_factory_g3.py','src/data/collate.py',
 'src/data/cxr_train_transform.py','src/data/cxr_val_transform.py','src/utils/seed.py',
 'src/models/cxr_baseline.py','src/models/ecg_baseline.py','src/models/ribeiro_official.py',
 'src/models/labs_baseline.py','src/models/rtdl_official.py','src/training/ecg_filter_loader.py',
 'src/data/rebuild_ecg_g3.py','tests/test_dataset_g3.py']
def initialize():
    c,h=verify_lineage();train=c[c.split.eq('train')];positive=int(train.hospital_expire_flag.sum())
    assert len(c)==6085 and len(train)==5416 and positive==514
    ecg=ROOT/'03_processed/ecg/v2_g3';manifest=json.loads((ecg/'u06_manifest.json').read_text())
    assert manifest['status']=='PASS' and manifest['cohort_sha256']==h and manifest['train_fit_rows']==5416
    spec=json.loads((ROOT/'05_configs/env-spec.json').read_text())
    spec_hash=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:8]
    assert spec_hash=='978921a8'
    ref=json.loads((ROOT/'06_runs/labs_seed05_g3_focal/environment.txt').read_text())
    assert sys.version==ref['python'] and torch.__version__==ref['torch']
    for name,version in ref['packages'].items():assert importlib.metadata.version(name)==version
    weight=(len(train)-positive)/positive
    policy={'fit_rows':len(train),'positive':positive,'negative':len(train)-positive,'pos_weight':weight,
        'cohort_sha256':h,'weighted_sampler':False,'validation_test_labels_used_to_choose_strategy':0,
        'rule':'Unchanged U08 training negative/positive ratio; refit after approved three train exclusions.'}
    once(ROOT/'05_configs/class_balance_policy_g3.json',json.dumps(policy,indent=2))
    original=json.loads((ROOT/'05_configs/unimodal_seed_plan.json').read_text())
    plan={'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'seeds':original['seeds'],
        'cohort_sha256':h,'models':{},'runs':[],'environment_spec_hash':spec_hash,
        'authorization':'CXR and ECG each five original locked seeds on repaired cohort, then U10 if valid.',
        'recipe_change_policy':'Only run/seed/version metadata and training-derived class weight/ECG scaler updated. No new architecture, search, schedule, threshold or loss.',
        'test_evaluations':0}
    for modality in ['cxr','ecg']:
        selected=original['models'][modality];path=ROOT/selected['source_config']
        assert digest(path)==selected['config_sha256']
        base=yaml.safe_load(path.read_text())
        plan['models'][modality]=selected
        for n,seed in enumerate(plan['seeds'],1):
            run_id=f'{modality}_seed{n:02d}_g3'
            cfg={**base,'run_id':run_id,'step':73,'seed':seed,'seed_label':f'seed{n:02d}',
                'cohort_sha256':h,'pos_weight':weight,'train_rows':len(train),'train_positive':positive,
                'data_revision':'g3_matched_v1','scope':'Locked-recipe retraining; train/validation only; no search.',
                'base_config':selected['source_config']}
            if modality=='ecg':cfg['normalization_sha256']=digest(ecg/'ecg_normalization.json')
            assert not cfg['test_access']
            cfg_path=ROOT/'05_configs'/f'{run_id}.yaml'
            once(cfg_path,yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
            plan['runs'].append({'run_id':run_id,'modality':modality,'seed':seed,'seed_label':f'seed{n:02d}',
                'reuse_seed01':False,'configuration_sha256':digest(cfg_path)})
    plan['source_hashes']={p:digest(ROOT/p) for p in SOURCE_PATHS}
    protected=json.loads((ROOT/'05_configs/labs_seed01_g3_focal_plan.json').read_text())['preservation_hashes']
    for n in range(1,6):
        run=ROOT/f'06_runs/labs_seed{n:02d}_g3_focal'
        for file in ['run_manifest.json','best.ckpt','predictions.parquet','metrics.json','config.yaml']:
            p=run/file;protected[str(p.relative_to(ROOT)).replace('\\','/')]=digest(p)
    plan['preservation_hashes']=protected
    paths=['05_configs/labs_data_revision.json','05_configs/class_balance_policy_g3.json',
        '02_cohort/g3_storetime/cohort_index_v1.parquet','03_processed/cxr/v1/cxr_224.npy',
        '03_processed/cxr/v1/cxr_processed_index.csv','03_processed/ecg/v2_g3/u06_manifest.json',
        '03_processed/ecg/v2_g3/ecg_normalization.json','03_processed/ecg/v2_g3/ecg_5000.npy',
        '03_processed/ecg/v2_g3/ecg_processed_index.csv','03_processed/labs/v2_storetime/labs_features_v1.parquet',
        '03_processed/labs/v2_storetime/stats.json','requirements.lock']
    plan['data_hashes']={p:digest(ROOT/p) for p in paths}
    once(PLAN_PATH,json.dumps(plan,indent=2,ensure_ascii=False))
    print(json.dumps({'status':'PLAN_LOCKED','runs':10,'plan_sha256':digest(PLAN_PATH),'pos_weight':weight}),flush=True)
def read_plan(expected):
    if digest(PLAN_PATH)!=expected:raise ValueError('Plan changed')
    plan=json.loads(PLAN_PATH.read_text())
    if len(plan['runs'])!=10 or plan['seeds']!=list(range(20260904,20260909)):raise ValueError('Seed plan mismatch')
    for section in ['source_hashes','data_hashes','preservation_hashes']:
        for path,sha in plan[section].items():
            if digest(ROOT/path)!=sha:raise ValueError('Artifact changed: '+path)
    return plan
def expected_config(plan,entry):
    cfg=yaml.safe_load((ROOT/f"05_configs/{entry['run_id']}.yaml").read_text())
    base=yaml.safe_load((ROOT/plan['models'][entry['modality']]['source_config']).read_text())
    allowed={'run_id','step','seed','seed_label','cohort_sha256','pos_weight','train_rows','train_positive','data_revision','scope','base_config'}
    if entry['modality']=='ecg':allowed.add('normalization_sha256')
    if {k:v for k,v in cfg.items() if k not in allowed}!={k:v for k,v in base.items() if k not in allowed}:
        raise ValueError('Locked recipe changed')
    return cfg
def make_loader(modality,config,split,*,test_authorized=False):
    if config['test_access'] or split not in ['train','validation','test']:raise ValueError('Invalid split policy')
    if split=='test' and not test_authorized:raise ValueError('Test not authorized for training')
    if modality=='cxr' and (config['resolution']!=224 or config['augmentation']):raise ValueError('CXR recipe changed')
    if modality=='ecg' and config['filter_mode']!='none':raise ValueError('ECG filter changed')
    return make_dataloader(split,batch_size=config['batch_size'],num_workers=config['num_workers'],
        modalities=[modality],seed=config['seed'],augment=False,drop_last=False)
if __name__=='__main__':initialize()
