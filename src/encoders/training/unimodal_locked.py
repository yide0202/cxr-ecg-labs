"""Step73 shared glue: retain each selected U09 architecture and training recipe."""
import json
from pathlib import Path
import torch,yaml
from src.data.features_checks import ROOT
from src.data.dataloader_factory import make_dataloader
from src.models.cxr_baseline import CXRBaseline
from src.models.ecg_baseline import ECGBaseline
from src.models.labs_baseline import LabsBaseline,OfficialFocalLoss
from src.training.ecg_filter_loader import digest

PLAN_PATH=ROOT/'05_configs/unimodal_seed_plan.json'
SOURCE_PATHS=['src/training/unimodal_locked.py','src/training/setup_unimodal_seeds.py',
 'src/training/run_unimodal_locked.py','src/training/run_unimodal_seeds.py',
 'src/training/trainer.py','src/evaluation/evaluator.py','src/data/u08_audit.py',
 'src/data/tri_modal_dataset.py','src/data/dataloader_factory.py','src/data/collate.py',
 'src/data/cxr_train_transform.py','src/data/cxr_val_transform.py','src/utils/seed.py',
 'src/models/cxr_baseline.py','src/models/ecg_baseline.py','src/models/ribeiro_official.py',
 'src/models/labs_baseline.py','src/models/rtdl_official.py','src/training/ecg_filter_loader.py',
 'tests/test_unimodal_locked.py']

def read_plan(expected_sha):
    if digest(PLAN_PATH)!=expected_sha:raise ValueError('Five-seed locked plan changed')
    plan=json.loads(PLAN_PATH.read_text())
    if plan['seeds']!=[20260904,20260905,20260906,20260907,20260908]:
        raise ValueError('Unplanned seed mapping')
    if len(plan['runs'])!=15:raise ValueError('Expected 15 main runs')
    for step in [68,70,71,72]:
        gate=ROOT/f'01_inventory/u09/step{step}_acceptance.json'
        if digest(gate)!=plan['gate_hashes'][str(step)]:raise ValueError('Selection gate changed')
        if json.loads(gate.read_text())['status']!='PASS':raise ValueError('Prior step not accepted')
    for source,sha in plan['source_hashes'].items():
        if digest(ROOT/source)!=sha:raise ValueError('Locked training source changed: '+source)
    if digest(ROOT/'02_cohort/cohort_index_v1.parquet')!=plan['cohort_sha256']:
        raise ValueError('Frozen cohort changed')
    return plan

def seed_config(base,entry):
    config={**base,'run_id':entry['run_id'],'step':73,'seed':entry['seed'],
            'seed_label':entry['seed_label']}
    if entry['modality']=='labs':
        config['recipe_basis']={
            'model':f"Official RTDL MLP: input {base['input_shape']}, {base['hidden_layers']} hidden blocks of width {base['hidden_dim']}, {base['total_linear_layers']} total affine layers; dropout {base['dropout']}.",
            'training':f"AdamW lr {base['learning_rate']}, weight decay {base['weight_decay']}; executable loss {base['loss']}, positive weight {base['pos_weight']}; same locked schedule and training budget as selected seed01.",
            'local_choices':'100 frozen U07 inputs; ordinary BCE at positive weight 1. No threshold adjustment, calibration, new preprocessing, or published-score reproduction.'}
    return config

def expected_config(plan,entry):
    selected=plan['models'][entry['modality']]
    base_path=ROOT/selected['source_config']
    if digest(base_path)!=selected['config_sha256']:raise ValueError('Selected config changed')
    base=yaml.safe_load(base_path.read_text())
    if entry['reuse_seed01']:return base
    return seed_config(base,entry)

def build_model(modality,config):
    if modality=='cxr':return CXRBaseline(ROOT/config['weights'],config['freeze_epochs'],config['freeze_strategy'])
    if modality=='ecg':return ECGBaseline(config)
    if modality=='labs':return LabsBaseline(config)
    raise ValueError('Unknown modality')

def build_optimizer(model,modality,config):
    cls=torch.optim.Adam if modality=='cxr' else torch.optim.AdamW
    if config['optimizer']!=cls.__name__:raise ValueError('Optimizer changed')
    optimizer=cls(model.parameters(),lr=config['learning_rate'],betas=tuple(config['betas']),
                  weight_decay=config['weight_decay'])
    extra={} if modality=='cxr' else {'min_lr':config['scheduler_min_lr']}
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',
        factor=config['scheduler_factor'],patience=config['scheduler_patience'],**extra)
    return optimizer,scheduler

def make_loader(modality,config,split,*,test_authorized=False):
    if split not in ['train','validation','test']:raise ValueError('Unknown split')
    if config['test_access']:raise ValueError('Training configuration must remain test-blind')
    if split=='test' and not test_authorized:raise ValueError('Test requires completed training/config lock')
    if modality=='cxr' and (config['resolution']!=224 or config['augmentation']):
        raise ValueError('Selected CXR preprocessing changed')
    if modality=='ecg' and config['filter_mode']!='none':raise ValueError('Selected ECG filter changed')
    # Exact U08 route used by all three selected seed01 runs, without adapters.
    return make_dataloader(split,batch_size=config['batch_size'],num_workers=config['num_workers'],
        modalities=[modality],seed=config['seed'],augment=False,drop_last=False)

def set_criterion(trainer,modality,config):
    if modality=='labs' and config['loss']=='official_sigmoid_focal':
        trainer.criterion=OfficialFocalLoss(config)

def verify_completed(plan,entry):
    run=ROOT/'06_runs'/entry['run_id']
    manifest=json.loads((run/'run_manifest.json').read_text())
    if manifest['status']!='COMPLETE' or manifest['test_evaluations']!=0:
        raise RuntimeError('Run incomplete or test used during training: '+entry['run_id'])
    if manifest['seed']!=entry['seed']:raise ValueError('Seed mismatch')
    config=yaml.safe_load((run/'config.yaml').read_text())
    if config!=expected_config(plan,entry):raise ValueError('Locked configuration mismatch')
    if digest(run/'config.yaml')!=manifest['configuration_sha256']:raise ValueError('Run config hash mismatch')
    for name,sha in manifest['artifacts'].items():
        if digest(run/name)!=sha:raise ValueError('Run artifact changed: '+str(run/name))
    if not entry['reuse_seed01'] and manifest['plan_sha256']!=digest(PLAN_PATH):
        raise ValueError('Run belongs to another seed plan')
    if entry['reuse_seed01']:
        selected=plan['models'][entry['modality']]
        if digest(run/'run_manifest.json')!=selected['manifest_sha256']:
            raise ValueError('Historical selected run changed')
    return config,manifest
