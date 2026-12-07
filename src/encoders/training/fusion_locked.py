"""U12 pre-registration and ordered gates. Never rewrite a frozen prior artifact."""
import argparse, hashlib, inspect, json, sys, time
from pathlib import Path
import torch
from src.data.features_checks import ROOT, digest, verify_lineage
from src.data.complete_feature_cache import verify_cache, cache_path
from src.training.trainer import write_json

CFG=ROOT/'05_configs/u12_v1'
AUD=ROOT/'01_inventory/u12'
RUN=ROOT/'06_runs/proposed_runs'
PLAN=CFG/'proposed_plan.json'
MASK_SHA='294238f49e068fe90316a97524fc6dac04704201067e65578e1e9e6f1f414a84'
SOURCE_NAMES=['src/models/modality_embedding.py','src/models/masked_inputs.py',
 'src/models/masked_transformer.py','src/training/u12_locked.py','src/training/train_proposed.py',
 'tests/test_masked_attention.py']

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def rel(path): return Path(path).relative_to(ROOT).as_posix()
def once(path,obj):
    path=Path(path)
    if path.exists(): raise FileExistsError(str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    write_json(path,obj)
def check_hashes(mapping):
    for path,sha in mapping.items():
        if digest(ROOT/path)!=sha: raise ValueError('Frozen artifact changed: '+path)

def initialize():
    if PLAN.exists(): raise FileExistsError('U12 plan already exists')
    cohort,sha=verify_lineage()
    if len(cohort)!=6085: raise ValueError('Unexpected frozen cohort')
    if read(ROOT/'01_inventory/u11/step90_acceptance.json')['status']!='PASS': raise ValueError('G7 not passed')
    pointer=read(ROOT/'05_configs/current_u10_reference.json')
    if digest(ROOT/pointer['manifest'])!=pointer['sha256']: raise ValueError('Reference pointer changed')
    reference=read(ROOT/pointer['manifest'])
    if reference['cohort_sha256']!=sha: raise ValueError('Reference cohort differs')
    if digest(ROOT/'04_masks/mask_manifest_v1.json')!=MASK_SHA: raise ValueError('Mask manifest changed')
    mask=read(ROOT/'04_masks/mask_manifest_v1.json')
    check_hashes(mask['files']);check_hashes(mask['source_hashes']);check_hashes(mask['configuration_hashes'])
    original=read(ROOT/'05_configs/complete_seed_plan.json')
    common={**original['common'],'family':'complete_transformer','strategy':'frozen',
        'norm_first':True,'modality_type_embedding':True,'missing_mode':'masked',
        'selection_metric':'validation_macro7_AUPRC','scheduler_metric':'validation_macro7_AUPRC',
        'scheduler_mode':'max','balanced':True,'dropout_probabilities':[1/7]*7,
        'consistency_kind':'probability_mse','lambda_cons':0.,'threads':4,
        'num_workers':0,'test_access':False,'unit':'U12','cohort_sha256':sha}
    candidates=[{'candidate':'p00_base','change':'none','lambda_cons':0.},
        {'candidate':'p01_cons01','change':'lambda_cons','lambda_cons':.1},
        {'candidate':'p02_d256','change':'embedding_dim','lambda_cons':.1,'embedding_dim':256,'transformer_ff_dim':512},
        {'candidate':'p03_layers2','change':'transformer_layers','lambda_cons':.1,'transformer_layers':2},
        {'candidate':'p04_heads8','change':'attention_heads','lambda_cons':.1,'attention_heads':8},
        {'candidate':'p05_complete50','change':'dropout_sampling','lambda_cons':.1,'dropout_probabilities':[1/12]*6+[.5]},
        {'candidate':'p06_cons05','change':'lambda_cons','lambda_cons':.5}]
    protected={**reference['data_hashes'],**original['source_hashes'],**mask['files'],
        **mask['source_hashes'],**mask['configuration_hashes']}
    for name in ['05_configs/current_u10_reference.json',pointer['manifest'],
        '04_masks/mask_manifest_v1.json','04_masks/mask_manifest_v1.sha256',
        '01_inventory/u11/step90_acceptance.json','05_configs/complete_seed_plan.json']:
        protected[name]=digest(ROOT/name)
    for n in range(1,6):
        label=f'seed{n:02d}';config={**common,'seed_label':label,'seed':original['seeds'][n-1]}
        sources=original['encoder_sources'][label];verify_cache(config,sources)
        for name in ('manifest.json','train.npz','validation.npz'):
            path=cache_path(label)/name;protected[rel(path)]=digest(path)
        for source in sources.values():
            protected[source['checkpoint']]=source['checkpoint_sha256']
    # U10 results/metadata are protected without loading their test predictions.
    for directory in ['06_runs/complete_runs','06_runs/complete_evaluation','07_analysis/u10_preln1_v1','01_inventory/u11','05_configs']:
        for path in (ROOT/directory).rglob('*'):
            if path.is_file() and path.suffix in ('.json','.yaml','.csv','.parquet','.npz','.ckpt'):
                protected.setdefault(rel(path),digest(path))
    check_hashes(protected)
    env=read(ROOT/'05_configs/env-spec.json')
    env_hash=hashlib.sha256(json.dumps(env,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:8]
    if env_hash!='978921a8': raise ValueError('Environment specification changed')
    runtime={}
    for name,cls in [('transformer',torch.nn.TransformerEncoder),('embedding',torch.nn.Embedding),('loss',torch.nn.MSELoss)]:
        path=Path(inspect.getsourcefile(cls));runtime[name]={'path':str(path),'sha256':digest(path)}
    once(PLAN,{'status':'LOCKED','created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
      'unit':'U12','steps':list(range(91,99)),'cohort_sha256':sha,'env_hash':env_hash,
      'seeds':original['seeds'],'encoder_sources':original['encoder_sources'],
      'common':common,'candidates':candidates,'search_seed_numbers':[1],
      'budget':{'search_configurations':7,'search_seeds':1,'includes_step95_base':True,
          'additional_final_seeds':4,'maximum_distinct_training_runs':11,'max_epochs_per_run':50,'maximum_epochs':550},
      'selection_rule':'Highest validation macro mean of the seven combination AUPRC values at each checkpoint; exact ties lower macro Brier, higher macro AUROC, candidate id. No test reading/selection. Review numerical validity and all combination curves; retain overfit warnings, no retrospective numerical cutoff.',
      'design':'Predeclared small one-factor-at-a-time comparison around p01 plus no-consistency p00; not an exhaustive Cartesian grid; no post-result expansion.',
      'step95_acceptance':'Real train/validation only; finite nonzero gradients, all samples once per epoch, every combination validation loss improves versus untrained initialization at selected checkpoint, macro/full AUPRC above prevalence. Retain overfitting warnings.',
      'step97_eligibility':'Every run must complete numerical/alignment/checkpoint checks; retain lower-performing candidates, do not silently drop a seed or failed run. Any major failure stops the sequence.',
      'step98_rule':'Reuse exactly selected seed01; train only seeds02-05 with locked config. After all five checkpoints are frozen, evaluate the seven U11 test masks without selection or calibration.',
      'validation_protocol':'All 418 validation admissions in all seven fixed combinations, equal combination weight; directly use existing U11 combination map/engine, no random validation dropout.',
      'test_mask_manifest_sha256':MASK_SHA,'test_mask_path':'04_masks/test_masks_7comb.npz',
      'teacher':reference['operational_teacher'],
      'teacher_policy':'Frozen operational U10 Concat seed01 for all student seeds; teacher uses its OWN seed01 features, key-joined train only. No U10 weight update, no cross-seed feature substitution. Stop-gradient probability MSE on partial views only.',
      'frozen_reference_pointer':pointer,'protected_hashes':protected,'runtime_sources':runtime,
      'technical_choices_not_explicit_in_topic':['Exact finite candidate list/budget','Validation metric is macro AUPRC over seven combinations','Frozen encoder continuation','Pre-LN and FFN=2*d inherited convention','Probability MSE and lambda 0/0.1/0.5','Scheduler follows validation macro AUPRC (max)'],
      'official_references':['https://github.com/pytorch/pytorch/blob/v2.12.1/torch/nn/modules/transformer.py',
        'https://github.com/pytorch/pytorch/blob/v2.12.1/torch/nn/modules/sparse.py',
        'https://github.com/pytorch/tutorials/blob/main/beginner_source/knowledge_distillation_tutorial.py'],
      'adaptation_scope':'Official torch Embedding/TransformerEncoder/key_padding_mask/MSE and existing official encoders used directly. Local clinical three-token wiring/protocol only; not a claim of reproducing ARMOUR or DrFuse, which remain U13 baselines.',
      'test_use_during_search':False})
    print(json.dumps({'event':'U12_PLAN_LOCKED','sha256':digest(PLAN),'candidates':7,'max_runs':11,'protected_files':len(protected)}),flush=True)

def plan(*,verify=False):
    p=read(PLAN)
    if verify: check_hashes(p['protected_hashes'])
    for spec in p['runtime_sources'].values():
        if digest(spec['path'])!=spec['sha256']: raise ValueError('Official runtime source changed')
    return p
def config_for(candidate,number=1):
    p=plan();c=next(c for c in p['candidates'] if c['candidate']==candidate)
    if number not in range(1,6): raise ValueError('Unplanned seed')
    return {**p['common'],**c,'seed_label':f'seed{number:02d}','seed':p['seeds'][number-1],
        'run_id':'proposed_base_seed01' if candidate=='p00_base' and number==1 else f'proposed_{candidate}_seed{number:02d}'}
def folder_for(config):
    return ROOT/'06_runs/proposed_base_seed01' if config['run_id']=='proposed_base_seed01' else RUN/config['run_id']
def require(step):
    p=read(AUD/f'step{step}_acceptance.json')
    if p['status']!='PASS' or p['plan_sha256']!=digest(PLAN): raise ValueError('Previous step not accepted')
    check_hashes(p['outputs']);return p
def accept(step,files,**details):
    if step>91: require(step-1)
    once(AUD/f'step{step}_acceptance.json',{'step':step,'status':'PASS','plan_sha256':digest(PLAN),
        'outputs':{rel(p):digest(p) for p in files},**details})
    print(json.dumps({'event':'STEP_PASS','step':step,**details},ensure_ascii=False),flush=True)
def lock_code(step):
    require(step-1)
    names=SOURCE_NAMES+(['src/training/consistency_loss.py'] if step==97 else [])
    once(CFG/f'step{step}_code_lock.json',{'plan_sha256':digest(PLAN),
        'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'sources':{p:digest(ROOT/p) for p in names}})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['initialize','verify']);a=parser.parse_args()
    initialize() if a.action=='initialize' else plan(verify=True)
