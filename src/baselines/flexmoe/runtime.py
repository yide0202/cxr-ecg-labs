"""New-root runtime with explicit readonly old-input allowlist; no import-time I/O."""
from pathlib import Path
import os,sys,json,hashlib,random,time
SOURCE_ROOT=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('TOPIC1_BASELINE_ROOT',Path.cwd()/'outputs/flexmoe')).resolve()
ASSET_ROOT=Path(os.environ.get('TOPIC1_BASELINE_ASSETS',ROOT/'assets')).resolve()
MAIN=Path(os.environ.get('TOPIC1_SOURCE_ROOT',ROOT/'mainline')).resolve()
SEEDS=tuple(range(20260904,20260909))
MODALITIES=('cxr','ecg','labs')
COMBINATIONS=('001','010','100','011','101','110','111')
LOCK=ROOT/'training.json'
_GUARD_INSTALLED=False
def require_training_guard():
 check(_GUARD_INSTALLED,'Training access guard must be installed before fitting')
def check(ok,msg):
 if not ok:raise RuntimeError(msg)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def output(p):
 p=Path(p);p=(ROOT/p).resolve() if not p.is_absolute() else p.resolve();check(p.is_relative_to(ROOT),'Output escapes new flex_moe_v1 root: '+str(p));return p
def write(p,obj,exclusive=False):
 p=output(p);p.parent.mkdir(parents=True,exist_ok=True)
 if exclusive:
  with p.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
 else:
  temporary=p.with_suffix(p.suffix+'.tmp');temporary.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');temporary.replace(p)
def configure():
 sys.dont_write_bytecode=True;os.environ['PYTHONDONTWRITEBYTECODE']='1'
 for key,rel in [('TEMP','runtime/tmp'),('TMP','runtime/tmp'),('TMPDIR','runtime/tmp'),('TORCH_HOME','runtime/torch'),('CUDA_CACHE_PATH','runtime/cuda'),('MPLCONFIGDIR','runtime/matplotlib'),('XDG_CACHE_HOME','runtime/cache')]:
  p=output(rel);p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
 os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
def seed_all(seed):
 import numpy as np,torch
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.use_deterministic_algorithms(True);torch.set_num_threads(4)
def state_digest(model):
 h=hashlib.sha256()
 for name,t in model.state_dict().items():h.update(name.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def path_policy(path,writing,allow):
 p=Path(path).resolve()
 if writing:
  if not p.is_relative_to(ROOT):raise PermissionError('Writes confined to flex_moe_v1: '+str(p))
  return
 if p.is_relative_to(SOURCE_ROOT):return
 if p.is_relative_to(ROOT):
  if any(v.casefold() in ('test','supplementary','supplementary_evaluation','results','predictions') for v in p.relative_to(ROOT).parts):raise PermissionError('Evaluation sealed during fitting: '+str(p))
  return
 if p.is_relative_to(ASSET_ROOT):
  if any(v.casefold() in ('test','supplementary','supplementary_evaluation','results','predictions') for v in p.relative_to(ASSET_ROOT).parts):raise PermissionError('Held-out evaluation sealed during fitting: '+str(p))
  if str(p).casefold() not in allow:raise PermissionError('Old experiment read outside exact allowlist: '+str(p))
  return
 if p.is_relative_to(MAIN) and not p.is_relative_to(MAIN/'.venv'):raise PermissionError('Original mainline inaccessible during fitting: '+str(p))

def install_training_guard(lock):
 global _GUARD_INSTALLED
 allow={str(Path(p).resolve()).casefold() for p in lock['external_read_files']}
 def hook(event,args):
  if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
   p=os.fsdecode(args[0]);mode=args[1] if len(args)>1 else '';flags=args[2] if len(args)>2 else 0
   writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
   path_policy(p,writing,allow)
  elif event in ('os.remove','os.rmdir','os.mkdir','os.chmod','os.utime') and args and isinstance(args[0],(str,bytes,os.PathLike)):
   path_policy(os.fsdecode(args[0]),True,allow)
  elif event in ('os.rename','os.link','os.symlink'):
   for p in args[:2]:
    if isinstance(p,(str,bytes,os.PathLike)):path_policy(os.fsdecode(p),True,allow)
 sys.addaudithook(hook)
 _GUARD_INSTALLED=True
 return allow
def verify_lock():
 check(LOCK.is_file() and LOCK.with_suffix('.sha256').is_file(),'Pretraining fixed plan/code lock is required')
 value=read(LOCK);digest=sha(LOCK)
 check(LOCK.with_suffix('.sha256').read_text(encoding='ascii').split()[0]==digest,'Training lock checksum mismatch')
 check(value.get('files') and value.get('external_read_files'),'Lock must pin local implementation and external readonly inputs')
 for relative,expected in value['files'].items():
  source=(SOURCE_ROOT/relative).resolve();check(source.is_relative_to(SOURCE_ROOT),'Source path escape');check(sha(source)==expected,'Implementation/config changed: '+relative)
 for path,expected in value['external_read_files'].items():
  p=Path(path).resolve();check(p.is_relative_to(ASSET_ROOT) and not p.is_relative_to(ROOT),'External asset is not in old readonly experiment')
  check(sha(p)==expected,'Readonly asset hash changed: '+str(p))
 check(sha(SOURCE_ROOT/'configs/training.json')==value['plan_sha256'],'Predeclared plan changed')
 return value,digest

MODELS=('flex_moe',)
def validate_config(cfg):
 check(cfg['model'] in MODELS and cfg['seed'] in SEEDS,'Unregistered model or seed')
 check(cfg['seed_label']==f"seed{SEEDS.index(cfg['seed'])+1:02}",'Seed label mismatch')
 check(cfg['run_id']==cfg['model']+'_'+cfg['seed_label'],'Canonical run identity mismatch')
 fixed=dict(batch_size=16,precision='float32',optimizer='Adam',lr=1e-4,betas=[.9,.999],weight_decay=0.,pos_weight=1.,gradient_clip=1.,max_epochs=50,min_epochs=5,patience=15,min_delta=0.,scheduler='ReduceLROnPlateau',scheduler_mode='max',scheduler_factor=.5,scheduler_patience=10,sample_distribution='full50',selection='validation_macro7_AUPRC',num_workers=0,single_stage=True,first_validation_epoch=1)
 for key,value in fixed.items():check(cfg.get(key)==value,'Formal single-stage control changed: '+key)
 check(cfg.get('curriculum_sort_epochs')==5,'Only the user-authorized first five sorting epochs are permitted')
 for key in ('pretrain_epochs','stage1_epochs','stage2_max_epochs','warmup_epochs'):check(cfg.get(key) in (None,0),'Pretraining or stage budget is forbidden: '+key)
 check(cfg.get('teacher') in (None,False),'No teacher allowed in these new baselines')
 check(cfg['gate_loss_weight']==.01,'Official Flex gate loss coefficient changed')
 fixed_adapter=read(SOURCE_ROOT/'configs/model.json')
 check(cfg['adapter_config']==fixed_adapter['config'] and cfg['official_source_sha256']==fixed_adapter['official_source_sha256'],'Fixed Flex official configuration/source identity changed')
 check(cfg['source_roles']==['C2','E0','registered g3_focal Labs'],'Source encoder identity roles changed')
 for key in ('test_access','supplementary_access','source_encoders_trainable','extra_true_auxiliary_views','complete_only_warmup'):check(cfg[key] is False,'Forbidden clinical training expansion: '+key)
 check(cfg.get('feature_dims')==[2048,320,128],'Frozen feature interface changed')
 return True

def validate_plan(plan):
 configs=plan['configs'];check(len(configs)==5,'Exactly five new Flex fits required')
 check([(c['model'],c['seed']) for c in configs]==[(m,s) for m in MODELS for s in SEEDS],'Fixed execution order must be Flex seed01 through seed05')
 for cfg in configs:validate_config(cfg)
 return configs

REFERENCE_INITIALIZATIONS={'20260904': {'model_state_sha256': '0614046b1ba05b32a7fcf98319fb5defd33e6bb77600091f7aa2b5140333a130'}, '20260905': {'model_state_sha256': 'b7e791e016b054cecfb815361620125b6b8141eef1ecb558f57313d5e653c51a'}, '20260906': {'model_state_sha256': 'e3a41f2dad72ff4ddacb33758c5bb0a3a2d5212946da998c86fe22e8b31ab33c'}, '20260907': {'model_state_sha256': '65e5e1ec88aa3e42f70207624f258515ad7558a750beb03b5b4c7efa517c3b01'}, '20260908': {'model_state_sha256': 'd64acfa3fda1edaa8ad3761f4e52439272a1270f46cbe294ff45be2fee4f42c7'}}
