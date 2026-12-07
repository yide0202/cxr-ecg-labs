"""Post-freeze-only supplementary3503 Chapter18 evaluation; no fitting/search."""
from pathlib import Path
import os,sys,json,shutil,datetime,hashlib,argparse,traceback
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1];E=R/'evaluation';S=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'] + '/supplementary_validation_cxr_early_v1')
sys.path.insert(0,str(R/'src'))
from runtime import seed_all,verify_lock,sha,read,SEEDS,MODALITIES,COMBINATIONS
import numpy as np,pandas as pd,torch
import pyarrow as pa,pyarrow.parquet as pq
from scipy.special import expit
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
from threadpoolctl import threadpool_limits
from torch.utils.data import Dataset
from ablation_models import AblationModel
from formal_eval_core import weighted_metrics,patient_cluster_counts,METRICS,_infer,select_rate_logits
TARGET=('AUPRC','Brier','AUROC');IDX=[METRICS.index(m) for m in TARGET]
RATES=(.1,.3,.5,.7,.9)
REPLAY_LOGIT_ATOL=1e-5;REPLAY_PROBABILITY_ATOL=1e-6
CONDITIONS=('reference','no_modality_dropout','no_attention_mask','concat_fusion','no_consistency','sensitivity_d256','sensitivity_layers1','sensitivity_dropout03','sampling25','sampling75')

def check(ok,msg):
 if not ok:raise RuntimeError(msg)
def write(path,value):
 p=Path(path).resolve();check(p.is_relative_to(R),'Output escaped independent root');p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def event(stage,**kw):
 print(json.dumps(dict(stage=stage,**kw),ensure_ascii=False,allow_nan=False),flush=True)
def validate_frozen_plan_bindings(frozen,plan):
 expected={(x['condition_id'],x['seed']):x for x in plan['all_conditions']}
 check(len(expected)==50 and len(plan['all_conditions'])==50,'Plan binding uniqueness failed')
 actual={(b['condition'],b['seed']):b for b in frozen['bindings']}
 check(len(actual)==50 and len(frozen['bindings'])==50 and set(actual)==set(expected),'Frozen grid differs from prelocked plan')
 for key,b in actual.items():
  item=expected[key]
  check(b['checkpoint']==item['checkpoint'],'Frozen checkpoint path differs from planned condition/seed')
  check(b['effective_model_config']==item['effective_config'],'Effective runtime flags differ from prelocked plan')
  check(b['origin']==item['action'] and b['seed_label']==item['seed_label'],'Origin or seed label differs')
  for field in ('source_config','source_checkpoint','intended_lambda_cons'):
   check(b.get(field)==item.get(field),'Frozen source binding differs: '+field)
  check(b['teacher']==item['teacher_local'],'Frozen teacher path differs')
  if item['action']=='reuse':check(b['checkpoint_sha256']==item['checkpoint_sha256'],'Reused checkpoint hash differs from plan')
 check(sum(b['origin']=='new' for b in actual.values())==25 and sum(b['origin']=='reuse' for b in actual.values())==25,'New/reuse counts differ')

def validate_source_lock_chain(data_lock,model_lock,data_lock_sha256):
 check(data_lock['status']=='FROZEN_BEFORE_MODEL_INFERENCE','Unfrozen source data lock')
 check(model_lock['status']=='FROZEN_BEFORE_INFERENCE','Unfrozen source model lock')
 check(model_lock['data_lock_sha256']==data_lock_sha256,'Model lock not bound to this exact supplementary data lock')

def freeze_gate():
 p=R/'configs/ALL_MODELS_FROZEN.json';h=p.with_suffix('.sha256')
 check(p.exists() and h.exists(),'ALL_MODELS_FROZEN and SHA required BEFORE supplementary read')
 check(sha(p)==h.read_text().strip().split()[0],'Model freeze hash changed')
 f=read(p);check(f['status']=='ALL_MODELS_FROZEN_EVALUATION_SEALED','Wrong freeze status')
 check(f['new_training_runs']==25 and f['reused_models']==25 and f['conditions']==10,'Wrong declared run count')
 check(f['seeds']==SEEDS,'Model seeds changed');verify_lock()
 check(f['training_lock_sha256']==sha(R/'configs/TRAINING_LOCK.json'),'Training lock differs')
 check(f['experiment_plan_sha256']==sha(R/'configs/EXPERIMENT_PLAN.json'),'Experiment plan differs')
 plan=read(R/'configs/EXPERIMENT_PLAN.json')
 validate_frozen_plan_bindings(f,plan)
 check(set(f['bindings'][i]['condition'] for i in range(len(f['bindings'])))==set(CONDITIONS),'Condition coverage changed')
 check(len(f['bindings'])==50 and {(b['condition'],b['seed']) for b in f['bindings']}=={(c,s) for c in CONDITIONS for s in SEEDS},'50 fixed model bindings required')
 for b in f['bindings']:
  q=(R/b['checkpoint']).resolve();check(q.is_relative_to(R) and sha(q)==b['checkpoint_sha256'],'Frozen checkpoint mismatch')
 check(len(plan['comparisons'])==10,'Ten predefined comparisons required')
 return f,plan

def install_guard(sealed):
 root=R.resolve();source=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT']).resolve();env=source/'.venv';desk=Path(__import__('os').environ['TOPIC1_WORK_ROOT']).resolve()
 def hook(event,args):
  if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] or 0
   wr=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
   if wr and not p.is_relative_to(root):raise PermissionError('Write outside independent experiment')
   if not wr:
    if p.is_relative_to(desk) and not p.is_relative_to(root):raise PermissionError('Other desktop experiments and paper sealed')
    if p.is_relative_to(source) and not p.is_relative_to(env) and (sealed or not p.is_relative_to(S)):
     raise PermissionError('Unregistered source/internal test sealed')
  elif event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.utime'):
   if isinstance(args[0],(str,bytes,os.PathLike)) and not Path(os.fsdecode(args[0])).resolve().is_relative_to(root):raise PermissionError('Mutation outside independent experiment')
  elif event in ('os.rename','os.link','os.symlink'):
   for a in args[:2]:
    if isinstance(a,(str,bytes,os.PathLike)) and not Path(os.fsdecode(a)).resolve().is_relative_to(root):raise PermissionError('Move outside independent experiment')
 sys.addaudithook(hook)

class Features(Dataset):
 def __init__(self,seed):
  dims={'cxr':2048,'ecg':320,'labs':128}
  self.a={m:np.load(E/f'inputs/features/{seed}/{m}.npy',mmap_mode='r') for m in MODALITIES}
  check(all(a.shape==(3503,dims[m]) and a.dtype==np.float32 and np.isfinite(a).all() for m,a in self.a.items()),'Feature shape/finite mismatch')
 def __len__(self):return 3503
 def __getitem__(self,i):return dict(row=i,**{m:torch.from_numpy(np.array(a[i],copy=True)) for m,a in self.a.items()})

def digest_model(model):
 h=hashlib.sha256()
 for n,t in sorted(model.state_dict().items()):h.update(n.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

def prepare(frozen,plan):
 check(not E.exists(),'Evaluation output exists; preserve and review, no implicit overwrite')
 E.mkdir();(E/'inputs').mkdir();(E/'results').mkdir();(E/'statistics').mkdir();(E/'figures').mkdir()
 write(E/'EVALUATION_PLAN_LOCK.json',dict(status='LOCKED_BEFORE_SUPPLEMENTARY_READ',created=datetime.datetime.now().astimezone().isoformat(),model_lock_sha256=sha(R/'configs/ALL_MODELS_FROZEN.json'),experiment_plan_sha256=sha(R/'configs/EXPERIMENT_PLAN.json'),code={p.name:sha(p) for p in Path(__file__).parent.glob('*') if p.is_file()},conditions=CONDITIONS,seeds=SEEDS,combinations=COMBINATIONS,rates=RATES,new_inference_tasks=350,pressure_selection_tasks=250,clinical_model_trainings=0,metrics=TARGET,bootstrap_replicates=2000,bootstrap_seed=20260908,comparisons=plan['comparisons'],threshold=.5,probability_ensemble=False,calibration=False,mask_regeneration=False,replay_logit_atol=REPLAY_LOGIT_ATOL,replay_probability_atol=REPLAY_PROBABILITY_ATOL,exact_replay_separately_reported=True,internal251_read=False))
 receipts=[]
 def cp(source,rel,expected=None):
  dest=E/'inputs'/rel;before=source.stat();h=sha(source)
  if expected is not None:check(h==expected,'Source SHA mismatch '+str(source))
  dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest);check(sha(dest)==h,'Copy mismatch')
  after=source.stat();check((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Source changed during copy')
  receipts.append(dict(source=str(source),path=dest.relative_to(R).as_posix(),sha256=h,bytes=before.st_size,mtime_ns=before.st_mtime_ns));return dest
 dl=read(cp(S/'DATA_LOCK.json','DATA_LOCK.json'));ml=read(cp(S/'MODEL_LOCK.json','MODEL_LOCK.json'))
 validate_source_lock_chain(dl,ml,sha(E/'inputs/DATA_LOCK.json'))
 dlf={k.replace('\\','/'):v for k,v in dl['data_files'].items()}
 cp(S/'data/cohort.parquet','cohort.parquet',dlf['data/cohort.parquet'])
 cp(S/'data/masks.npz','masks.npz',dlf['data/masks.npz'])
 cp(S/'results/patient_bootstrap.npz','original_patient_bootstrap.npz')
 source_bindings={b['seed']:b for b in read(R/'configs/INPUT_BINDINGS.json')}
 for seed in SEEDS:
  source=source_bindings[seed]['sources']
  for m in MODALITIES:
   registered=ml['sources'][str(seed)][m]
   check(source[m]['checkpoint_sha256']==registered['checkpoint_sha256'] and source[m]['actual_config']==registered['actual_config'],'Source encoder version mismatch')
   fm=read(cp(S/f'features/{seed}/{m}_manifest.json',f'features/{seed}/{m}_manifest.json'))
   check(fm['status']=='COMPLETE' and fm['rows']==3503 and fm['model_lock_sha256']==sha(E/'inputs/MODEL_LOCK.json') and fm['source_checkpoint_sha256']==registered['checkpoint_sha256'],'Feature manifest mismatch')
   cp(S/f'features/{seed}/{m}.npy',f'features/{seed}/{m}.npy',fm['files'][f'{m}.npy'])
  for condition,method in [('reference','proposed'),('no_consistency','proposed_no_consistency')]:
   b=next(b for b in frozen['bindings'] if b['seed']==seed and b['condition']==condition)
   original=ml['bindings'][method+'_'+b['seed_label']]
   check(b['checkpoint_sha256']==original['sha256'],'Registered reference binding mismatch')
   pm=read(cp(S/f'predictions/{seed}/{method}/manifest.json',f'predictions/{seed}/{condition}/manifest.json'))
   check(pm['status']=='COMPLETE' and pm['method']==method and pm['seed']==seed and pm['model_lock_sha256']==sha(E/'inputs/MODEL_LOCK.json'),'Historical prediction identity mismatch')
   check(pm['bindings']=={c:b['checkpoint_sha256'] for c in COMBINATIONS},'Historical combination checkpoint mismatch')
   cp(S/f'predictions/{seed}/{method}/logits.npz',f'predictions/{seed}/{condition}/logits.npz',pm['file_sha256'])
 c=pd.read_parquet(E/'inputs/cohort.parquet');check(len(c)==3503 and c.subject_id.nunique()==3295 and c.hadm_id.is_unique and c.sample_id_hash.is_unique,'Wrong supplementary cohort')
 check(np.isin(c.hospital_expire_flag,[0,1]).all() and c.hospital_expire_flag.sum()==207,'Invalid cohort labels')
 overlaps={}
 for split in ('train','validation'):
  d=pd.read_parquet(R/f'inputs/data/{split}/cohort.parquet');overlaps[split]=len(set(c.subject_id)&set(d.subject_id));check(overlaps[split]==0,'Supplementary overlaps '+split)
 codes={};mask_counts=[];mask_rows=[];previous={}
 with np.load(E/'inputs/masks.npz',allow_pickle=False) as masks:
  check(np.array_equal(masks['sample_id_hash'].astype(str),c.sample_id_hash.astype(str).to_numpy()),'Frozen mask row alignment differs')
  check(set(masks.files)=={'sample_id_hash'}|{f'rate_{r:.1f}' for r in RATES},'Frozen rate set changed')
  for rate in RATES:
   key=f'rate_{rate:.1f}';mask=masks[key]
   check(mask.shape==(len(c),3) and np.isin(mask,[0,1]).all() and mask.any(1).all(),'Illegal frozen mask')
   seq=np.asarray([''.join(str(int(v)) for v in row) for row in mask]);codes[key]=seq
   missing=seq!='111';check(missing.sum()==int(np.floor(len(c)*rate+.5)),'Masked count differs from original rounding')
   current={str(k):str(code) for k,code in zip(c.sample_id_hash,seq) if code!='111'}
   check(all(current.get(k)==v for k,v in previous.items()),'Original masks lost cross-rate nesting/combination identity');previous=current
   for code in COMBINATIONS:mask_counts.append(dict(condition=key,missing_rate=rate,combination=code,count=int((seq==code).sum()),actual_missing_admissions=int(missing.sum()),actual_missing_rate=float(missing.mean())))
   frame=c[['sample_id_hash','subject_id','hadm_id']].copy();frame['condition']=key;frame['missing_rate']=rate;frame['mask']=seq;mask_rows.append(frame)
 pd.DataFrame(mask_counts).to_csv(E/'results/pressure_mask_counts.csv',index=False)
 pd.concat(mask_rows,ignore_index=True).to_parquet(E/'results/pressure_mask_assignments.parquet',index=False)
 write(E/'SOURCE_COPY_RECEIPTS.json',receipts)
 write(E/'INPUT_GATE.json',dict(status='PASS',admissions=len(c),patients=int(c.subject_id.nunique()),deaths=int(c.hospital_expire_flag.sum()),patient_overlap=overlaps,frozen_mask_sha256=sha(E/'inputs/masks.npz'),no_mask_regeneration=True,source_read_after_all_model_freeze=True,internal251_read=False,source_model_lock_sha256=sha(E/'inputs/MODEL_LOCK.json')))
 for x in receipts:
  p=Path(x['source']);check(sha(p)==x['sha256'] and p.stat().st_mtime_ns==x['mtime_ns'],'Source changed while copying')
 return c,codes

def infer_all(c,rate_codes,frozen):
 points=[];all_logs={};replays=[];pressure_replays=[];model_checks=[];pred_writer=None;y=c.hospital_expire_flag.to_numpy(dtype=np.int64)
 masks={code:np.tile(np.array([v=='1' for v in code]),(len(c),1)) for code in COMBINATIONS}
 check(len(frozen['bindings'])==50,'Binding count changed')
 try:
  for n,b in enumerate(sorted(frozen['bindings'],key=lambda b:(b['seed'],CONDITIONS.index(b['condition']))),1):
   seed=b['seed'];condition=b['condition'];seed_all(seed);ds=Features(seed);state=torch.load(R/b['checkpoint'],map_location='cpu',weights_only=False)
   cfg=b['effective_model_config'];check(cfg['seed']==seed and cfg['strategy']=='frozen','Frozen config seed/strategy mismatch')
   if b['origin']=='new':check(state['config']==cfg,'New checkpoint config differs')
   else:check(state['config']==read(R/b['source_config']),'Reused checkpoint source config differs')
   model=AblationModel(cfg,encoders=None).cuda().eval().requires_grad_(False);model.load_state_dict(state['model'],strict=True);before=digest_model(model)
   logs=_infer(model,ds,masks);check(before==digest_model(model),'Frozen model mutated in inference')
   if condition in ('reference','no_consistency'):
    with np.load(E/f'inputs/predictions/{seed}/{condition}/logits.npz',allow_pickle=False) as z:
     for code in COMBINATIONS:
      original=np.asarray(z['combination_'+code]);actual=logs[code]
      check(original.shape==(3503,) and np.isfinite(original).all(),'Historical combination logits shape/finite mismatch')
      ze=float(np.max(np.abs(actual.astype(float)-original.astype(float))));pe=float(np.max(np.abs(expit(actual.astype(float))-expit(original.astype(float)))))
      passed=ze<=REPLAY_LOGIT_ATOL and pe<=REPLAY_PROBABILITY_ATOL
      replays.append(dict(condition=condition,seed=seed,combination=code,bitwise_equal=bool(np.array_equal(actual,original)),max_logit_error=ze,max_probability_error=pe,logit_atol=REPLAY_LOGIT_ATOL,probability_atol=REPLAY_PROBABILITY_ATOL,passed=passed))
      check(passed,'Reference replay exceeds prelocked tolerance')
      logs[code]=original.copy()
   payload={'combination_'+code:z for code,z in logs.items()}
   for rate,codevec in rate_codes.items():payload[rate]=select_rate_logits(logs,codevec)
   if condition in ('reference','no_consistency'):
    with np.load(E/f'inputs/predictions/{seed}/{condition}/logits.npz',allow_pickle=False) as old:
     for rate in rate_codes:
      check(rate in old.files,'Original fixed-pressure prediction absent')
      check(old[rate].shape==(3503,) and np.isfinite(old[rate]).all(),'Historical pressure logits shape/finite mismatch')
      exact=bool(np.array_equal(payload[rate],old[rate]));err=float(np.max(np.abs(payload[rate].astype(float)-old[rate].astype(float))))
      pressure_replays.append(dict(condition=condition,seed=seed,pressure=rate,bitwise_equal=exact,max_logit_error=err))
      check(exact,'Original fixed-pressure mixed predictions differ')
   np.savez_compressed(E/f'results/{condition}_{seed}_logits.npz',**payload)
   all_logs[(condition,seed)]=payload
   for task,z in payload.items():
    p=expit(z.astype(np.float64));v=weighted_metrics(y,p,np.ones(len(y)),logits=z)[0]
    for key,expected in [('AUPRC',average_precision_score(y,p)),('AUROC',roc_auc_score(y,p)),('Brier',brier_score_loss(y,p))]:check(abs(v[METRICS.index(key)]-expected)<1e-12,'Metric definitions disagree')
    points.append(dict(model=condition,seed=seed,condition=task,**{key:float(v[METRICS.index(key)]) for key in TARGET},admissions=len(y),patients=int(c.subject_id.nunique())))
    frame=c[['sample_id_hash','subject_id','hadm_id','hospital_expire_flag']].rename(columns={'hospital_expire_flag':'label'}).copy()
    frame['model']=condition;frame['model_seed']=seed;frame['condition']=task;frame['split']='supplementary_validation'
    frame['mask']=task[-3:] if task.startswith('combination_') else rate_codes[task]
    frame['missing_rate']=float(task[5:]) if task.startswith('rate_') else float('nan')
    frame['logit']=z.astype(np.float64);frame['probability']=p;frame['checkpoint_sha256']=b['checkpoint_sha256'];frame['model_origin']=b['origin']
    table=pa.Table.from_pandas(frame,preserve_index=False)
    if pred_writer is None:pred_writer=pq.ParquetWriter(E/'results/all_predictions.parquet',table.schema,compression='zstd')
    pred_writer.write_table(table)
   model_checks.append(dict(model=condition,seed=seed,origin=b['origin'],checkpoint_sha256=b['checkpoint_sha256'],state_unchanged=True,parameters=sum(t.numel() for t in model.parameters()),epoch=state['epoch'],best_epoch=state.get('best_epoch',state['epoch']),source_config_sha256=sha(R/b['source_config']) if b.get('source_config') else None))
   del model,ds,state;torch.cuda.empty_cache();event('inference',done=n,total=50,condition=condition,seed=seed)
 finally:
  if pred_writer is not None:pred_writer.close()
 pd.DataFrame(points).to_csv(E/'results/metrics_each_seed.csv',index=False)
 pd.DataFrame(replays).to_csv(E/'results/reference_replay.csv',index=False)
 pd.DataFrame(pressure_replays).to_csv(E/'results/reference_pressure_replay.csv',index=False)
 pd.DataFrame(model_checks).to_csv(E/'results/frozen_model_checks.csv',index=False)
 check(pq.ParquetFile(E/'results/all_predictions.parquet').metadata.num_rows==3503*600,'Prediction row count incomplete')
 write(E/'INFERENCE_COMPLETE.json',dict(status='COMPLETE',frozen_models=50,seven_combination_forward_tasks=350,pressure_selection_tasks=250,prediction_rows=3503*600,reference_pressure_selection_replays=len(pressure_replays),reference_pressure_all_exact=all(x['bitwise_equal'] for x in pressure_replays),reference_replay_tasks=len(replays),reference_replay_all_bitwise=all(x['bitwise_equal'] for x in replays),training=False,mask_resampling=False,files={p.relative_to(E).as_posix():sha(p) for p in (E/'results').iterdir() if p.is_file()}))
 return pd.DataFrame(points),all_logs

def statistics(c,points,all_logs,plan):
 y=c.hospital_expire_flag.to_numpy(dtype=np.int64)
 patients,inverse,counts,weights,rejected=patient_cluster_counts(y,c.subject_id.to_numpy(),replicates=2000,seed=20260908)
 with np.load(E/'inputs/original_patient_bootstrap.npz',allow_pickle=False) as old:
  check(np.array_equal(old['patient_ids'],patients) and np.array_equal(old['admission_patient_index'],inverse) and np.array_equal(old['patient_counts'],counts),'Original patient bootstrap not exactly reproduced')
 np.savez_compressed(E/'statistics/patient_bootstrap.npz',patient_ids=patients,admission_patient_index=inverse,patient_counts=counts)
 tasks=['combination_'+c for c in COMBINATIONS]+[f'rate_{r:.1f}' for r in RATES]
 data={};boots={};seed_rows=[];summary=[];paired=[];paired_seed=[]
 for ni,model in enumerate(CONDITIONS,1):
  for task in tasks:
   pv=[];bv=[]
   for seed in SEEDS:
    z=all_logs[(model,seed)][task].astype(np.float64);p=expit(z)
    q=points[(points.model==model)&(points.seed==seed)&(points.condition==task)]
    check(len(q)==1,'Missing per-seed point')
    pv.append(q.iloc[0][list(TARGET)].to_numpy(dtype=float))
    b=np.empty((2000,len(TARGET)),dtype=np.float64)
    for start in range(0,2000,128):b[start:start+128]=weighted_metrics(y,p,weights[start:start+128],logits=z)[:,IDX]
    bv.append(b)
   data[(model,task)]=np.stack(pv);boots[(model,task)]=np.stack(bv,axis=1)
  for aggregate,codes in [('macro6_incomplete',COMBINATIONS[:-1]),('macro7_all',COMBINATIONS)]:
   data[(model,aggregate)]=np.mean([data[(model,'combination_'+code)] for code in codes],axis=0)
   boots[(model,aggregate)]=np.mean([boots[(model,'combination_'+code)] for code in codes],axis=0)
  event('bootstrap',completed_models=ni,total_models=len(CONDITIONS),replicates=2000)
 all_tasks=tasks+['macro6_incomplete','macro7_all']
 for (model,task),pv in data.items():
  mean=pv.mean(0);sd=pv.std(0,ddof=1);ci=np.quantile(boots[(model,task)].mean(1),[.025,.975],axis=0)
  for j,metric in enumerate(TARGET):
   summary.append(dict(model=model,condition=task,metric=metric,mean=float(mean[j]),sample_sd=float(sd[j]),ci_low=float(ci[0,j]),ci_high=float(ci[1,j]),seeds=5,patient_bootstrap=2000))
  for i,seed in enumerate(SEEDS):seed_rows.append(dict(model=model,condition=task,seed=seed,**{m:float(pv[i,j]) for j,m in enumerate(TARGET)}))
 for contrast in plan['comparisons']:
  left,right=contrast['left'],contrast['right'];check(left in CONDITIONS and right in CONDITIONS,'Unregistered contrast')
  for task in all_tasks:
   per_seed=data[(left,task)]-data[(right,task)];delta=per_seed.mean(0);db=boots[(left,task)].mean(1)-boots[(right,task)].mean(1);ci=np.quantile(db,[.025,.975],axis=0)
   for j,metric in enumerate(TARGET):
    paired.append(dict(comparison_id=contrast['comparison_id'],kind=contrast['kind'],left=left,right=right,condition=task,metric=metric,delta_left_minus_right=float(delta[j]),sample_sd=float(per_seed[:,j].std(ddof=1)),ci_low=float(ci[0,j]),ci_high=float(ci[1,j]),ci_crosses_zero=bool(ci[0,j]<=0<=ci[1,j]),left_better_seeds=int((per_seed[:,j]<0).sum() if metric=='Brier' else (per_seed[:,j]>0).sum()),patient_bootstrap=2000))
    for i,seed in enumerate(SEEDS):paired_seed.append(dict(comparison_id=contrast['comparison_id'],condition=task,metric=metric,seed=seed,delta_left_minus_right=float(per_seed[i,j])))
 summary=pd.DataFrame(summary);seed_frame=pd.DataFrame(seed_rows);paired=pd.DataFrame(paired)
 summary.to_csv(E/'statistics/metrics_mean_sd_patient_ci.csv',index=False)
 seed_frame.to_csv(E/'statistics/metrics_and_macros_each_seed.csv',index=False)
 paired.to_csv(E/'statistics/paired_differences.csv',index=False)
 pd.DataFrame(paired_seed).to_csv(E/'statistics/paired_differences_each_seed.csv',index=False)
 keys=list(data)
 np.savez_compressed(E/'statistics/paired_patient_bootstrap.npz',group_keys_json=np.asarray([json.dumps(k) for k in keys]),metrics=np.asarray(TARGET),seeds=np.asarray(SEEDS),points=np.stack([data[k] for k in keys]),bootstrap_per_seed=np.stack([boots[k] for k in keys]))
 receipt=dict(status='PASS',replicates=2000,seed=20260908,rejected_single_class_draws=rejected,original_patient_draws_exact=True,shared_across_all_models_seeds_combinations_rates=True,point='mean five per-seed metrics; not ensemble',macro='mean combination metrics',pressure='per-admission mixture first, whole-cohort metric second',CI='patient-cluster percentile CI conditional on five frozen fits and original fixed masks',not_equivalence=True,no_pvalues_no_posthoc_testing=True)
 write(E/'statistics/BOOTSTRAP_RECEIPT.json',receipt)
 return summary,seed_frame,paired,receipt

def figures_and_training(frozen,summary,seed_frame):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 colors=plt.get_cmap('tab10').colors
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.dpi':180})
 core=CONDITIONS[:5];sens=('reference',)+CONDITIONS[5:]
 for group,title in [(core,'core_ablations'),(sens,'sensitivity')]:
  fig,axes=plt.subplots(1,3,figsize=(15,4.2))
  for k,metric in enumerate(TARGET):
   for i,model in enumerate(group):
    q=summary[(summary.model==model)&(summary.metric==metric)].set_index('condition').loc[[f'rate_{r:.1f}' for r in RATES]]
    axes[k].plot(RATES,q['mean'],marker='o',label=model,color=colors[i]);axes[k].fill_between(RATES,q.ci_low,q.ci_high,color=colors[i],alpha=.10)
   axes[k].set(xlabel='Admissions with any missing modality',ylabel=metric);axes[k].grid(alpha=.2)
  axes[0].legend(fontsize=8);fig.suptitle(title+' — fixed original masks; patient-cluster 95% CI');fig.tight_layout();fig.savefig(E/f'figures/pressure_{title}.png');fig.savefig(E/f'figures/pressure_{title}.pdf');plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(15,4.5))
 for k,metric in enumerate(TARGET):
  for i,model in enumerate(core):
   q=summary[(summary.model==model)&(summary.metric==metric)].set_index('condition').loc[['combination_'+c for c in COMBINATIONS]]
   axes[k].errorbar(np.arange(7),q['mean'],yerr=q.sample_sd,marker='o',label=model,color=colors[i],capsize=2)
  axes[k].set(xticks=np.arange(7),xticklabels=COMBINATIONS,xlabel='CXR / ECG / Labs availability',ylabel=metric);axes[k].grid(alpha=.2)
 axes[0].legend(fontsize=8);fig.suptitle('Seven combinations — mean and sample SD across five fixed seeds');fig.tight_layout();fig.savefig(E/'figures/seven_combinations.png');fig.savefig(E/'figures/seven_combinations.pdf');plt.close(fig)
 fig,axes=plt.subplots(2,3,figsize=(15,7))
 for row,task in enumerate(('macro6_incomplete','macro7_all')):
  for col,metric in enumerate(TARGET):
   q=summary[(summary.condition==task)&(summary.metric==metric)].set_index('model').loc[list(sens)]
   axes[row,col].errorbar(np.arange(len(sens)),q['mean'],yerr=q.sample_sd,fmt='o',capsize=4)
   axes[row,col].set(xticks=np.arange(len(sens)),xticklabels=['Ref','d256','1 layer','drop .3','p111 .25','p111 .75'],ylabel=metric,title=task);axes[row,col].grid(alpha=.2)
 fig.suptitle('One-factor sensitivity — fixed settings, no best-setting selection');fig.tight_layout();fig.savefig(E/'figures/sensitivity_summary.png');fig.savefig(E/'figures/sensitivity_summary.pdf');plt.close(fig)
 history_rows=[];cost=[]
 for model in CONDITIONS:
  fig,axes=plt.subplots(1,3,figsize=(15,4.3))
  for i,b in enumerate(sorted([b for b in frozen['bindings'] if b['condition']==model],key=lambda b:b['seed'])):
   run=(R/b['checkpoint']).parent;history=read(run/'history.json');epochs=[h['epoch'] for h in history]
   record=next(x for x in pd.read_csv(E/'results/frozen_model_checks.csv').to_dict('records') if x['model']==model and int(x['seed'])==b['seed']);best=int(record['best_epoch'])
   for h in history:
    selection=h.get('selection') or {m:float(np.mean([h['validation'][c][m] for c in COMBINATIONS])) for m in ('AUPRC','Brier')}
    history_rows.append(dict(model=model,seed=b['seed'],origin=b['origin'],epoch=h['epoch'],train_loss=h['train_loss'],train_bce=h.get('train_bce',float('nan')),consistency=h.get('consistency',0.),validation_macro7_AUPRC=selection['AUPRC'],validation_macro7_Brier=selection['Brier'],seconds=h.get('seconds',float('nan'))))
   q=pd.DataFrame([x for x in history_rows if x['model']==model and x['seed']==b['seed']])
   for ax,key in zip(axes,['train_loss','validation_macro7_AUPRC','validation_macro7_Brier']):
    ax.plot(q.epoch,q[key],label=b['seed_label']);v=q[q.epoch==best]
    if len(v):ax.scatter(v.epoch,v[key],s=18)
    ax.set(xlabel='Epoch',ylabel=key);ax.grid(alpha=.2)
   cost.append(dict(model=model,seed=b['seed'],origin=b['origin'],epochs=len(history),best_epoch=best,epoch_seconds_sum=float(q.seconds.sum()) if q.seconds.notna().all() else None,checkpoint_sha256=b['checkpoint_sha256']))
  axes[0].legend(fontsize=8);fig.suptitle(model+' — historical reused or newly fitted records explicitly labeled in CSV');fig.tight_layout();fig.savefig(E/f'figures/training_{model}.png');plt.close(fig)
 pd.DataFrame(history_rows).to_csv(E/'results/training_curves_each_seed.csv',index=False)
 pd.DataFrame(cost).to_csv(E/'results/training_cost_each_seed.csv',index=False)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args();check(args.run,'Explicit --run required')
 frozen,plan=freeze_gate();install_guard(False)
 try:
  c,rate_codes=prepare(frozen,plan);install_guard(True)
  check(torch.cuda.is_available(),'CUDA evaluation required to reproduce registered computation')
  points,all_logs=infer_all(c,rate_codes,frozen)
  with threadpool_limits(limits=1):summary,seed_frame,paired,receipt=statistics(c,points,all_logs,plan)
  figures_and_training(frozen,summary,seed_frame)
  verify_lock()
  for b in frozen['bindings']:check(sha(R/b['checkpoint'])==b['checkpoint_sha256'],'Checkpoint changed during evaluation')
  files={p.relative_to(R).as_posix():sha(p) for p in E.rglob('*') if p.is_file()}
  write(E/'EVALUATION_COMPLETE.json',dict(status='COMPLETE',completed=datetime.datetime.now().astimezone().isoformat(),admissions=3503,patients=3295,conditions=10,seeds=5,clinical_training_runs=0,inference_tasks=350,pressure_selection_tasks=250,prediction_rows=3503*600,statistical_receipt=receipt,model_lock_sha256=sha(R/'configs/ALL_MODELS_FROZEN.json'),files=files))
  event('COMPLETE',conditions=10,seeds=5,inference=350,pressure=250)
 except Exception as exc:
  if E.exists() and not (E/'FAILED_STOP.json').exists():write(E/'FAILED_STOP.json',dict(status='FAILED_STOP',error=repr(exc),traceback=traceback.format_exc()))
  raise
if __name__=='__main__':main()
