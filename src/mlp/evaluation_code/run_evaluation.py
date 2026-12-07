"""Post-five-fit-lock-only supplementary3503 evaluation; never trains/selects."""
from pathlib import Path
import os,sys,json,shutil,datetime,hashlib,argparse,traceback
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[2];E=R/'p105_mlp/evaluation';S=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'] + '/supplementary_validation_cxr_early_v1')
sys.path.insert(0,str(R/'src'))
from runtime import seed_all,verify_lock,sha,read,SEEDS,MODALITIES,COMBINATIONS
import numpy as np,pandas as pd,torch
from scipy.special import expit
from sklearn.metrics import average_precision_score,brier_score_loss
from threadpoolctl import threadpool_limits
from torch.utils.data import Dataset
from shared_mask_mlp import SharedMaskedModel
from masked_transformer import CompleteModel as ReferenceModel
from encoders import sources_for,DIMS
from formal_eval_core import weighted_metrics,patient_cluster_counts,METRICS,_infer
TARGET=('AUPRC','Brier');IDX=[METRICS.index(m) for m in TARGET]
REPLAY_LOGIT_ATOL=1e-5;REPLAY_PROBABILITY_ATOL=1e-6

def check(ok,msg):
 if not ok:raise RuntimeError(msg)
def write(path,value):
 p=Path(path);check(p.resolve().is_relative_to(R),'Output escaped independent root');p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def event(stage,**kw):print(json.dumps(dict(stage=stage,**kw),ensure_ascii=False,allow_nan=False),flush=True)
def freeze_gate():
 p=R/'p105_mlp/MODELS_FROZEN.json';h=R/'p105_mlp/MODELS_FROZEN.sha256'
 check(p.exists() and h.exists(),'All five model freeze and SHA required BEFORE any supplementary read')
 check(sha(p)==h.read_text().strip(),'Model freeze hash changed')
 f=read(p);check(f['status']=='ALL_FIVE_MLP_MODELS_FROZEN_EVALUATION_SEALED','Wrong model freeze status');check(f['new_training_runs']==5 and len(f['runs'])==5,'Five fits not complete')
 check(sorted(v['seed'] for v in f['runs'])==SEEDS,'Model seeds changed');verify_lock()
 for v in f['runs']:
  check(sha(R/v['best_checkpoint'])==v['checkpoint_sha256'],'Frozen checkpoint changed')
  run=R/v['run_relpath'];check(sha(run/'config.yaml')==v['config_sha256'] and sha(run/'run_manifest.json')==v['manifest_sha256'],'Run config/manifest changed')
 return f

def install_guard(sealed):
 root=R.resolve();source=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT']).resolve();env=source/'.venv';desk=Path(__import__('os').environ['TOPIC1_WORK_ROOT']).resolve()
 def hook(event,args):
  if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
   p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] or 0
   wr=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
   if wr and not p.is_relative_to(root):raise PermissionError('Write outside independent experiment')
   if not wr:
    if p.is_relative_to(desk) and not p.is_relative_to(root):raise PermissionError('Other independent experiments or paper sealed')
    if p.is_relative_to(source) and not p.is_relative_to(env) and (sealed or not p.is_relative_to(S)):
     raise PermissionError('Unregistered source or internal test sealed')
  elif event in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.utime'):
   if isinstance(args[0],(str,bytes,os.PathLike)) and not Path(os.fsdecode(args[0])).resolve().is_relative_to(root):raise PermissionError('Mutation outside independent experiment')
  elif event in ('os.rename','os.link','os.symlink'):
   for a in args[:2]:
    if isinstance(a,(str,bytes,os.PathLike)) and not Path(os.fsdecode(a)).resolve().is_relative_to(root):raise PermissionError('Move outside independent experiment')
 sys.addaudithook(hook)

class Features(Dataset):
 def __init__(self,seed):
  self.a={m:np.load(E/f'inputs/features/{seed}/{m}.npy',mmap_mode='r') for m in MODALITIES}
  check(all(a.shape==(3503,DIMS[m]) and a.dtype==np.float32 and np.isfinite(a).all() for m,a in self.a.items()),'Feature identity/shape invalid')
 def __len__(self):return 3503
 def __getitem__(self,i):return dict(row=i,**{m:torch.from_numpy(np.array(a[i],copy=True)) for m,a in self.a.items()})

def digest_model(model):
 h=hashlib.sha256()
 for n,t in sorted(model.state_dict().items()):h.update(n.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

def prepare(frozen):
 check(not E.exists(),'Evaluation output exists; preserve and review before new version')
 E.mkdir(parents=True);(E/'inputs').mkdir();(E/'results').mkdir();(E/'statistics').mkdir()
 write(E/'EVALUATION_PLAN_LOCK.json',dict(status='LOCKED_BEFORE_SUPPLEMENTARY_READ',created=datetime.datetime.now().astimezone().isoformat(),models_frozen_sha256=sha(R/'p105_mlp/MODELS_FROZEN.json'),training_config_sha256=sha(R/'configs/P105_CONFIGS.json'),code={p.name:sha(p) for p in Path(__file__).parent.glob('*') if p.is_file()},supplementary_admissions=3503,patients=3295,seeds=SEEDS,combinations=COMBINATIONS,new_training_runs=0,metrics=TARGET,bootstrap_replicates=2000,bootstrap_seed=20260908,paired_delta='MLP minus U12 lambda0',aggregates=['111','macro6_incomplete','macro7_all'],threshold=.5,replay_logit_atol=REPLAY_LOGIT_ATOL,replay_probability_atol=REPLAY_PROBABILITY_ATOL,no_model_selection=True,internal_test_read=False))
 receipts=[]
 def cp(source,rel,expected=None):
  dest=E/'inputs'/rel;before=source.stat();h=sha(source)
  if expected is not None:check(h==expected,'Source SHA mismatch '+str(source))
  dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest);check(sha(dest)==h,'Copy mismatch')
  after=source.stat();check((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Source changed during copy')
  receipts.append(dict(source=str(source),path=dest.relative_to(R).as_posix(),sha256=h,bytes=before.st_size,mtime_ns=before.st_mtime_ns));return dest
 dl=read(cp(S/'DATA_LOCK.json','DATA_LOCK.json'));ml=read(cp(S/'MODEL_LOCK.json','MODEL_LOCK.json'))
 dlf={k.replace('\\','/'):v for k,v in dl['data_files'].items()}
 cp(S/'data/cohort.parquet','cohort.parquet',dlf['data/cohort.parquet'])
 cp(S/'results/metrics_each_seed.csv','original_metrics_each_seed.csv')
 cp(S/'results/patient_bootstrap.npz','original_patient_bootstrap.npz')
 bindings=[]
 for run in frozen['runs']:
  seed=run['seed'];label=run['seed_label'];source=sources_for('C2',seed)
  binding=ml['bindings'][f'proposed_no_consistency_{label}']
  ref=R/f'inputs/u12_no_consistency/{label}/best.ckpt'
  check(sha(ref)==binding['sha256'],'No-consistency checkpoint not same formal supplementary model')
  for m in MODALITIES:
   registered=ml['sources'][str(seed)][m]
   check(source[m]['checkpoint_sha256']==registered['checkpoint_sha256'] and source[m]['actual_config']==registered['actual_config'],'Source encoder version mismatch')
   fm=read(cp(S/f'features/{seed}/{m}_manifest.json',f'features/{seed}/{m}_manifest.json'))
   check(fm['status']=='COMPLETE' and fm['rows']==3503 and fm['model_lock_sha256']==sha(E/'inputs/MODEL_LOCK.json') and fm['source_checkpoint_sha256']==registered['checkpoint_sha256'],'Feature manifest mismatch')
   cp(S/f'features/{seed}/{m}.npy',f'features/{seed}/{m}.npy',fm['files'][f'{m}.npy'])
  pm=read(cp(S/f'predictions/{seed}/proposed_no_consistency/manifest.json',f'predictions/{seed}/manifest.json'))
  check(pm['status']=='COMPLETE' and pm['method']=='proposed_no_consistency' and pm['seed']==seed and pm['model_lock_sha256']==sha(E/'inputs/MODEL_LOCK.json'),'Reference prediction identity mismatch')
  check(pm['bindings']=={c:binding['sha256'] for c in COMBINATIONS},'Reference combination checkpoint mismatch')
  cp(S/f'predictions/{seed}/proposed_no_consistency/logits.npz',f'predictions/{seed}/logits.npz',pm['file_sha256'])
  bindings.append(dict(seed=seed,seed_label=label,mlp_checkpoint=run['best_checkpoint'],mlp_sha256=run['checkpoint_sha256'],reference_checkpoint=ref.relative_to(R).as_posix(),reference_sha256=binding['sha256'],reference_config=binding['config'],source_encoders={m:source[m]['checkpoint_sha256'] for m in MODALITIES}))
 c=pd.read_parquet(E/'inputs/cohort.parquet');check(len(c)==3503 and c.subject_id.nunique()==3295 and c.hadm_id.is_unique and c.sample_id_hash.is_unique,'Wrong supplementary cohort')
 check(np.isin(c.hospital_expire_flag,[0,1]).all() and c.hospital_expire_flag.sum()==207,'Invalid cohort labels')
 overlaps={}
 for split in ['train','validation']:
  d=pd.read_parquet(R/f'inputs/data/{split}/cohort.parquet');overlaps[split]=len(set(c.subject_id)&set(d.subject_id));check(overlaps[split]==0,'Supplementary patient overlap with '+split)
 write(E/'SOURCE_COPY_RECEIPTS.json',receipts)
 write(E/'INPUT_GATE.json',dict(status='PASS',admissions=len(c),patients=c.subject_id.nunique(),deaths=int(c.hospital_expire_flag.sum()),patient_overlap=overlaps,bindings=bindings,source_read_after_model_freeze=True,internal251_test_read=False,source_model_lock_sha256=sha(E/'inputs/MODEL_LOCK.json')))
 # Recheck source immutability before sealing source reads for inference/statistics.
 for x in receipts:
  p=Path(x['source']);check(sha(p)==x['sha256'] and p.stat().st_mtime_ns==x['mtime_ns'],'Source changed while preparing')
 return c,bindings

def infer_and_score(c,bindings):
 frames=[];logs_all={};replays=[];y=c.hospital_expire_flag.to_numpy(dtype=np.int64)
 masks={code:np.tile(np.array([v=='1' for v in code]),(len(c),1)) for code in COMBINATIONS}
 np.savez_compressed(E/'results/evaluation_masks_7comb.npz',sample_id_hash=c.sample_id_hash.to_numpy(dtype=str),**masks)
 reference_values=pd.read_csv(E/'inputs/original_metrics_each_seed.csv')
 for bind in bindings:
  seed=bind['seed'];seed_all(seed);ds=Features(seed)
  for method,key,constructor in [('shared_mask_mlp','mlp_checkpoint',SharedMaskedModel),('proposed_no_consistency','reference_checkpoint',ReferenceModel)]:
   ckpt=R/bind[key];state=torch.load(ckpt,map_location='cpu',weights_only=False)
   cfg=state['config']
   if method=='proposed_no_consistency':check(cfg==bind['reference_config'],'Reference checkpoint config differs')
   else:check(cfg['seed']==seed and cfg['lambda_cons']==0 and cfg['teacher_source'] is None,'MLP config differs')
   model=constructor(cfg,encoders=None).cuda().eval().requires_grad_(False);model.load_state_dict(state['model'],strict=True);before=digest_model(model)
   logs=_infer(model,ds,masks);check(before==digest_model(model),'Frozen parameters changed during evaluation')
   if method=='proposed_no_consistency':
    with np.load(E/f'inputs/predictions/{seed}/logits.npz',allow_pickle=False) as z:
     for code in COMBINATIONS:
      original=np.asarray(z['combination_'+code]);actual=logs[code]
      ze=float(np.max(np.abs(actual.astype(float)-original.astype(float))));pe=float(np.max(np.abs(expit(actual.astype(float))-expit(original.astype(float)))))
      replays.append(dict(seed=seed,combination=code,bitwise_equal=bool(np.array_equal(actual,original)),max_logit_error=ze,max_probability_error=pe,logit_atol=REPLAY_LOGIT_ATOL,probability_atol=REPLAY_PROBABILITY_ATOL,passed=ze<=REPLAY_LOGIT_ATOL and pe<=REPLAY_PROBABILITY_ATOL))
      check(ze<=REPLAY_LOGIT_ATOL and pe<=REPLAY_PROBABILITY_ATOL,'Reference replay outside prespecified numeric tolerance')
      logs[code]=original.copy() # Registered historical probabilities remain the reference.
   logs_all[(method,seed)]=logs
   np.savez_compressed(E/f'results/{method}_{seed}_logits.npz',**{'combination_'+c:v for c,v in logs.items()})
   for code,z in logs.items():
    p=expit(z.astype(np.float64));v=weighted_metrics(y,p,np.ones(len(y)),logits=z)[0]
    check(abs(v[METRICS.index('AUPRC')]-average_precision_score(y,p))<1e-12 and abs(v[METRICS.index('Brier')]-brier_score_loss(y,p))<1e-12,'Metric definition disagreement')
    if method=='proposed_no_consistency':
     old=reference_values[(reference_values.method==method)&(reference_values.seed==seed)&(reference_values.condition=='combination_'+code)];check(len(old)==1,'Missing original reference metric')
     check(all(abs(v[METRICS.index(m)]-float(old.iloc[0][m]))<1e-10 for m in TARGET),'Reference point metric changed')
    frame=c[['sample_id_hash','subject_id','hadm_id','hospital_expire_flag']].rename(columns={'hospital_expire_flag':'label'}).copy();frame['method']=method;frame['model_seed']=seed;frame['combination']=code;frame['logit']=z;frame['probability']=p;frame['checkpoint_sha256']=bind['mlp_sha256' if method=='shared_mask_mlp' else 'reference_sha256'];frame['cohort']='supplementary3503'
    for i,m in enumerate(MODALITIES):frame['available_'+m]=masks[code][:,i]
    frames.append(frame)
   del model,state;torch.cuda.empty_cache()
   event('frozen_inference_complete',method=method,seed=seed,combinations=7)
 allpred=pd.concat(frames,ignore_index=True);check(len(allpred)==245210,'Prediction count incomplete');check(not allpred.duplicated(['method','model_seed','combination','hadm_id']).any(),'Duplicate prediction identity')
 allpred.to_parquet(E/'results/all_predictions.parquet',index=False);pd.DataFrame(replays).to_csv(E/'results/reference_replay.csv',index=False)
 return logs_all

def statistics(c,logs_all):
 y=c.hospital_expire_flag.to_numpy(dtype=int);pid,inv,counts,w,rejected=patient_cluster_counts(y,c.subject_id.to_numpy(),replicates=2000,seed=20260908)
 with np.load(E/'inputs/original_patient_bootstrap.npz',allow_pickle=False) as z:
  check(np.array_equal(pid,z['patient_ids']) and np.array_equal(inv,z['admission_patient_index']) and np.array_equal(counts,z['patient_counts']),'Original patient bootstrap not reproduced')
 methods=['shared_mask_mlp','proposed_no_consistency'];conditions=list(COMBINATIONS)+['macro6_incomplete','macro7_all']
 points=np.zeros((2,5,9,2));draws=np.zeros((2,5,9,2000,2));seedrows=[]
 for mi,method in enumerate(methods):
  for si,seed in enumerate(SEEDS):
   for ci,code in enumerate(COMBINATIONS):
    z=logs_all[(method,seed)][code];p=expit(z.astype(float));points[mi,si,ci]=weighted_metrics(y,p,np.ones(len(y)),logits=z)[0,IDX]
    for a in range(0,2000,128):draws[mi,si,ci,a:a+128]=weighted_metrics(y,p,w[a:a+128],logits=z)[:,IDX]
   points[mi,si,7]=points[mi,si,:6].mean(0);points[mi,si,8]=points[mi,si,:7].mean(0)
   draws[mi,si,7]=draws[mi,si,:6].mean(0);draws[mi,si,8]=draws[mi,si,:7].mean(0)
   for ci,condition in enumerate(conditions):seedrows.append(dict(method=method,seed=seed,condition=condition,**dict(zip(TARGET,points[mi,si,ci]))))
   event('bootstrap_model_seed_complete',method=method,seed=seed,patient_draws=2000)
 pd.DataFrame(seedrows).to_csv(E/'results/metrics_each_seed.csv',index=False)
 summary=[];paired=[];seeddeltas=[]
 for ci,condition in enumerate(conditions):
  for ki,metric in enumerate(TARGET):
   for mi,method in enumerate(methods):
    a=points[mi,:,ci,ki];b=draws[mi,:,ci,:,ki].mean(0);lo,hi=np.quantile(b,[.025,.975])
    summary.append(dict(method=method,condition=condition,metric=metric,mean=float(a.mean()),sample_sd=float(a.std(ddof=1)),ci_low=float(lo),ci_high=float(hi),model_seeds=5,patient_bootstrap=2000))
   delta=points[0,:,ci,ki]-points[1,:,ci,ki];b=(draws[0,:,ci,:,ki]-draws[1,:,ci,:,ki]).mean(0);lo,hi=np.quantile(b,[.025,.975])
   paired.append(dict(condition=condition,metric=metric,delta_mlp_minus_u12_zero=float(delta.mean()),delta_sample_sd=float(delta.std(ddof=1)),ci_low=float(lo),ci_high=float(hi),ci_crosses_zero=bool(lo<=0<=hi),mlp_better_seeds=int((delta>0).sum() if metric=='AUPRC' else (delta<0).sum()),patient_bootstrap=2000))
   for si,seed in enumerate(SEEDS):seeddeltas.append(dict(seed=seed,condition=condition,metric=metric,delta_mlp_minus_u12_zero=float(delta[si])))
 pd.DataFrame(summary).to_csv(E/'statistics/metrics_mean_sd_patient_ci.csv',index=False)
 pd.DataFrame(paired).to_csv(E/'statistics/paired_differences.csv',index=False)
 pd.DataFrame(seeddeltas).to_csv(E/'statistics/paired_differences_each_seed.csv',index=False)
 np.savez_compressed(E/'statistics/paired_patient_bootstrap.npz',patient_ids=pid,admission_patient_index=inv,patient_counts=counts,methods=np.array(methods),seeds=np.array(SEEDS),conditions=np.array(conditions),metrics=np.array(TARGET),points=points,draws=draws)
 return dict(status='PASS',replicates=2000,seed=20260908,rejected_single_class_draws=int(rejected),original_cluster_draws_exact=True,paired_patient_draws_shared_across_methods_seeds_combinations=True,macro_rule='mean of combination metrics, not pooled predictions',five_seed_rule='mean of per-seed metrics, not probability ensemble',CI='percentile patient-cluster CI conditional on five frozen seeds; not proof of equivalence')

def main():
 frozen=freeze_gate();install_guard(False);c,bindings=prepare(frozen);install_guard(True)
 logs=infer_and_score(c,bindings)
 with threadpool_limits(limits=1):receipt=statistics(c,logs)
 freeze_gate();write(E/'statistics/BOOTSTRAP_RECEIPT.json',receipt)
 files={p.relative_to(R).as_posix():sha(p) for p in E.rglob('*') if p.is_file()}
 write(E/'EVALUATION_COMPLETE.json',dict(status='COMPLETE',completed=datetime.datetime.now().astimezone().isoformat(),admissions=3503,patients=3295,model_seeds=5,combinations=7,new_mlp_inference_tasks=35,reference_replay_tasks=35,new_training_in_evaluation=0,reference_training_runs=0,rows=245210,models_frozen_sha256=sha(R/'p105_mlp/MODELS_FROZEN.json'),files=files,statistical_receipt=receipt))
 event('EVALUATION_COMPLETE',rows=245210,comparison_tasks=35)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true',required=True);parser.parse_args()
 try:main()
 except Exception as exc:
  if E.exists():write(E/f'FAILURE_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.json',dict(error=repr(exc),traceback=traceback.format_exc()))
  raise
