"""Post-freeze S05 supplementary inference only. Never opens internal 251 test assets."""
import json,time,hashlib
from pathlib import Path
import model_bridge as b
from baseline_loaders import load_w2
from weighted_w2_common import BASE,save_json,verify_lock
import numpy as np,pandas as pd,torch
from scipy.special import expit
SUP=b.MAIN/'supplementary_validation_cxr_early_v1';OUT=BASE/'evaluation';PLAN=BASE/'config/S05_EVALUATION_LOCK.json'

def gate():
 verify_lock(require_gate=True)
 p=BASE/'W2_ALL5_FROZEN.json';b.check(p.is_file() and b.sha(p)==p.with_suffix('.sha256').read_text().split()[0],'Five W2 checkpoints must be frozen before evaluation')
 plan=b.read(PLAN);b.check(b.sha(PLAN)==PLAN.with_suffix('.sha256').read_text().split()[0],'S05 evaluation plan changed')
 for x in plan['code_files']:b.check(b.sha(x['path'])==x['sha256'],'Evaluation code changed')
 for x in plan['source_identity_files']:b.check(b.sha(x['path'])==x['sha256'],'Evaluation source changed')
 return plan

def original_logs(seed,method,registered_method):
 folder=SUP/f'predictions/{seed}/{method}';manifest=b.read(folder/'manifest.json');p=folder/'logits.npz'
 b.check(b.sha(p)==manifest['file_sha256'],'Original prediction file changed')
 binding=b.binding(registered_method,seed)
 b.check(set(manifest['bindings'].values())=={binding['checkpoint_sha256']},'Original predictions/checkpoint identity mismatch')
 b.check(manifest['model_lock_sha256']==b.sha(SUP/'MODEL_LOCK.json'),'Original prediction model lock differs')
 with np.load(p,allow_pickle=False) as z:logs={c:np.array(z['combination_'+c],copy=True) for c in b.COMBINATIONS}
 return logs,{'original_path':str(p),'original_sha256':b.sha(p),'checkpoint_sha256':binding['checkpoint_sha256']}

def predict(model,features):
 logs={c:np.full(len(features['cxr']),np.nan,dtype=np.float32) for c in b.COMBINATIONS};ws={c:np.zeros((len(features['cxr']),3),dtype=np.float32) for c in b.COMBINATIONS}
 with torch.inference_mode():
  for start in range(0,len(features['cxr']),16):
   f={m:torch.from_numpy(np.array(a[start:start+16],copy=True)).cuda() for m,a in features.items()};n=len(f['cxr'])
   for code in b.COMBINATIONS:
    mask=torch.tensor([[v=='1' for v in code]],dtype=torch.bool,device='cuda').expand(n,-1)
    logits=model(f,mask);b.check(logits.shape==(n,) and torch.isfinite(logits).all(),'Invalid weighted inference output')
    w=model.last_weights;b.check(torch.isfinite(w).all() and (w>=0).all() and torch.all(w[~mask]==0),'Invalid missing weights')
    b.check(torch.allclose(w.sum(1),torch.ones(n,device='cuda'),atol=1e-6,rtol=0),'Available weights not normalized')
    if code.count('1')==1:b.check(torch.all(w[mask]==1),'Single modality weight not exactly1')
    logs[code][start:start+n]=logits.cpu().numpy();ws[code][start:start+n]=w.cpu().numpy()
 return logs,ws

def synthetic_missing_checks(model,features):
 checks=[]
 f={m:torch.from_numpy(np.array(a[:16],copy=True)).cuda() for m,a in features.items()}
 with torch.inference_mode():
  for code in b.COMBINATIONS:
   mask=torch.tensor([[c=='1' for c in code]],dtype=torch.bool,device='cuda').expand(16,-1);z=model(f,mask);weights=model.last_weights.clone()
   altered={m:f[m] if code[i]=='1' else torch.full_like(f[m],float('nan')) for i,m in enumerate(b.MODALITIES)}
   z2=model(altered,mask);error=(z-z2).abs().max().item();b.check(error==0,'Masked input changed result')
   checks.append({'code':code,'masked_feature_NaN_invariance_max_abs_logit_error':error,'available_weight_sum_max_abs_error':float((weights.sum(1)-1).abs().max()),'single_weight_exact_one':bool(torch.all(weights[mask]==1)) if code.count('1')==1 else None})
 return checks

def save_table(c,model_id,seed,logs,weights=None):
 frames=[]
 for code,z in logs.items():
  b.check(z.shape==(len(c),) and np.isfinite(z).all(),'Coverage/nonfinite prediction')
  f=c[['subject_id','hadm_id','sample_id_hash','hospital_expire_flag']].rename(columns={'hospital_expire_flag':'label'}).copy();f['modality_mask']=code;f['seed']=seed;f['model_id']=model_id;f['logit']=z;f['probability']=expit(z.astype(np.float64))
  if weights is not None:
   for i,m in enumerate(b.MODALITIES):f['weight_'+m]=weights[code][:,i]
  frames.append(f)
 result=pd.concat(frames,ignore_index=True);b.check(len(result)==3503*7 and not result.duplicated(['sample_id_hash','modality_mask']).any(),'Prediction pairing invalid')
 folder=OUT/f'predictions/{model_id}';folder.mkdir(parents=True,exist_ok=True);dest=folder/f'{seed}.parquet';b.check(not dest.exists(),'Do not overwrite prior valid prediction');result.to_parquet(dest,index=False)
 record={'model_id':model_id,'seed':seed,'path':str(dest),'sha256':b.sha(dest),'rows':len(result)}
 save_json(dest.with_suffix('.json'),dict(record,prediction_sha256=record['sha256'],W2_frozen_lock_sha256=b.sha(BASE/'W2_ALL5_FROZEN.json'),evaluation_plan_sha256=b.sha(PLAN)))
 return record

def main():
 gate();b.check(not (OUT/'INFERENCE_COMPLETE.json').exists(),'S05 inference already complete');OUT.mkdir(parents=True,exist_ok=True)
 started=time.monotonic();lock=b.read(SUP/'DATA_LOCK.json');cp=SUP/'data/cohort.parquet';b.check(b.sha(cp)==lock['data_files']['data/cohort.parquet'],'Supplementary cohort changed')
 c=pd.read_parquet(cp);b.check(len(c)==3503 and c.subject_id.nunique()==3295 and int(c.hospital_expire_flag.sum())==207,'Original supplementary composition changed')
 files=[];checks=[];provenance=[]
 for seed in b.SEEDS:
  features={}
  for m in b.MODALITIES:
   folder=SUP/f'features/{seed}';manifest=b.read(folder/f'{m}_manifest.json');p=folder/f'{m}.npy'
   b.check(b.sha(p)==manifest['files'][p.name] and manifest['model_lock_sha256']==b.sha(SUP/'MODEL_LOCK.json'),'Frozen supplementary feature changed')
   features[m]=np.load(p,mmap_mode='r',allow_pickle=False);b.check(features[m].shape==(3503,b.DIMS[m]),'Feature shape invalid')
  reused={}
  for method,old,registered in [('w0','zerofill_weighted','w0'),('proposed','proposed','proposed'),('proposed_no_consistency','proposed_no_consistency','without_consistency')]:
   logs,source=original_logs(seed,old,registered);files.append(save_table(c,method,seed,logs));reused[method]=logs;provenance.append({'seed':seed,'model_id':method,**source})
  for method in ('w1','w2'):
   model,bind=b.load_fusion('w1',seed) if method=='w1' else load_w2(seed);digest=b.frozen_digest(model)
   tests=synthetic_missing_checks(model,features);logs,weights=predict(model,features);b.check(digest==b.frozen_digest(model),'Frozen model changed during inference')
   if method=='w1':
    old=reused['w0']['111'];prob_err=float(np.max(np.abs(expit(old.astype(float))-expit(logs['111'].astype(float)))));logit_err=float(np.max(np.abs(old.astype(float)-logs['111'].astype(float))))
    b.check(prob_err<=1e-6 and logit_err<=1e-5,'W1 complete input differs from original W0')
    tests.append({'code':'111','W1_vs_saved_W0_max_abs_probability_error':prob_err,'W1_vs_saved_W0_max_abs_logit_error':logit_err,'probability_atol':1e-6,'logit_atol':1e-5})
   files.append(save_table(c,method,seed,logs,weights));checks.append({'seed':seed,'model_id':method,'state_digest_unchanged':True,'checks':tests});provenance.append({'seed':seed,'model_id':method,'binding':bind});del model;torch.cuda.empty_cache()
  print(json.dumps({'S05_inference_seed_complete':seed}),flush=True)
 save_json(OUT/'deterministic_checks.json',checks);save_json(OUT/'prediction_provenance.json',provenance)
 result={'status':'COMPLETE','files':files,'W2_frozen_lock_sha256':b.sha(BASE/'W2_ALL5_FROZEN.json'),'evaluation_plan_sha256':b.sha(PLAN),'source_data_lock_sha256':b.sha(SUP/'DATA_LOCK.json'),'cohort_path':str(cp),'cohort_sha256':b.sha(cp),'patients':3295,'admissions':3503,'deaths':207,'methods':['w0','w1','w2','proposed','proposed_no_consistency'],'seeds':list(b.SEEDS),'combinations':list(b.COMBINATIONS),'no_internal251_access':True,'no_model_update':True,'elapsed_seconds':time.monotonic()-started}
 save_json(OUT/'INFERENCE_COMPLETE.json',result,exclusive=True)
if __name__=='__main__':main()