"""Frozen source encoding and five-seed actual-mask prediction; no training."""
from pathlib import Path
import json,time,zipfile,threading
from concurrent.futures import ThreadPoolExecutor
import model_bridge as b
from raw_preprocess_bridge import CXRPreprocessor,ECGPreprocessor,source_manifest
import numpy as np,pandas as pd,torch
from scipy.special import expit
R=Path(__file__).resolve().parents[1]
def dump(path,obj):
 with Path(path).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False,default=str)
def emit(event,**kw):
 item=dict(event=event,**kw);print(json.dumps(item,ensure_ascii=False),flush=True)
 with (R/'logs/encoding_inference.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(item,ensure_ascii=False)+'\n')
def main():
 started=time.perf_counter();assert not (R/'predictions/INFERENCE_COMPLETE.json').exists()
 lock=b.read(R/'inventory/INPUT_COHORT_LOCK.json')
 for relative,h in lock['files'].items():assert b.sha(R/relative)==h,relative
 c=pd.read_parquet(R/'data/cohort_expanded.parquet').sort_values('row_id').reset_index(drop=True)
 assert np.array_equal(c.row_id,np.arange(len(c))) and c.hadm_id.is_unique
 plan=dict(status='FROZEN_BEFORE_ENCODER_AND_MODEL_INFERENCE',input_lock_sha256=b.sha(R/'inventory/INPUT_COHORT_LOCK.json'),script_sha256=b.sha(__file__),bridge_sha256=b.sha(b.__file__),seeds=b.SEEDS,source_encoders={str(seed):b.sources_for('C2',seed) for seed in b.SEEDS},fusion_bindings={str(seed):b.binding('our',seed) for seed in b.SEEDS},precision='FP32',batch16=True,models_frozen=True,training_steps=0,teacher_calls=0,actual_mask_only=True,output_for_000=False,read_internal251=False,preprocessing=source_manifest())
 dump(R/'config/INFERENCE_PLAN_LOCK.json',plan)
 b.seed_all(b.SEEDS[0]); feature_receipts={};check_rows=[]
 for modality in b.MODALITIES:
  position=np.flatnonzero(c[modality+'_available'].to_numpy(bool));maps={};models={};states={}
  for seed in b.SEEDS:
   folder=R/'features'/str(seed);folder.mkdir(exist_ok=True)
   path=folder/(modality+'.npy');assert not path.exists()
   maps[seed]=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(c),b.DIMS[modality]));maps[seed][:]=0
   models[seed],_=b.load_encoder(modality,seed);states[seed]=b.frozen_digest(models[seed])
  if modality=='cxr':
   transform=CXRPreprocessor();local=threading.local()
   def load_cxr(i):
    row=c.iloc[int(i)]
    if not hasattr(local,'archives'):local.archives={}
    if row.archive_path not in local.archives:local.archives[row.archive_path]=zipfile.ZipFile(row.archive_path)
    payload=local.archives[row.archive_path].read(row.archive_member)
    return transform.read_jpg(payload)[0]
   pool=ThreadPoolExecutor(max_workers=4)
  elif modality=='ecg':
   candidates=[R/'data/ecg_selected_5000.npy',R/'data/ecg_normalized.npy',R/'data/ecg_selected_normalized.npy']
   cache=next((p for p in candidates if p.exists()),None)
   if cache is not None:
    raw=np.load(cache,mmap_mode='r',allow_pickle=False)
    assert raw.shape[1:]==(12,5000)
    assert c.loc[position,'normalized_ecg_row'].notna().all()
   else:
    transform=ECGPreprocessor()
  else:raw=np.load(R/'data/labs_features.npy',mmap_mode='r',allow_pickle=False)
  stage=time.perf_counter()
  with torch.inference_mode():
   for start in range(0,len(position),16):
    index=position[start:start+16]
    if modality=='cxr':arr=np.stack(list(pool.map(load_cxr,index)))
    elif modality=='ecg':
     if cache is not None:arr=np.array(raw[c.loc[index,'normalized_ecg_row'].astype(int).to_numpy()],copy=True)
     else:
      arrays=[]
      for i in index:
       row=c.iloc[i];value,audit=transform.read(row.local_record_path,subject_id=row.subject_id,study_id=row.ecg_study_id,ecg_time=row.ecg_time)
       assert value is not None;arrays.append(value)
      arr=np.stack(arrays)
    else:arr=np.array(raw[index],copy=True)
    assert arr.dtype==np.float32 and np.isfinite(arr).all()
    inp=torch.from_numpy(np.ascontiguousarray(arr)).cuda()
    for seed in b.SEEDS:
     out=models[seed](inp);assert out.shape==(len(index),b.DIMS[modality]) and torch.isfinite(out).all()
     maps[seed][index]=out.cpu().numpy()
    if start%1600==0:emit('encode_progress',modality=modality,rows=start+len(index),total=len(position),seconds=time.perf_counter()-stage)
  if modality=='cxr':pool.shutdown()
  else:
   if 'raw' in locals():del raw
  for seed in b.SEEDS:
   assert b.frozen_digest(models[seed])==states[seed],('source_encoder_changed',modality,seed)
   maps[seed].flush();del maps[seed]
   path=R/'features'/str(seed)/(modality+'.npy');feature_receipts[str(path.relative_to(R))]=b.sha(path)
   check_rows.append(dict(seed=seed,modality=modality,encoded=len(position),parameter_and_buffer_unchanged=True))
  del models;torch.cuda.empty_cache();emit('encode_complete',modality=modality,rows=len(position),seconds=time.perf_counter()-stage)
 dump(R/'features/FEATURES_COMPLETE.json',dict(status='COMPLETE',files=feature_receipts,checks=check_rows,plan_sha256=b.sha(R/'config/INFERENCE_PLAN_LOCK.json')))
 files={};replays=[]
 position=np.flatnonzero(c.eligible_inference.to_numpy(bool));mask=np.load(R/'data/availability_mask.npy',allow_pickle=False)
 for seed in b.SEEDS:
  model,binding=b.load_fusion('our',seed);before=b.frozen_digest(model)
  arrays={m:np.load(R/'features'/str(seed)/(m+'.npy'),mmap_mode='r',allow_pickle=False) for m in b.MODALITIES}
  logits=np.empty(len(position),np.float32)
  with torch.inference_mode():
   for start in range(0,len(position),16):
    index=position[start:start+16];features={m:torch.from_numpy(np.array(a[index],copy=True)).cuda() for m,a in arrays.items()};mk=torch.from_numpy(mask[index]).cuda()
    z=model(features,mk);assert z.shape==(len(index),) and torch.isfinite(z).all();logits[start:start+len(index)]=z.cpu().numpy()
    if start==0:
     again=model(features,mk);assert torch.equal(z,again),'Repeated eval nondeterministic'
     mutated={m:torch.where(mk[:,i:i+1],features[m],torch.full_like(features[m],float('nan'))) for i,m in enumerate(b.MODALITIES)}
     altered=model(mutated,mk);torch.testing.assert_close(z,altered,rtol=0,atol=0);replays.append(dict(seed=seed,repeat_max_error=0.,masked_nan_perturbation_max_error=0.))
  assert b.frozen_digest(model)==before
  output=c.iloc[position][['row_id','subject_id','hadm_id','sample_id_hash','role','label','mask','admittime','t0']].copy()
  output['seed']=seed;output['logit']=logits;output['probability']=expit(logits.astype(float));output['checkpoint_sha256']=binding['checkpoint_sha256']
  path=R/'predictions'/f'{seed}_actual.parquet';output.to_parquet(path,index=False);files[path.name]=b.sha(path)
  emit('seed_prediction_complete',seed=seed,rows=len(output),evaluation=int(output.role.eq('evaluation').sum()),reserved_calibration=int(output.role.eq('reserved_calibration').sum()))
  del arrays,model;torch.cuda.empty_cache()
 for relative,h in lock['files'].items():assert b.sha(R/relative)==h,relative
 dump(R/'predictions/INFERENCE_COMPLETE.json',dict(status='COMPLETE',files=files,plan_sha256=b.sha(R/'config/INFERENCE_PLAN_LOCK.json'),input_lock_sha256=b.sha(R/'inventory/INPUT_COHORT_LOCK.json'),feature_manifest_sha256=b.sha(R/'features/FEATURES_COMPLETE.json'),replays=replays,new_neural_fits=0,source_parameters_unchanged=True,seconds=time.perf_counter()-started,internal251_access=False))
if __name__=='__main__':main()

