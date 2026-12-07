"""S04 fixed24 vs original retrospective inference, frozen five-seed Our only."""
from pathlib import Path
import sys,os,json,time
D=Path(__file__).resolve().parents[2];sys.path.insert(0,str(D/'code'))
import model_bridge as b
import numpy as np,pandas as pd,torch
from scipy.special import expit
J=D/'s04_s02_s03';P=J/'predictions';P.mkdir(exist_ok=True)
S=b.MAIN/'supplementary_validation_cxr_early_v1'
Q=D.parent/'Topic1_问题2_3_补充验证'/'features'
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def emit(event,**kw):
 x=dict(event=event,**kw)
 with (J/'inference.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n')
 print(json.dumps(x,ensure_ascii=False),flush=True)
def forward(model,features,mask):
 result=[]
 with torch.inference_mode():
  for start in range(0,len(mask),16):
   f={m:torch.from_numpy(np.ascontiguousarray(a[start:start+16])).cuda() for m,a in features.items()}
   w=torch.from_numpy(mask[start:start+16]).cuda();z=model(f,w)
   assert z.shape==(len(w),) and torch.isfinite(z).all();result.extend(z.cpu().numpy().tolist())
 return np.asarray(result,dtype=np.float32)
def main():
 assert not (P/'INFERENCE_COMPLETE.json').exists()
 lock=b.read(J/'data/COHORT_INPUT_LOCK.json');assert lock['status']=='FROZEN_BEFORE_INFERENCE'
 for n,h in lock['files'].items():assert b.sha(J/'data'/n)==h,n
 bindings={str(seed):b.binding('our',seed) for seed in b.SEEDS}
 plan=dict(status='FROZEN_BEFORE_INFERENCE',cohort_lock_sha256=b.sha(J/'data/COHORT_INPUT_LOCK.json'),code_sha256=b.sha(__file__),bridge_sha256=b.sha(b.__file__),bindings=bindings,seeds=b.SEEDS,models=['formal proposed'],variants=['original','t24'],precision='FP32',batch=16,refit=False,threshold=.5,replay_rows=list(range(16)),probability_tolerance=dict(atol=1e-6,rtol=1e-5),logit_tolerance=dict(atol=1e-5,rtol=1e-5),CXR_ECG_reuse='same seed source-verified feature cache with per-row admission mapping',Labs='new frozen-encoder pass over each anchor-specific frozen preprocess input',internal251_access=False)
 dump(P/'INFERENCE_LOCK.json',plan)
 c=pd.read_parquet(J/'data/cohort_4345.parquet');assert len(c)==4345 and c.hadm_id.is_unique
 kept=pd.read_parquet(S/'data/cohort.parquet',columns=['subject_id','hadm_id','candidate_row'])
 other=pd.read_parquet(Q/'input842/cohort_842.parquet',columns=['subject_id','hadm_id','candidate_row'])
 combined=pd.concat([kept,other]);assert len(combined)==4345 and not combined.hadm_id.duplicated().any()
 idx=c.set_index('hadm_id')
 for frame in (kept,other):
  assert np.array_equal(idx.loc[frame.hadm_id,'candidate_row'],frame.candidate_row)
  assert np.array_equal(idx.loc[frame.hadm_id,'subject_id'],frame.subject_id)
 files={};replays=[];sources={};starttime=time.perf_counter()
 for seed in b.SEEDS:
  source=b.sources_for('C2',seed);common={};seedout=J/'features'/str(seed);seedout.mkdir(parents=True,exist_ok=True)
  qm=b.read(Q/f'encoded/{seed}/manifest.json')
  for m in ['cxr','ecg']:
   full=np.zeros((4345,b.DIMS[m]),np.float32)
   sm=b.read(S/f'features/{seed}/{m}_manifest.json')
   assert sm['source_checkpoint_sha256']==source[m]['checkpoint_sha256']
   assert qm['encoder'][m]['checkpoint_sha256']==source[m]['checkpoint_sha256']
   for root,frame,manifest in [(S/f'features/{seed}',kept,sm),(Q/f'encoded/{seed}',other,qm)]:
    path=root/f'{m}.npy';h=b.sha(path);assert h==manifest['files'][path.name]
    a=np.load(path,allow_pickle=False);assert a.shape==(len(frame),b.DIMS[m]) and a.dtype==np.float32
    full[frame.candidate_row.to_numpy()]=a;sources[str(path)]=h
   common[m]=full
  model,binding=b.load_fusion('our',seed);before=b.frozen_digest(model)
  # Frozen full-input replay only, not performance/model selection.
  oldfeatures={m:np.array(np.load(S/f'features/{seed}/{m}.npy',mmap_mode='r')[:16],copy=True) for m in b.MODALITIES}
  replay=forward(model,oldfeatures,np.ones((16,3),bool))
  with np.load(S/f'predictions/{seed}/proposed/logits.npz',allow_pickle=False) as z:old=np.asarray(z['combination_111'][:16])
  np.testing.assert_allclose(replay,old,**plan['logit_tolerance']);np.testing.assert_allclose(expit(replay.astype(float)),expit(old.astype(float)),**plan['probability_tolerance'])
  replays.append(dict(seed=seed,max_abs_logit_error=float(np.max(abs(replay-old))),max_abs_probability_error=float(np.max(np.abs(expit(replay.astype(float))-expit(old.astype(float)))))))
  encoder,encbinding=b.load_encoder('labs',seed);encbefore=b.frozen_digest(encoder)
  for variant in ['original','t24']:
   mask=np.load(J/f'data/mask_{variant}.npy',allow_pickle=False);raw=np.load(J/f'data/labs_features_{variant}.npy',allow_pickle=False)
   eligible=c[f'eligible_{variant}'].to_numpy(bool);pos=np.flatnonzero(eligible);labpos=np.flatnonzero(eligible&mask[:,2]);zlab=np.zeros((4345,128),np.float32)
   with torch.inference_mode():
    for st in range(0,len(labpos),16):
     rows=labpos[st:st+16];v=encoder(torch.from_numpy(np.ascontiguousarray(raw[rows])).cuda());zlab[rows]=v.cpu().numpy()
   assert np.isfinite(zlab).all();np.save(seedout/f'labs_{variant}.npy',zlab,allow_pickle=False)
   feat={**{m:a[pos] for m,a in common.items()},'labs':zlab[pos]};actual=mask[pos]
   assert actual.any(1).all()
   logits=forward(model,feat,actual)
   out=c.iloc[pos][['hadm_id','subject_id','sample_id_hash','label','candidate_row','original_anchor','t0']].copy()
   out['seed']=seed;out['mask']=c.iloc[pos][f'mask_{variant}'].to_numpy();out['variant']=variant;out['logit']=logits;out['probability']=expit(logits.astype(float));out['checkpoint_sha256']=binding['checkpoint_sha256']
   path=P/f'{seed}_{variant}.parquet';out.to_parquet(path,index=False);files[path.name]=b.sha(path)
   emit('prediction_complete',seed=seed,variant=variant,rows=len(out),deaths=int(out.label.sum()))
  assert b.frozen_digest(model)==before and b.frozen_digest(encoder)==encbefore
  del model,encoder;torch.cuda.empty_cache()
 for p,h in sources.items():assert b.sha(p)==h
 dump(P/'INFERENCE_COMPLETE.json',dict(status='COMPLETE',files=files,replay_checks=replays,source_feature_hashes=sources,source_unchanged=True,neural_training=0,only_labs_reencoded=True,checkpoint_changed=False,seconds=time.perf_counter()-starttime,plan_sha256=b.sha(P/'INFERENCE_LOCK.json')))
if __name__=='__main__':main()
