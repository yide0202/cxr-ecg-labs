"""S05 W2 helpers. Train/validation only; frozen source assets remain read-only."""
import json,sys,hashlib,time
from pathlib import Path
import model_bridge as b
import numpy as np,pandas as pd,torch
from torch.utils.data import Dataset,DataLoader
from scipy.special import expit
from official_validation_metrics import metrics
from modality_dropout import epoch_masks
BASE=b.ROOT/'s05';LOCKFILE=BASE/'config/W2_TRAINING_LOCK.json'

def save_json(path,value,exclusive=False):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if exclusive and path.exists():raise FileExistsError(path)
 tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

def verify_lock(require_gate=False):
 lock=b.read(LOCKFILE);b.check(b.sha(LOCKFILE)==LOCKFILE.with_suffix('.sha256').read_text().split()[0],'W2 lock sidecar differs')
 for x in lock['code_files']:b.check(b.sha(x['path'])==x['sha256'],'Locked code changed: '+x['path'])
 for x in lock['input_files']:b.check(b.sha(x['path'])==x['sha256'],'Frozen train/validation input changed: '+x['path'])
 for x in lock['schedule']:
  b.check(b.sha(x['mask_path'])==x['mask_file_sha256'],'Locked training mask changed')
  b.check(b.sha(x['order_path'])==x['order_file_sha256'],'Locked row order changed')
 if require_gate:
  gate=b.ROOT/'s07/S07_COMPLETE.json';b.check(gate.is_file(),'S07_COMPLETE gate absent; S05 training is not authorized by sequence yet')
  g=b.read(gate);b.check(g.get('status') in ('COMPLETE','PASS','PASS_COMPLETE') and g.get('s04_s02_s03_complete') is True,'S07 gate must confirm prior joint validation and completion')
  lock['execution_gate']={'path':str(gate),'sha256':b.sha(gate)}
 return lock

class FrozenFeatures(Dataset):
 def __init__(self,split,seed,lock):
  b.check(split in ('train','validation'),'Only training/validation allowed')
  self.split=split;src=lock['data'][str(seed)][split]
  self.cohort=pd.read_parquet(src['cohort']);self.arrays={m:np.load(p,mmap_mode='r',allow_pickle=False) for m,p in src['features'].items()}
  b.check(self.cohort.split.eq(split).all() and len(self.cohort)==src['rows'],'Split/row mismatch')
  self.labels=self.cohort.hospital_expire_flag.to_numpy(dtype=np.float32)
  b.check(np.isin(self.labels,[0,1]).all(),'Invalid label')
  for m,x in self.arrays.items():b.check(x.shape==(len(self.cohort),b.DIMS[m]) and x.dtype==np.float32 and np.isfinite(x).all(),'Feature shape/dtype/nonfinite')
 def __len__(self):return len(self.cohort)
 def __getitem__(self,i):return {**{m:torch.from_numpy(np.array(x[i],copy=True)) for m,x in self.arrays.items()},'row':torch.tensor(i),'label':torch.tensor(self.labels[i])}

def fresh_model(cfg,device='cuda'):
 basecfg=cfg['formal_base_config'];b.seed_all(cfg['seed']);complete=b.CompleteModel(basecfg,encoders=None)
 digest=b.frozen_digest(complete)
 b.check(digest==cfg['expected_formal_initial_state_sha256'],'Fresh Weighted initialization differs from registered same-seed initialization')
 model=b.AvailableWeighted(complete.fusion).to(device=device,dtype=torch.float32)
 return model,digest

def evaluate(model,data,batch_size=16,device='cuda'):
 b.check(data.split=='validation','W2 training control only allows validation')
 model.eval();logs={code:np.full(len(data),np.nan,dtype=np.float32) for code in b.COMBINATIONS}
 # Match original validation DataLoader RNG consumption, without an added generator.
 loader=DataLoader(data,batch_size=batch_size,shuffle=False,num_workers=0,drop_last=False)
 with torch.no_grad():
  for batch in loader:
   rows=batch['row'].numpy();features={m:batch[m].to(device) for m in b.MODALITIES}
   for code in b.COMBINATIONS:
    mask=torch.tensor([[v=='1' for v in code]],dtype=torch.bool,device=device).expand(len(rows),-1)
    logits=model(features,mask);b.check(logits.shape==(len(rows),) and torch.isfinite(logits).all(),'Invalid validation logit');logs[code][rows]=logits.cpu().numpy()
 result={code:metrics(data.labels,z) for code,z in logs.items()}
 selection={key:float(np.mean([result[c][key] for c in b.COMBINATIONS])) for key in ('AUPRC','Brier','loss')}
 return result,selection,logs

def save_predictions(run,data,cfg,logs):
 frames=[]
 for code,z in logs.items():
  f=data.cohort[['subject_id','hadm_id','sample_id_hash','hospital_expire_flag','split']].rename(columns={'hospital_expire_flag':'label'}).copy()
  f['probability']=expit(z.astype(np.float64));f['logit']=z;f['modality_mask']=code;f['model_id']='weighted_available_full50';f['seed']=cfg['seed'];frames.append(f)
 pd.concat(frames,ignore_index=True).to_parquet(run/'validation_predictions.parquet',index=False)