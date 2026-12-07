"""Readonly reuse of pinned train/validation assets; no feature copies or raw encoder I/O."""
import numpy as np,pandas as pd,torch
from torch.utils.data import Dataset,DataLoader,Subset
from runtime import ASSET_ROOT,SEEDS,MODALITIES,COMBINATIONS,check,sha,read
class FeatureDataset(Dataset):
 def __init__(self,seed,split):
  check(seed in SEEDS and split in ('train','validation'),'Unknown seed or forbidden split')
  self.seed=seed;self.split=split;self.seed_label=f'seed{SEEDS.index(seed)+1:02}'
  path=ASSET_ROOT/f'inputs/cohort/{split}.parquet';expected=read(ASSET_ROOT/'audit/development_input_checks.json')['cohorts'][split]
  check(sha(path)==expected['sha256'],'Development cohort changed');self.cohort=pd.read_parquet(path)
  check(self.cohort.split.eq(split).all() and self.cohort.sample_id_hash.is_unique,'Split/order identity invalid')
  check(len(self.cohort)==expected['rows'] and int(self.cohort.hospital_expire_flag.sum())==expected['positives'],'Development cohort composition changed')
  self.features={};self.provenance={}
  for mod,dim in zip(MODALITIES,(2048,320,128)):
   folder=ASSET_ROOT/f'inputs/features/{self.seed_label}/{mod}';mf=read(folder/'manifest.json');record=mf['splits'][split];p=folder/f'{split}.npy'
   check(sha(p)==record['sha256'] and record['cohort_sha256']==expected['sha256'],'Feature/cohort hash mismatch')
   check(mf['source']['seed']==seed,'Source encoder seed mismatch')
   a=np.load(p,allow_pickle=False);check(a.shape==(len(self.cohort),dim) and a.dtype==np.float32 and np.isfinite(a).all(),'Invalid feature dimensions/values')
   self.features[mod]=torch.from_numpy(a);self.provenance[mod]=dict(path=str(p),sha256=record['sha256'],source_checkpoint_sha256=mf['source_checkpoint_sha256'])
  y=self.cohort.hospital_expire_flag.to_numpy();check(np.isin(y,[0,1]).all(),'Nonbinary labels');self.labels=torch.tensor(y,dtype=torch.float32)
 def __len__(self):return len(self.cohort)
 def __getitem__(self,i):return {**{m:a[i] for m,a in self.features.items()},'label':self.labels[i],'row':i}
def datasets(seed):
 d={s:FeatureDataset(seed,s) for s in ('train','validation')}
 check(not set(d['train'].cohort.subject_id)&set(d['validation'].cohort.subject_id),'Train/validation patient leakage')
 return d
def schedule_index():
 rows=read(ASSET_ROOT/'audit/training_masks_and_orders.json');out={(x['seed'],x['epoch']):x for x in rows}
 check(len(out)==250 and set(out)=={(s,e) for s in SEEDS for e in range(1,51)},'Schedule incomplete or duplicate')
 return out
def masks_for_epoch(schedule,seed,epoch,n):
 entry=schedule[(seed,epoch)];p=(ASSET_ROOT/entry['path']).resolve();check(p.is_relative_to(ASSET_ROOT/'inputs/training_masks'),'Mask path escape')
 check(sha(p)==entry['sha256'],'Frozen primary mask file changed');a=np.load(p,allow_pickle=False)
 check(a.shape==(n,3) and a.dtype==np.bool_ and a.any(1).all(),'Invalid primary availability masks')
 import hashlib
 check(hashlib.sha256(a.tobytes()).hexdigest()==entry['mask_sha256'],'Primary mask array hash mismatch')
 counts=[int((a==np.array([b=='1' for b in c])).all(1).sum()) for c in COMBINATIONS];check(counts==entry['counts'],'Mask composition mismatch')
 return torch.from_numpy(a),entry

def curriculum_order(masks):
 # Python sorted is stable, matching official data.py:32. Current frozen row masks
 # replace the author's static sentinel-based availability count, not the values.
 counts=masks.sum(dim=1).tolist()
 return sorted(range(len(counts)),key=lambda i:counts[i],reverse=True)

def train_loader(dataset,seed,epoch,batch_size=16,masks=None):
 if epoch<=5:
  check(masks is not None and masks.shape==(len(dataset),3),'Curriculum requires this epoch frozen masks')
  order=curriculum_order(masks)
  return DataLoader(Subset(dataset,order),batch_size=batch_size,shuffle=False,num_workers=0,drop_last=False,generator=torch.Generator().manual_seed(seed+epoch*100003))
 return DataLoader(dataset,batch_size=batch_size,shuffle=True,num_workers=0,drop_last=False,generator=torch.Generator().manual_seed(seed+epoch*100003))
def sanitize_features(features,mask):
 check(mask.dtype==torch.bool and mask.ndim==2 and mask.shape[1]==3 and mask.any(1).all(),'Invalid availability mask')
 result={}
 for i,m in enumerate(MODALITIES):
  check(features[m].ndim==2 and features[m].shape[0]==len(mask),'Feature batch mismatch')
  x=torch.where(mask[:,i:i+1],features[m],torch.zeros_like(features[m]));result[m]=x
 check(torch.stack([torch.isfinite(x).all() for x in result.values()]).all().item(),'Nonfinite available modality input')
 return result
