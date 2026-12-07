"""Only local, preverified train/validation features can enter fitting."""
from runtime import *
import numpy as np,pandas as pd,torch
from torch.utils.data import Dataset
class FeatureDataset(Dataset):
 def __init__(self,seed,split):
  check(split in ('train','validation'),'Training dataset rejects test and supplementary split')
  check(seed in SEEDS,'Unknown seed')
  self.split=split;self.seed=seed;self.seed_label=f'seed{SEEDS.index(seed)+1:02}'
  cp=ROOT/f'inputs/cohort/{split}.parquet';self.cohort=pd.read_parquet(cp)
  expected=read(ROOT/'audit/development_input_checks.json')['cohorts'][split]
  check(sha(cp)==expected['sha256'],'Cohort changed')
  self.features={};self.provenance={}
  for m,d in zip(MODALITIES,[2048,320,128]):
   directory=ROOT/f'inputs/features/{self.seed_label}/{m}';p=directory/f'{split}.npy'
   mf=read(directory/'manifest.json');rec=mf['splits'][split]
   check(sha(p)==rec['sha256'],'Input feature checksum mismatch')
   check(rec['cohort_sha256']==sha(cp) and mf['source']['seed']==seed,'Feature/seed/sample identity mismatch')
   a=np.load(p,allow_pickle=False)
   check(a.shape==(len(self.cohort),d) and a.dtype==np.float32 and np.isfinite(a).all(),'Invalid feature array')
   self.features[m]=torch.from_numpy(a)
   self.provenance[m]={'path':str(p),'sha256':sha(p),'source_checkpoint_sha256':mf['source_checkpoint_sha256']}
  check(self.cohort.split.eq(split).all() and self.cohort.sample_id_hash.is_unique,'Invalid sample split')
  self.labels=torch.tensor(self.cohort.hospital_expire_flag.to_numpy(),dtype=torch.float32)
 def __len__(self):return len(self.cohort)
 def __getitem__(self,i):return {**{m:a[i] for m,a in self.features.items()},'label':self.labels[i],'row':i}
