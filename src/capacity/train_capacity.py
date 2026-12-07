from pathlib import Path
import os,sys,json,hashlib,time,random
C=Path(__file__).resolve().parent;O=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'] + '/mainline_retrain_v2');ORIG=O.parent
sys.dont_write_bytecode=True
for key,sub in [('TEMP','tmp'),('TMP','tmp'),('TORCH_HOME','torch'),('MPLCONFIGDIR','mpl'),('XDG_CACHE_HOME','cache'),('CUDA_CACHE_PATH','cuda')]:
 p=C/'runtime'/sub;p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['PYTHONDONTWRITEBYTECODE']='1'
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2] or 0
  if p.is_relative_to(ORIG.resolve()) and ((isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):raise PermissionError('Original experiments are readonly: '+str(p))
 if event in ['os.mkdir','os.remove','os.rmdir','os.rename','os.chmod','os.utime']:
  for a in args[:2 if event=='os.rename' else 1]:
   if isinstance(a,(str,bytes,os.PathLike)) and Path(os.fsdecode(a)).resolve().is_relative_to(ORIG.resolve()):raise PermissionError('Original experiments are readonly')
sys.addaudithook(guard);sys.path.insert(0,str(C/'src'))
import numpy as np,pandas as pd,torch
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import average_precision_score,roc_auc_score,log_loss
from scipy.special import expit
from masked_transformer import CompleteModel
from modality_dropout import epoch_masks
from consistency_loss import consistency_loss
M=('cxr','ecg','labs');CODES=('001','010','100','011','101','110','111')
source_stats={}
def readfile(p):
 p=Path(p);st=p.stat();source_stats[str(p)]=[st.st_size,st.st_mtime_ns];return p
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
def seed_all(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True);torch.set_num_threads(4)
class Data(Dataset):
 def __init__(self,split,seed):
  assert split in ('train','validation');self.split=split;label=f'seed{seed-20260903:02d}'
  self.cohort=pd.read_parquet(readfile(O/f'03_processed/{split}/cohort.parquet'))
  assert self.cohort.split.eq(split).all()
  self.arrays={m:np.load(readfile(O/f'03_processed/features/{label}/{role}/{split}.npy'),mmap_mode='r',allow_pickle=False) for m,role in zip(M,['C2','E0','Labs'])}
  self.teacher=np.load(readfile(O/f'03_processed/teachers/{label}/train.npy'),allow_pickle=False) if split=='train' else None
  for m,a in self.arrays.items():
   manifest=json.loads((O/f'03_processed/features/{label}/{dict(zip(M,["C2","E0","Labs"]))[m]}/manifest.json').read_text())
   assert sha(O/manifest['splits'][split]['path'])==manifest['splits'][split]['sha256']
   assert len(a)==len(self.cohort)
 def __len__(self):return len(self.cohort)
 def __getitem__(self,i):
  r={m:torch.from_numpy(np.array(a[i],copy=True)) for m,a in self.arrays.items()};r.update(label=torch.tensor(float(self.cohort.hospital_expire_flag.iloc[i])),row=torch.tensor(i))
  if self.teacher is not None:r['teacher']=torch.tensor(float(self.teacher[i]))
  return r
def evaluate(model,data):
 model.eval();logs={c:np.full(len(data),np.nan,np.float32) for c in CODES}
 with torch.no_grad():
  for batch in DataLoader(data,batch_size=16,shuffle=False,num_workers=0):
   idx=batch['row'].numpy();b={k:v.cuda() for k,v in batch.items()}
   for code in CODES:
    mask=torch.tensor([[v=='1' for v in code]],device='cuda').expand(len(idx),-1);logs[code][idx]=model(b,mask).cpu().numpy()
 y=data.cohort.hospital_expire_flag.to_numpy();met={}
 for code,z in logs.items():
  p=expit(z.astype(np.float64));met[code]={'AUPRC':float(average_precision_score(y,p)),'Brier':float(np.mean((p-y)**2)),'loss':float(log_loss(y,p,labels=[0,1]))}
 return {k:float(np.mean([met[c][k] for c in CODES])) for k in ['AUPRC','Brier','loss']},logs
assert torch.cuda.is_available();write(C/'environment.json',{'torch':torch.__version__,'python':sys.version,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)})
# Replay the original selected checkpoint before training to validate the copied graph/data path.
seed=20260904;cfg=json.loads((O/'05_configs/runs/proposed_seed01.json').read_text());seed_all(seed);model=CompleteModel(cfg).cuda();old=torch.load(readfile(O/cfg['run_relpath']/'best.ckpt'),map_location='cpu',weights_only=False);model.load_state_dict(old['model'],strict=True);val=Data('validation',seed);selection,logs=evaluate(model,val)
assert abs(selection['AUPRC']-old['selection']['AUPRC'])<1e-12,(selection,old['selection'])
replay=pd.read_parquet(readfile(O/cfg['run_relpath']/'predictions.parquet'));maximum=0.
for code in CODES:
 z=replay[replay.modality_mask.astype(str).str.zfill(3).eq(code)].set_index('sample_id_hash').loc[val.cohort.sample_id_hash].logit.to_numpy();maximum=max(maximum,float(np.max(np.abs(z-logs[code]))))
assert maximum<1e-6,maximum
write(C/'original_checkpoint_replay.json',{'status':'PASS','max_absolute_logit_difference':maximum,'validation':selection});del model,old,val
summaries=[]
for seed in range(20260904,20260909):
 label=f'seed{seed-20260903:02d}';run=C/label;run.mkdir(exist_ok=False)
 cfg=json.loads((O/f'05_configs/runs/proposed_{label}.json').read_text());cfg.update(d=64,layers=1,heads=2,candidate_id='lightweight_capacity',run_id=f'lightweight_{label}',run_relpath=str(run))
 write(run/'config.json',cfg);seed_all(seed);data={split:Data(split,seed) for split in ['train','validation']};model=CompleteModel(cfg).cuda();params=sum(p.numel() for p in model.parameters() if p.requires_grad)
 optimizer=torch.optim.Adam([p for p in model.fusion.parameters() if p.requires_grad],lr=cfg['lr'],betas=tuple(cfg['betas']),weight_decay=0)
 scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=10);criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.,device='cuda'))
 best=-float('inf');bb=float('inf');best_epoch=0;bad=0;history=[];started=time.monotonic()
 for epoch in range(1,51):
  model.prepare_epoch(epoch);g=torch.Generator().manual_seed(seed+epoch*100003);loader=DataLoader(data['train'],batch_size=16,shuffle=True,generator=g,num_workers=0,drop_last=False);masks,counts=epoch_masks(len(data['train']),seed,epoch,'full50')
  oldmask=O/f'04_masks/train/full50/{label}_epoch{epoch:03d}.npy'
  if oldmask.exists():assert np.array_equal(np.load(readfile(oldmask),allow_pickle=False),masks.numpy())
  sums=np.zeros(3);total=0;seen=[];tick=time.monotonic()
  for batch in loader:
   ids=batch['row'];seen.extend(ids.tolist());b={k:v.cuda() for k,v in batch.items()};mask=masks[ids].cuda();optimizer.zero_grad(set_to_none=True);z=model(b,mask);bce=criterion(z,b['label']);cons=consistency_loss(z,b['teacher'],mask);loss=bce+.1*cons
   assert torch.isfinite(loss).item();loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1,error_if_nonfinite=True);optimizer.step();sums+=np.array([float(loss.detach()),float(bce.detach()),float(cons.detach())])*len(ids);total+=len(ids)
  assert total==5416 and sorted(seen)==list(range(total));selection,logs=evaluate(model,data['validation']);improved=selection['AUPRC']>best or (selection['AUPRC']==best and selection['Brier']<bb)
  if improved:best=selection['AUPRC'];bb=selection['Brier'];best_epoch=epoch;bad=0
  else:bad+=1
  row={'epoch':epoch,'train_loss':float(sums[0]/total),'train_bce':float(sums[1]/total),'consistency':float(sums[2]/total),'selection':selection,'mask_counts':counts,'order_sha256':hashlib.sha256(np.asarray(seen,np.int64).tobytes()).hexdigest(),'seconds':time.monotonic()-tick,'trainable_parameters':params}
  history.append(row);write(run/'history.json',history);scheduler.step(selection['AUPRC'])
  if improved:
   torch.save({'model':model.state_dict(),'config':cfg,'epoch':epoch,'selection':selection},run/'best.ckpt');np.savez(run/'validation_logits.npz',**logs)
  print(json.dumps({'seed':seed,'epoch':epoch,'best_epoch':best_epoch,'val_AUPRC':selection['AUPRC'],'val_loss':selection['loss'],'seconds':row['seconds']}),flush=True)
  if epoch>=5 and bad>=15:break
 state=torch.load(run/'best.ckpt',map_location='cpu',weights_only=False);model.load_state_dict(state['model']);rep,_=evaluate(model,data['validation']);assert abs(rep['AUPRC']-best)<1e-12
 summary={'seed':seed,'best_epoch':best_epoch,'final_epoch':epoch,'best':rep,'final':selection,'trainable_parameters':params,'seconds':time.monotonic()-started,'checkpoint_sha256':sha(run/'best.ckpt')};write(run/'COMPLETE.json',summary);summaries.append(summary);del model,optimizer,scheduler,data;torch.cuda.empty_cache()
for p,st in source_stats.items():
 q=Path(p).stat();assert [q.st_size,q.st_mtime_ns]==st,'Readonly source changed: '+p
write(C/'source_stats.json',source_stats);write(C/'TRAINING_COMPLETE.json',{'status':'COMPLETE','runs':summaries,'original_files_unchanged':True,'supplementary_used_for_training_or_selection':False});print('CAPACITY_TRAINING_COMPLETE',flush=True)
