"""U13-EXT01 fixed five-seed fitting; adapted from formal u13_trainer.py.
Only SimMLM method-specific two-view objective differs from the shared recipe.
All inputs are independent local train/validation copies; evaluations remain sealed.
"""
from runtime import *
import math,traceback
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader
from scipy.special import expit
from data import FeatureDataset
from metrics import metrics
from simmlm import SimMLMAdapter,nested_view_masks
SCALARS=('loss','task_bce','mofe_loss','weighted_mofe_loss','primary_bce','auxiliary_bce','bce_more','bce_fewer')

def verify_lock():
 p=ROOT/'configs/simmlm_lock.json';lock=read(p)
 check((ROOT/'configs/simmlm_lock.sha256').read_text().strip().split()[0]==sha(p),'Training lock hash changed')
 for rel,h in lock['files'].items():check(sha(ROOT/rel)==h,'Locked file changed: '+rel)
 return sha(p)

def make_model(cfg):
 seed_all(cfg['seed'])
 heads=torch.load(ROOT/f"inputs/source_heads/{cfg['seed_label']}.pt",map_location='cpu',weights_only=True)
 model=SimMLMAdapter(heads,gate_hidden=cfg['gate_hidden']).cuda().float()
 check(all(p.requires_grad for p in model.parameters()),'Local expert/gate cooperation disabled')
 return model

def evaluate(model,data,cfg):
 check(data.split=='validation','Only validation is allowed before freeze')
 model.eval();logs={c:np.full(len(data),np.nan,dtype=np.float32) for c in COMBINATIONS};seen=[]
 with torch.no_grad():
  for b in DataLoader(data,batch_size=cfg['batch_size'],shuffle=False,num_workers=0,drop_last=False):
   idx=b['row'].numpy();seen.extend(idx.tolist());features=[b[m].cuda() for m in MODALITIES]
   for c in COMBINATIONS:
    mask=torch.tensor([[x=='1' for x in c]],device='cuda').expand(len(idx),-1)
    z=model(features,mask)
    check(z.shape==(len(idx),) and torch.isfinite(z).all().item(),'Invalid validation logits')
    logs[c][idx]=z.cpu().numpy()
 check(seen==list(range(len(data))),'Validation order/coverage mismatch')
 y=data.labels.numpy();met={c:metrics(y,z) for c,z in logs.items()}
 sel={k:float(np.mean([met[c][k] for c in COMBINATIONS])) for k in ('AUPRC','Brier','loss')}
 check(all(math.isfinite(x) for x in sel.values()),'Nonfinite selection metric')
 return met,sel,logs

def fit(cfg):
 lock_hash=verify_lock();run=output(f"runs/simmlm/{cfg['run_id']}")
 check(not run.exists(),'Never overwrite/retry a run silently: '+str(run));run.mkdir(parents=True)
 write(run/'config.json',cfg,True)
 status=dict(status='RUNNING',model='SimMLM (adapted)',seed=cfg['seed'],training_lock_sha256=lock_hash,
  test_read=False,supplementary_read=False,source_encoders_trained=False,new_training_stage='cooperative',
  independent_expert_stage='reuse registered same-seed source classifier heads',started=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
 write(run/'run_manifest.json',status);started=time.monotonic();history=[]
 def log(event,**kw):
  row=dict(event=event,time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**kw)
  with (run/'train.log').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
 try:
  data={s:FeatureDataset(cfg['seed'],s) for s in ('train','validation')}
  check(not set(data['train'].cohort.subject_id)&set(data['validation'].cohort.subject_id),'Patient overlap')
  model=make_model(cfg);initial=state_digest(model);active=list(model.named_parameters());count=sum(p.numel() for _,p in active)
  initial_heads={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n.startswith('experts.')}
  write(run/'initialization.json',dict(initial_state_sha256=initial,trainable_parameters=count,
    pretrained_heads_sha256=sha(ROOT/f"inputs/source_heads/{cfg['seed_label']}.pt"),random_gate=True,
    source_encoders_absent_from_optimizer=True,feature_provenance={s:d.provenance for s,d in data.items()}),True)
  opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'],betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
  sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=cfg['scheduler_factor'],patience=cfg['scheduler_patience'])
  schedule=read(ROOT/'audit/training_masks_and_orders.json');best=-math.inf;bb=math.inf;be=0;bad=0
  torch.cuda.reset_peak_memory_stats()
  for epoch in range(1,cfg['max_epochs']+1):
   epoch_start=time.monotonic();model.train()
   entry=next(x for x in schedule if x['seed']==cfg['seed'] and x['epoch']==epoch)
   p=ROOT/entry['path'];check(sha(p)==entry['sha256'],'Training mask file changed')
   primary=torch.from_numpy(np.load(p,allow_pickle=False))
   aux_seed=int(np.random.SeedSequence([cfg['seed'],epoch,cfg['auxiliary_seed_namespace']]).generate_state(1,dtype=np.uint64)[0])
   ag=torch.Generator(device='cpu').manual_seed(aux_seed)
   more,fewer,is_more=nested_view_masks(primary,ag);partner=torch.where(is_more[:,None],fewer,more)
   ad=run/'auxiliary_masks';ad.mkdir(exist_ok=True);ap=ad/f'epoch{epoch:03}.npz'
   np.savez_compressed(ap,primary=primary.numpy(),partner=partner.numpy(),more=more.numpy(),fewer=fewer.numpy())
   view_counts={c:int(((partner.numpy())==np.array([x=='1' for x in c])).all(1).sum()) for c in COMBINATIONS}
   loader=DataLoader(data['train'],batch_size=cfg['batch_size'],shuffle=True,
    generator=torch.Generator().manual_seed(cfg['seed']+epoch*100003),num_workers=0,drop_last=False)
   sums={k:0. for k in SCALARS};seen=[];maxnorm=0.;batches=[]
   for batch_no,b in enumerate(loader,1):
    ids=b['row'];seen.extend(ids.tolist());features=[b[m].cuda() for m in MODALITIES];y=b['label'].cuda()
    opt.zero_grad(set_to_none=True)
    terms=model.loss_terms(features,y,primary[ids].cuda(),partner[ids].cuda(),weight=cfg['mofe_weight'])
    for k in SCALARS:check(terms[k].ndim==0 and torch.isfinite(terms[k]).item(),'Nonfinite loss '+k)
    terms['loss'].backward()
    for name,par in active:
     check(par.grad is not None,'Disconnected active gradient '+name)
     check(torch.isfinite(par.grad).all().item(),'Nonfinite gradient '+name)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True);maxnorm=max(maxnorm,float(norm));opt.step()
    check(all(torch.isfinite(p).all().item() for _,p in active),'Nonfinite parameter')
    for k in SCALARS:sums[k]+=float(terms[k].detach())*len(ids)
    batches.append(dict(epoch=epoch,batch=batch_no,admissions=len(ids),views=2*len(ids),gradient_norm=float(norm),**{k:float(terms[k].detach()) for k in SCALARS}))
   order_hash=hashlib.sha256(np.asarray(seen,dtype=np.int64).tobytes()).hexdigest()
   check(sorted(seen)==list(range(len(data['train']))) and order_hash==entry['order_sha256'],'Shuffle/coverage mismatch')
   met,sel,_=evaluate(model,data['validation'],cfg)
   improved=sel['AUPRC']>best or (sel['AUPRC']==best and sel['Brier']<bb)
   if improved:best,bb,be,bad=sel['AUPRC'],sel['Brier'],epoch,0
   else:bad+=1
   row=dict(epoch=epoch,train_loss=sums['loss']/len(seen),train_bce=sums['task_bce']/len(seen),
    loss_components={k:v/len(seen) for k,v in sums.items()},validation=met,selection=sel,
    lr=opt.param_groups[0]['lr'],gradient_norm_max=maxnorm,primary_mask_sha256=entry['mask_sha256'],
    primary_mask_file_sha256=sha(p),primary_mask_counts=entry['counts'],order_sha256=order_hash,
    auxiliary_seed=aux_seed,auxiliary_mask_counts=view_counts,auxiliary_mask_sha256=sha(ap),
    original_admissions_seen=len(seen),training_views=2*len(seen),batches=len(batches),seconds=time.monotonic()-epoch_start)
   history.append(row);write(run/'history.json',history);log('epoch',**row)
   with (run/'batch_losses.jsonl').open('a',encoding='utf-8') as f:
    for r in batches:f.write(json.dumps(r,allow_nan=False)+'\n')
   sched.step(sel['AUPRC'])
   state=dict(model=model.state_dict(),config=cfg,epoch=epoch,best_epoch=be,best=best,validation=met,selection=sel,
    optimizer=opt.state_dict(),scheduler=sched.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
    numpy_rng=np.random.get_state(),python_rng=random.getstate(),initial_state_sha256=initial,training_lock_sha256=lock_hash,
    test_access=False,supplementary_access=False)
   for name in (['best.ckpt','last.ckpt'] if improved else ['last.ckpt']):
    tmp=run/(name+'.tmp');torch.save(state,tmp);tmp.replace(run/name)
   print(json.dumps(dict(run=cfg['run_id'],epoch=epoch,best_epoch=be,validation_macro7_AUPRC=sel['AUPRC'],validation_macro7_Brier=sel['Brier'],seconds=row['seconds'])),flush=True)
   if epoch>=cfg['min_epochs'] and bad>=cfg['patience']:break
  state=torch.load(run/'best.ckpt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'],strict=True)
  met,sel,logs=evaluate(model,data['validation'],cfg)
  check(abs(sel['AUPRC']-best)<1e-12 and abs(sel['Brier']-bb)<1e-7,'Best checkpoint replay mismatch')
  tables=[]
  for code,z in logs.items():
   t=data['validation'].cohort[['subject_id','hadm_id','sample_id_hash','hospital_expire_flag']].copy()
   t=t.rename(columns={'hospital_expire_flag':'label'});t['logit']=z;t['probability']=expit(z.astype(np.float64));t['mask']=code;t['seed']=cfg['seed'];t['model']='simmlm';t['split']='validation';tables.append(t)
  pd.concat(tables,ignore_index=True).to_parquet(run/'validation_predictions.parquet',index=False)
  updated={n:bool(not torch.equal(initial_heads[n],p.detach().cpu())) for n,p in model.named_parameters() if n in initial_heads}
  check(all(updated.values()),'A pretrained local classifier head failed to cooperate')
  write(run/'metrics.json',dict(validation=met,selection=sel,best_epoch=be,epochs=len(history),seconds=time.monotonic()-started,
   trainable_parameters=count,frozen_encoder_parameters=30457056,source_classifier_heads_now_in_trainable_count=True,
   peak_gpu_bytes=torch.cuda.max_memory_allocated(),new_fusion_checkpoints_per_seed=1,
   prior_source_expert_checkpoint_bank=3,stage1_new_runs=0,stage2_new_runs=1,
   total_training_views=sum(x['training_views'] for x in history),local_expert_heads_updated=updated,
   test_access=False,supplementary_access=False),True)
  verify_lock()
  status.update(status='COMPLETE',epochs=len(history),best_epoch=be,seconds=time.monotonic()-started,
   artifacts={p.relative_to(run).as_posix():sha(p) for p in run.rglob('*') if p.is_file() and p.name!='run_manifest.json'},
   completed=time.strftime('%Y-%m-%dT%H:%M:%S%z'),best_checkpoint_replay_passed=True,all_gradients_finite=True)
  write(run/'run_manifest.json',status)
  del model,opt,sched,data;torch.cuda.empty_cache()
  return status
 except Exception as exc:
  status.update(status='FAILED_STOP',error=repr(exc),traceback=traceback.format_exc());write(run/'run_manifest.json',status);raise

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=SEEDS);args=parser.parse_args()
 configure();training_read_guard();plan=read(ROOT/'configs/simmlm.json')
 for cfg in plan['configs']:
  if args.seed is None or args.seed==cfg['seed']:fit(cfg)
