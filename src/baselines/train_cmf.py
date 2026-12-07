"""Fixed CMF+SMD two-stage adaptation. No search, original/test/supp access blocked.
Stage budgets are 10 contrastive + <=40 supervised, not 50 each.
full50 masks are checked reference allocations only: effective training is all7.
"""
from runtime import *
import math,traceback
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader
from scipy.special import expit
from data import FeatureDataset
from metrics import metrics
from cmf import CMFAdapter

def verify_lock():
 p=ROOT/'configs/cmf_lock.json'; v=read(p)
 check(sha(p)==p.with_suffix('.sha256').read_text().strip().split()[0],'CMF lock changed')
 for rel,h in v['files'].items():check(sha(ROOT/rel)==h,'Locked asset changed: '+rel)
 return sha(p)

def evaluate(model,data,cfg):
 check(data.split=='validation','Only validation before freeze')
 model.eval(); logs={c:np.full(len(data),np.nan,np.float32) for c in COMBINATIONS};seen=[]
 with torch.no_grad():
  for batch in DataLoader(data,batch_size=cfg['batch_size'],shuffle=False,num_workers=0,drop_last=False):
   ix=batch['row'].numpy();seen.extend(ix.tolist()); feats={m:batch[m].cuda() for m in MODALITIES}
   for code in COMBINATIONS:
    mask=torch.tensor([[v=='1' for v in code]],device='cuda').expand(len(ix),-1)
    z=model(feats,mask)
    check(z.shape==(len(ix),) and torch.isfinite(z).all().item(),'Invalid validation logits')
    logs[code][ix]=z.cpu().numpy()
 check(seen==list(range(len(data))),'Validation coverage/order mismatch')
 met={code:metrics(data.labels.numpy(),z) for code,z in logs.items()}
 selection={k:float(np.mean([met[c][k] for c in COMBINATIONS])) for k in ('AUPRC','Brier','loss')}
 check(all(math.isfinite(x) for x in selection.values()),'Nonfinite validation metric')
 return met,selection,logs

def pause_if_requested(run,status):
 flag=ROOT/'controls/cmf_pause.request'
 if flag.exists():
  write(run/'live_status.json',dict(status='PAUSED_IN_PROCESS',pid=os.getpid(),**status))
  print(json.dumps(dict(event='PAUSED_IN_PROCESS',run=run.name,**status)),flush=True)
  while flag.exists():time.sleep(1)
  print(json.dumps(dict(event='RESUMED_IN_PROCESS',run=run.name,**status)),flush=True)

def save_state(run,name,state):
 tmp=run/(name+'.tmp');torch.save(state,tmp);tmp.replace(run/name)

def fit(cfg):
 lock_hash=verify_lock();run=output(f"runs/cmf_smd/{cfg['run_id']}")
 check(not run.exists(),'No overwrite or automatic retry: '+str(run));run.mkdir(parents=True)
 write(run/'config.json',cfg,True);write(run/'config.yaml',cfg,True)
 status=dict(status='RUNNING',model='CMF-SMD (adapted)',run_id=cfg['run_id'],seed=cfg['seed'],
  training_lock_sha256=lock_hash,source_encoders_trained=False,source_models_modified=False,
  test_read=False,supplementary_read=False,started=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
 write(run/'run_manifest.json',status);start=time.monotonic();history=[];prehistory=[]
 def log(event,**kw):
  row=dict(event=event,time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**kw)
  with (run/'train.log').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
 schedule={(x['seed'],x['epoch']):x for x in read(ROOT/'audit/training_masks_and_orders.json')}
 try:
  data={s:FeatureDataset(cfg['seed'],s) for s in ('train','validation')}
  check(not set(data['train'].cohort.subject_id)&set(data['validation'].cohort.subject_id),'Patient leakage')
  check(len(data['train'])==5416 and len(data['validation'])==418,'Case count changed')
  seed_all(cfg['seed']);model=CMFAdapter(stage='contrastive').cuda().float()
  phase_counts={'contrastive':sum(p.numel() for p in model.parameters())};initial=state_digest(model)
  opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'],betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
  write(run/'initialization.json',dict(seed=cfg['seed'],contrastive_initial_state_sha256=initial,
   source_encoders_absent=True,feature_provenance={s:d.provenance for s,d in data.items()},
   newly_trained_source_encoders=0),True)
  torch.cuda.reset_peak_memory_stats();best=-math.inf;best_brier=math.inf;best_epoch=0;best_stage_epoch=0;bad=0
  pretrain_seconds=0.;supervised_start=None;transfer=None
  for global_epoch in range(1,cfg['max_epochs']+1):
   stage='contrastive' if global_epoch<=cfg['pretrain_epochs'] else 'supervised'
   stage_epoch=global_epoch if stage=='contrastive' else global_epoch-cfg['pretrain_epochs']
   if stage=='supervised' and stage_epoch==1:
    pretrain_seconds=time.monotonic()-start
    previous={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    pre_digest=state_digest(model);del model,opt
    seed_all(cfg['seed']);model=CMFAdapter(stage='supervised').cuda().float()
    new_init=state_digest(model)
    transfer=model.load_contrastive_state_dict(previous)
    phase_counts['supervised']=sum(p.numel() for p in model.parameters())
    write(run/'stage_transfer.json',dict(source='pretrain_last.ckpt',source_sha256=sha(run/'pretrain_last.ckpt'),
     pretraining_state_sha256=pre_digest,supervised_fresh_initialization_sha256=new_init,
     supervised_transferred_initialization_sha256=state_digest(model),transfer_details=transfer,
     new_classifier=True,pretraining_projector_discarded=True,pretraining_loss_parameters_discarded=True,
     rng_policy='reseed same registered seed before constructing supervised model',
     optimizer_reset=True,training_phase_parameters=phase_counts),True)
    del previous
    opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'],betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=cfg['scheduler_factor'],patience=cfg['scheduler_patience'])
    supervised_start=time.monotonic()
   es=time.monotonic();model.train();sums={};seen=[];maxnorm=0.;batch_rows=[]
   entry=schedule[(cfg['seed'],global_epoch)];mp=ROOT/entry['path'];check(sha(mp)==entry['sha256'],'Reference mask registry changed')
   reference_masks=np.load(mp,allow_pickle=False)
   check(reference_masks.shape==(len(data['train']),3) and reference_masks.dtype==np.bool_,'Invalid reference mask file')
   # The following allocation is audited, NOT used to pretend SMD was full50 sampling.
   loader=DataLoader(data['train'],batch_size=cfg['batch_size'],shuffle=True,
    generator=torch.Generator().manual_seed(cfg['seed']+global_epoch*100003),num_workers=0,drop_last=False)
   active=list(model.named_parameters())
   for batch_no,batch in enumerate(loader,1):
    pause_if_requested(run,dict(stage=stage,epoch=global_epoch,batch=batch_no))
    ids=batch['row'];seen.extend(ids.tolist());features={m:batch[m].cuda() for m in MODALITIES};y=batch['label'].cuda()
    opt.zero_grad(set_to_none=True);terms=model.loss_terms(features,y)
    for k,v in terms.items():check(v.ndim==0 and torch.isfinite(v).item(),'Nonfinite/nonscalar loss: '+k)
    terms['total'].backward()
    for name,p in active:
     check(p.grad is not None,'Disconnected active gradient '+name)
     check(torch.isfinite(p.grad).all().item(),'Nonfinite gradient '+name)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
    maxnorm=max(maxnorm,float(norm));opt.step()
    check(all(torch.isfinite(p).all().item() for _,p in active),'Nonfinite updated parameter')
    vals={k:float(v.detach()) for k,v in terms.items()}
    for k,v in vals.items():sums[k]=sums.get(k,0.)+v*len(ids)
    batch_rows.append(dict(stage=stage,epoch=global_epoch,stage_epoch=stage_epoch,batch=batch_no,
      admissions=len(ids),views=7*len(ids),gradient_norm=float(norm),**vals))
    if batch_no%100==0:
     live=dict(status='RUNNING',stage=stage,epoch=global_epoch,stage_epoch=stage_epoch,batch=batch_no,total_batches=len(loader),pid=os.getpid())
     write(run/'live_status.json',live);print(json.dumps(dict(run=cfg['run_id'],**live)),flush=True)
   oh=hashlib.sha256(np.asarray(seen,np.int64).tobytes()).hexdigest()
   check(sorted(seen)==list(range(len(data['train']))) and oh==entry['order_sha256'],'Coverage/shuffle mismatch')
   row=dict(stage=stage,epoch=global_epoch,stage_epoch=stage_epoch,train_loss=sums['total']/len(seen),
    loss_components={k:v/len(seen) for k,v in sums.items()},lr=opt.param_groups[0]['lr'],gradient_norm_max=maxnorm,
    reference_full50_mask_file_sha256=sha(mp),reference_full50_mask_counts=entry['counts'],
    reference_full50_mask_used_for_training=False,effective_mask_counts={c:len(seen) for c in COMBINATIONS},
    order_sha256=oh,original_admissions_seen=len(seen),training_views=7*len(seen),batches=len(batch_rows))
   if stage=='contrastive':
    row.update(validation_evaluated=False,checkpoint_rule='fixed epoch10 endpoint; no disease AP or contrastive validation selection')
   else:
    met,sel,_=evaluate(model,data['validation'],cfg)
    improved=sel['AUPRC']>best or (sel['AUPRC']==best and sel['Brier']<best_brier)
    if improved:best,best_brier,best_epoch,best_stage_epoch,bad=sel['AUPRC'],sel['Brier'],global_epoch,stage_epoch,0
    else:bad+=1
    row.update(validation=met,selection=sel,best_epoch=best_epoch,best_stage_epoch=best_stage_epoch,
     train_bce_macro=sum(sums['bce_'+c] for c in COMBINATIONS)/(7*len(seen)))
    sched.step(sel['AUPRC'])
   row['seconds']=time.monotonic()-es;history.append(row)
   if stage=='contrastive':prehistory.append(row)
   write(run/'history.json',history);log('epoch',**row)
   with (run/'batch_losses.jsonl').open('a',encoding='utf-8') as f:
    for r in batch_rows:f.write(json.dumps(r,allow_nan=False)+'\n')
   state=dict(model=model.state_dict(),config=cfg,stage=stage,epoch=global_epoch,stage_epoch=stage_epoch,
    best_epoch=best_epoch,best_stage_epoch=best_stage_epoch,best=best if math.isfinite(best) else None,
    optimizer=opt.state_dict(),scheduler=None if stage=='contrastive' else sched.state_dict(),
    torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),
    python_rng=random.getstate(),training_lock_sha256=lock_hash,test_access=False,supplementary_access=False)
   if stage=='supervised':state.update(validation=met,selection=sel)
   save_state(run,'pretrain_last.ckpt' if stage=='contrastive' else 'last.ckpt',state)
   if stage=='supervised' and improved:save_state(run,'best.ckpt',state)
   print(json.dumps(dict(event='epoch_complete',run=cfg['run_id'],stage=stage,epoch=global_epoch,
    loss=row['train_loss'],best_epoch=best_epoch,selection=row.get('selection'),seconds=row['seconds'])),flush=True)
   if stage=='supervised' and stage_epoch>=cfg['min_epochs'] and bad>=cfg['patience']:break
  check(len(prehistory)==cfg['pretrain_epochs'] and len(history)<=50,'Two-stage total budget violation')
  state=torch.load(run/'best.ckpt',map_location='cpu',weights_only=False)
  check(state['config']==cfg and state['training_lock_sha256']==lock_hash,'Best config/lock mismatch')
  model.load_state_dict(state['model'],strict=True);met,sel,logs=evaluate(model,data['validation'],cfg)
  check(abs(sel['AUPRC']-best)<1e-12 and abs(sel['Brier']-best_brier)<1e-7,'Selected checkpoint replay mismatch')
  tables=[]
  for code,z in logs.items():
   t=data['validation'].cohort[['subject_id','hadm_id','sample_id_hash','hospital_expire_flag']].copy().rename(columns={'hospital_expire_flag':'label'})
   t['logit']=z;t['probability']=expit(z.astype(np.float64));t['mask']=code;t['seed']=cfg['seed'];t['model']='cmf_smd';t['split']='validation';tables.append(t)
  pd.concat(tables,ignore_index=True).to_parquet(run/'validation_predictions.parquet',index=False)
  write(run/'metrics.json',dict(validation=met,selection=sel,best_epoch=best_epoch,best_stage_epoch=best_stage_epoch,
   epochs=len(history),pretraining_epochs=len(prehistory),supervised_epochs=len(history)-len(prehistory),
   seconds=time.monotonic()-start,pretraining_seconds=pretrain_seconds,supervised_seconds=time.monotonic()-supervised_start,
   trainable_parameters=phase_counts['supervised'],training_phase_parameters=phase_counts,
   frozen_encoder_parameters=30457056,source_classifier_heads_used=False,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
   new_fusion_checkpoints_per_seed=1,pretraining_checkpoints_saved_per_seed=1,
   pretraining_checkpoint_required_at_inference=False,prior_source_expert_checkpoint_bank=3,
   total_training_views=sum(r['training_views'] for r in history),
   full50_allocation_checked=True,full50_actual_supervision=False,test_access=False,supplementary_access=False),True)
  verify_lock();write(run/'live_status.json',dict(status='COMPLETE',epoch=len(history),best_epoch=best_epoch))
  status.update(status='COMPLETE',epochs=len(history),pretraining_epochs=len(prehistory),
   supervised_epochs=len(history)-len(prehistory),best_epoch=best_epoch,best_stage_epoch=best_stage_epoch,
   seconds=time.monotonic()-start,completed=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
   best_checkpoint_replay_passed=True,all_gradients_finite=True,
   artifacts={p.relative_to(run).as_posix():sha(p) for p in run.rglob('*') if p.is_file() and p.name!='run_manifest.json'})
  write(run/'run_manifest.json',status)
  del model,opt,sched,data;torch.cuda.empty_cache();return status
 except Exception as exc:
  status.update(status='FAILED_STOP',error=repr(exc),traceback=traceback.format_exc());write(run/'run_manifest.json',status);raise

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS);args=p.parse_args()
 configure();training_read_guard();plan=read(ROOT/'configs/cmf.json')
 for cfg in plan['configs']:
  if args.seed is None or cfg['seed']==args.seed:fit(cfg)
