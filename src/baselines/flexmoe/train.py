"""Single-stage formal-control matched training. No pretrained fusion or teacher.
All new fits start at epoch 1 and validate/step scheduler every epoch. Original
per-admission masks and sample shuffles are readonly reused. Imports perform no
clinical access or runtime writes. The only new method is the fixed Flex-MoE adapter.
"""
from runtime import *
import math,traceback
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader
from scipy.special import expit
from data import datasets,schedule_index,masks_for_epoch,train_loader,sanitize_features,curriculum_order
from evaluator import metrics

def make_model(cfg):
 check(cfg['model']=='flex_moe','Only the predeclared Flex-MoE adapter is accepted')
 from model import FlexAdapter
 model=FlexAdapter()
 check(plain(model.metadata()['config'])==cfg['adapter_config'],'Adapter metadata differs from fixed official-derived configuration')
 return model

def improved(selection,best,brier):return selection['AUPRC']>best or (selection['AUPRC']==best and selection['Brier']<brier)
def should_stop(epoch,bad,cfg):return epoch>=cfg['min_epochs'] and bad>=cfg['patience']
def validation_control(epoch,selection,best,best_brier,best_epoch,bad,scheduler,cfg):
 check(1<=epoch<=cfg['max_epochs'],'Invalid global validation epoch')
 better=improved(selection,best,best_brier)
 if better:best,best_brier,best_epoch,bad=selection['AUPRC'],selection['Brier'],epoch,0
 else:bad+=1
 scheduler.step(selection['AUPRC'])
 return dict(best=best,best_brier=best_brier,best_epoch=best_epoch,bad_epochs=bad,improved=better,stop=should_stop(epoch,bad,cfg))
def make_optimizer(model,cfg):return torch.optim.Adam(model.parameters(),lr=cfg['lr'],betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
def make_scheduler(opt,cfg):return torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode=cfg['scheduler_mode'],factor=cfg['scheduler_factor'],patience=cfg['scheduler_patience'])

def plain(x):
 if isinstance(x,torch.Tensor):check(x.numel()==1,'Metadata tensor must be scalar');return plain(x.detach().cpu().item())
 if isinstance(x,np.generic):return plain(x.item())
 if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [plain(v) for v in x]
 if isinstance(x,float):check(math.isfinite(x),'Nonfinite adapter metadata')
 if x is None or isinstance(x,(str,int,float,bool)):return x
 raise TypeError('Unsupported metadata '+str(type(x)))

def active_parameters(model,meta=None,model_name=None,mask=None):
 named=dict(model.named_parameters());trainable={n for n,p in named.items() if p.requires_grad}
 if mask is None:return [(n,p) for n,p in named.items() if p.requires_grad]
 declared=tuple(model.active_parameter_names(mask));expected_inactive=set()
 if bool(mask.all().item()):expected_inactive.add('missing_bank')
 for i,mod in enumerate(MODALITIES):
  if not bool(mask[:,i].any().item()):expected_inactive.update(n for n in trainable if n.startswith('encoders.'+mod+'.'))
 expected_inactive &= trainable
 check(len(set(declared))==len(declared),'Duplicate active parameter declaration')
 check(set(declared)==trainable-expected_inactive,'Unexpected inactive Flex parameter; only absent whole-batch patch encoders or all-complete missing bank are allowed')
 if meta is not None:meta['inactive_parameter_names']=sorted(expected_inactive)
 return [(n,named[n]) for n in declared]

def finite_tensors(named,description):
 # Same per-tensor finite checks as v2, consolidated into one host synchronization.
 check(bool(named),'No tensors supplied to finite check')
 flags=torch.stack([torch.isfinite(x).all() for _,x in named])
 if not bool(flags.all().item()):
  failed=[n for (n,_),ok in zip(named,flags.detach().cpu().tolist()) if not ok]
  raise RuntimeError(description+': '+','.join(failed))

def finite_gradient_check(active):
 absent=[n for n,p in active if p.grad is None];check(not absent,'Disconnected active gradient: '+','.join(absent))
 finite_tensors([(n,p.grad) for n,p in active],'Nonfinite active gradient')

def execute_batch(model,opt,features,labels,mask,model_name,gradient_clip):
 check(model_name=='flex_moe','Unexpected model in Flex training')
 features=sanitize_features(features,mask);opt.zero_grad(set_to_none=True)
 total,terms=model.loss_batch(features,mask,labels,pos_weight=1.0)
 check('total' in terms and terms['total'] is total and all(isinstance(x,torch.Tensor) and x.ndim==0 for x in terms.values()),'All Flex loss terms must be scalar tensors with the returned total')
 finite_tensors(list(terms.items()),'Nonfinite objective');meta=plain(model.last_loss_metadata)
 check(meta.get('supervised_views_per_case')==1 and meta.get('auxiliary_hidden_raw_views')==0 and meta.get('raw_missing_features_encoded') is False,'Primary input or single supervised-view rule changed')
 check(meta.get('router_weight')==0.01 and not meta.get('skip_optimizer_step',False),'Official gate coefficient or optimizer-step rule changed')
 active=active_parameters(model,meta,model_name,mask);total.backward();finite_gradient_check(active)
 inactive={n for n in meta['inactive_parameter_names']}
 check(all(p.grad is None for n,p in model.named_parameters() if n in inactive),'Inactive branch unexpectedly received a gradient')
 norm=float(torch.nn.utils.clip_grad_norm_([x for _,x in active],gradient_clip,error_if_nonfinite=True));opt.step();finite_tensors(list(model.named_parameters()),'Nonfinite parameter after optimizer step')
 vals=dict(zip(terms,torch.stack([v.detach() for v in terms.values()]).cpu().tolist()))
 return dict(loss=vals,method_metadata=meta,gradient_norm_before_clip=norm,
  active_parameter_names_sha256=hashlib.sha256('\n'.join(n for n,p in active).encode()).hexdigest(),active_parameter_count=sum(p.numel() for _,p in active),optimizer_step=True,features_sanitized_before_adapter=True)

def pause_if_requested(run,phase):
 flag=ROOT/'controls/flex_pause.request'
 if flag.exists():
  write(run/'live_status.json',dict(status='PAUSED_IN_PROCESS',pid=os.getpid(),**phase));print(json.dumps(dict(event='PAUSED_IN_PROCESS',run=run.name,**phase)),flush=True)
  while flag.exists():time.sleep(1)
  print(json.dumps(dict(event='RESUMED_IN_PROCESS',run=run.name,**phase)),flush=True)
def save_state(run,name,value):
 p=run/name;temp=p.with_suffix(p.suffix+'.tmp');torch.save(value,temp);temp.replace(p)

def evaluate(model,data,cfg):
 check(data.split=='validation','Only validation may control training');model.eval();logits={c:np.full(len(data),np.nan,np.float32) for c in COMBINATIONS};seen=[]
 with torch.no_grad():
  # No explicit validation generator: matches the original trainer RNG behavior.
  for b in DataLoader(data,batch_size=cfg['batch_size'],shuffle=False,num_workers=0,drop_last=False):
   ids=b['row'].numpy();seen.extend(ids.tolist());features={m:b[m].cuda() for m in MODALITIES}
   for code in COMBINATIONS:
    mask=torch.tensor([[x=='1' for x in code]],dtype=torch.bool,device='cuda').expand(len(ids),-1);z=model(sanitize_features(features,mask),mask)
    check(z.shape==(len(ids),) and z.dtype==torch.float32 and bool(torch.isfinite(z).all().item()),'Invalid validation logits');logits[code][ids]=z.cpu().numpy()
 check(seen==list(range(len(data))),'Validation case order/coverage changed')
 met={c:metrics(data.labels.numpy(),z) for c,z in logits.items()};selection={k:float(np.mean([met[c][k] for c in COMBINATIONS])) for k in ('AUPRC','Brier','loss')}
 check(all(math.isfinite(x) for x in selection.values()),'Invalid validation control metric');return met,selection,logits

def sum_metadata(history):
 out={}
 for row in history:
  for k,v in row['method_metadata_count_sums'].items():out[k]=out.get(k,0)+v
 return out

def fit(cfg):
 require_training_guard();lock,lock_hash=verify_lock();plan=read(SOURCE_ROOT/'configs/training.json');validate_plan(plan);check(cfg in plan['configs'],'Run was not predeclared');validate_config(cfg)
 run=output(f"runs/{cfg['model']}/{cfg['run_id']}");check(not run.exists(),'No overwrite or implicit retry: '+str(run));run.mkdir(parents=True);write(run/'config.json',cfg,True);write(run/'config.yaml',cfg,True)
 status=dict(status='RUNNING',model=cfg['model'],run_id=cfg['run_id'],seed=cfg['seed'],single_stage=True,first_validation_epoch=1,started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),training_lock_sha256=lock_hash,test_read=False,supplementary_read=False,source_encoders_trained=False,old_results_modified=False)
 write(run/'run_manifest.json',status);started=time.monotonic();history=[]
 def log(event,**kw):
  with (run/'train.log').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(event=event,time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**kw),allow_nan=False)+'\n')
 try:
  data=datasets(cfg['seed']);schedule=schedule_index();seed_all(cfg['seed']);model=make_model(cfg).cuda().float();opt=make_optimizer(model,cfg);scheduler=make_scheduler(opt,cfg);opt_identity=id(opt)
  trainable_count=sum(p.numel() for p in model.parameters() if p.requires_grad);total_count=sum(p.numel() for p in model.parameters())
  check(state_digest(model)==REFERENCE_INITIALIZATIONS[str(cfg['seed'])]['model_state_sha256'],'Random initialization does not match original run')
  write(run/'initialization.json',dict(seed=cfg['seed'],model_state_sha256=state_digest(model),random_initialization=True,pretrained_fusion_loaded=False,teacher_loaded=False,source_encoders_absent=True,
   adapter_metadata=plain(model.metadata()),adapter_fixed_config_sha256=sha(SOURCE_ROOT/'configs/model.json'),total_adapter_parameters=total_count,trainable_parameters=trainable_count,initial_active_parameter_names=[n for n,p in active_parameters(model)],feature_provenance={s:d.provenance for s,d in data.items()},optimizer_contains_all_parameters=True),True)
  write(run/'environment.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),precision='FP32',deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),command=[sys.executable,*sys.argv],
   engineering_changes='Per-tensor finite flags consolidated to one host synchronization; primary counts computed from unchanged CPU masks; loss log copied as one detached scalar vector. Forward/loss/gradient arithmetic and RNG unchanged.'),True)
  torch.cuda.reset_peak_memory_stats();best=-math.inf;best_brier=math.inf;best_epoch=0;bad=0
  for epoch in range(1,cfg['max_epochs']+1):
   check(id(opt)==opt_identity,'Single-stage optimizer was replaced');t=time.monotonic();model.train();masks,entry=masks_for_epoch(schedule,cfg['seed'],epoch,len(data['train']));loader=train_loader(data['train'],cfg['seed'],epoch,cfg['batch_size'],masks=masks)
   seen=[];sums={};metadata_counts={};primary_counts=np.zeros(7,np.int64);batchrows=[];maxnorm=0.;active_min=total_count;active_max=0
   for batch_no,b in enumerate(loader,1):
    pause_if_requested(run,dict(epoch=epoch,batch=batch_no));ids=b['row'];seen.extend(ids.tolist());mask_cpu=masks[ids];mask=mask_cpu.cuda();features={m:b[m].cuda() for m in MODALITIES};labels=b['label'].cuda()
    result=execute_batch(model,opt,features,labels,mask,cfg['model'],cfg['gradient_clip']);counts=[int((mask_cpu.numpy()==np.array([v=='1' for v in c])).all(1).sum()) for c in COMBINATIONS];primary_counts+=counts
    for k,v in result['loss'].items():sums[k]=sums.get(k,0.)+v*len(ids)
    methodmeta=result['method_metadata']
    countitems={'supervised_case_views':len(ids),'auxiliary_hidden_raw_views':methodmeta['auxiliary_hidden_raw_views'],'gate_forward_calls':sum(methodmeta['gate_calls_per_forward'])}
    countitems.update({'patch_encoded_rows_'+m:methodmeta['patch_encoded_rows'][m] for m in MODALITIES})
    for k,v in countitems.items():metadata_counts[k]=metadata_counts.get(k,0)+v
    maxnorm=max(maxnorm,result['gradient_norm_before_clip']);active_min=min(active_min,result['active_parameter_count']);active_max=max(active_max,result['active_parameter_count'])
    batchrows.append(dict(epoch=epoch,batch=batch_no,admissions=len(ids),primary_mask_counts=counts,**result))
    if batch_no%100==0:
     live=dict(status='RUNNING',pid=os.getpid(),single_stage=True,epoch=epoch,batch=batch_no,total_batches=len(loader));write(run/'live_status.json',live);print(json.dumps(dict(run=cfg['run_id'],**live)),flush=True)
   order=hashlib.sha256(np.asarray(seen,dtype=np.int64).tobytes()).hexdigest()
   expected_order_sha256=hashlib.sha256(np.asarray(curriculum_order(masks),dtype=np.int64).tobytes()).hexdigest() if epoch<=5 else entry['order_sha256']
   check(sorted(seen)==list(range(len(data['train']))) and order==expected_order_sha256,'Actual training case order differs from registered curriculum/shuffle');check(primary_counts.tolist()==entry['counts'],'Actual primary mask counts differ')
   row=dict(epoch=epoch,single_stage=True,train_loss=sums['total']/len(seen),loss_components={k:v/len(seen) for k,v in sums.items()},aggregation='online batch scalar times real admission count divided by epoch admissions; detailed method auxiliary weighting preserved in batch metadata',
    original_admissions_seen=len(seen),batches=len(batchrows),optimizer_steps=len(batchrows),primary_mask_counts=primary_counts.tolist(),primary_mask_sha256=entry['mask_sha256'],primary_mask_file_sha256=entry['sha256'],primary_mask_path=str(ASSET_ROOT/entry['path']),order_sha256=order,original_shuffled_order_sha256=entry['order_sha256'],order_policy='stable_available_count_desc' if epoch<=5 else 'original_shuffle',actual_primary_masks_used=True,mask_original_existing_file=entry['matched_existing_file'],
    method_metadata_count_sums=metadata_counts,gradient_norm_max=maxnorm,batch_active_parameters_min=active_min,batch_active_parameters_max=active_max,lr=[g['lr'] for g in opt.param_groups])
   met,selection,_=evaluate(model,data['validation'],cfg);control=validation_control(epoch,selection,best,best_brier,best_epoch,bad,scheduler,cfg)
   best,best_brier,best_epoch,bad,better=control['best'],control['best_brier'],control['best_epoch'],control['bad_epochs'],control['improved']
   row.update(validation_evaluated=True,validation=met,selection=selection,best_epoch=best_epoch,bad_epochs=bad);row['lr_after_scheduler']=[g['lr'] for g in opt.param_groups];row['seconds']=time.monotonic()-t
   history.append(row);write(run/'history.json',history);log('epoch',**row)
   with (run/'batch_losses.jsonl').open('a',encoding='utf-8') as f:
    for rec in batchrows:f.write(json.dumps(rec,allow_nan=False)+'\n')
   state=dict(model=model.state_dict(),config=cfg,stage='single_stage',single_stage=True,epoch=epoch,best_epoch=best_epoch,best=best,best_brier=best_brier,bad_epochs=bad,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),validation=met,selection=selection,
    torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),training_lock_sha256=lock_hash,test_access=False,supplementary_access=False)
   save_state(run,'last.ckpt',state)
   if better:save_state(run,'best.ckpt',state)
   print(json.dumps(dict(event='epoch_complete',run=cfg['run_id'],single_stage=True,epoch=epoch,best_epoch=best_epoch,selection=selection,seconds=row['seconds'])),flush=True)
   if control['stop']:break
  check(len(history)<=50 and all(x['validation_evaluated'] for x in history) and history[0]['epoch']==1,'Single-stage epoch1 control not respected')
  ck=torch.load(run/'best.ckpt',map_location='cpu',weights_only=False);check(ck['config']==cfg and ck['training_lock_sha256']==lock_hash and ck['stage']=='single_stage','Selected checkpoint identity mismatch')
  model.load_state_dict(ck['model'],strict=True);met,selection,logits=evaluate(model,data['validation'],cfg);check(abs(selection['AUPRC']-best)<1e-12 and abs(selection['Brier']-best_brier)<1e-7,'Best checkpoint replay mismatch')
  tables=[]
  for code,z in logits.items():
   frame=data['validation'].cohort[['subject_id','hadm_id','sample_id_hash','hospital_expire_flag']].rename(columns={'hospital_expire_flag':'label'}).copy();frame['seed']=cfg['seed'];frame['model']=cfg['model'];frame['mask']=code;frame['split']='validation';frame['logit']=z;frame['probability']=expit(z.astype(np.float64));tables.append(frame)
  pd.concat(tables,ignore_index=True).to_parquet(run/'validation_predictions.parquet',index=False)
  write(run/'metrics.json',dict(validation=met,selection=selection,epochs=len(history),best_epoch=best_epoch,seconds=time.monotonic()-started,single_stage=True,first_validation_epoch=1,
   total_adapter_parameters=total_count,trainable_parameters=trainable_count,batch_active_parameters_min=min(x['batch_active_parameters_min'] for x in history),batch_active_parameters_max=max(x['batch_active_parameters_max'] for x in history),
   frozen_encoder_parameters=30457056,peak_gpu_bytes=torch.cuda.max_memory_allocated(),source_encoders_trained=False,teacher_used=False,pretraining_epochs=0,optimizer_resets=0,skipped_optimizer_steps=0,
   primary_mask_assignments=sum(x['original_admissions_seen'] for x in history),primary_supervised_case_views=sum(x['original_admissions_seen'] for x in history),optimizer_steps=sum(x['optimizer_steps'] for x in history),auxiliary_counts=sum_metadata(history),new_fusion_checkpoints_per_seed=1,test_access=False,supplementary_access=False),True)
  verify_lock();write(run/'live_status.json',dict(status='COMPLETE',epoch=len(history),best_epoch=best_epoch,single_stage=True))
  status.update(status='COMPLETE',epochs=len(history),best_epoch=best_epoch,seconds=time.monotonic()-started,completed=time.strftime('%Y-%m-%dT%H:%M:%S%z'),best_checkpoint_replay_passed=True,all_gradients_finite=True,validation_every_epoch_from1=True,optimizer_resets=0,
   artifacts={p.relative_to(run).as_posix():sha(p) for p in run.rglob('*') if p.is_file() and p.name!='run_manifest.json'})
  write(run/'run_manifest.json',status);del model,opt,data;torch.cuda.empty_cache();return status
 except Exception as exc:
  status.update(status='FAILED_STOP',error=repr(exc),traceback=traceback.format_exc());write(run/'run_manifest.json',status);raise

def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS);p.add_argument('--seed',type=int,choices=SEEDS);args=p.parse_args()
 configure();check(LOCK.is_file(),'Pre-fit plan lock is required');lock=read(LOCK);install_training_guard(lock);verify_lock();configs=validate_plan(read(SOURCE_ROOT/'configs/training.json'))
 for cfg in configs:
  if (args.model is None or args.model==cfg['model']) and (args.seed is None or args.seed==cfg['seed']):fit(cfg)
if __name__=='__main__':main()
