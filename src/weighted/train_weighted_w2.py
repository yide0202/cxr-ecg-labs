"""S05 W2: five fixed full50 missing-aware Weighted fits; S07 completion gate required."""
import argparse,json,time,traceback,hashlib,sys
from pathlib import Path
import model_bridge as b
from weighted_w2_common import BASE,LOCKFILE,save_json,verify_lock,FrozenFeatures,fresh_model,evaluate,save_predictions
import numpy as np,torch
from torch.utils.data import DataLoader

def atomic_checkpoint(path,state):
 tmp=path.with_name(path.name+'.tmp');torch.save(state,tmp);tmp.replace(path)

def fit(cfg,lock,resume=False):
 run=BASE/'runs'/('w2_'+cfg['seed_label']);run.mkdir(parents=True,exist_ok=True)
 if (run/'COMPLETE.json').exists():
  done=b.read(run/'COMPLETE.json');b.check(b.sha(run/'best.ckpt')==done['best_checkpoint_sha256'],'Completed best changed');return done
 b.check(resume or not (run/'config.json').exists(),'Partial run present: use explicit --resume, never overwrite it')
 if (run/'config.json').exists():b.check(b.read(run/'config.json')==cfg,'Resume config differs')
 else:save_json(run/'config.json',cfg,exclusive=True)
 c=cfg['formal_base_config'];seed=cfg['seed'];model,init=fresh_model(cfg);data={s:FrozenFeatures(s,seed,lock) for s in ('train','validation')}
 b.check(not set(data['train'].cohort.subject_id)&set(data['validation'].cohort.subject_id),'Patient leakage')
 initial={'seed':seed,'fresh_formal_initial_state_sha256':init,'expected':cfg['expected_formal_initial_state_sha256'],'fusion_checkpoint_loaded':False,'teacher_loaded':False,'encoders_in_optimizer':False}
 if (run/'initialization.json').exists():b.check(b.read(run/'initialization.json')==initial,'Resume initialization differs')
 else:save_json(run/'initialization.json',initial,exclusive=True)
 optimizer=torch.optim.Adam([{'params':[p for p in model.parameters() if p.requires_grad],'lr':c['lr'],'name':'fusion'}],betas=tuple(c['betas']),weight_decay=c['weight_decay'])
 scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=c['scheduler_factor'],patience=c['scheduler_patience'])
 criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(c['pos_weight'],device='cuda'))
 history=[];best=-float('inf');best_brier=float('inf');best_epoch=0;bad=0;first_epoch=1
 if resume and (run/'last.ckpt').exists():
  last=torch.load(run/'last.ckpt',map_location='cuda',weights_only=False);b.check(last['config']==cfg and last['training_lock_sha256']==b.sha(LOCKFILE),'Resume lock mismatch')
  model.load_state_dict(last['model'],strict=True);optimizer.load_state_dict(last['optimizer']);scheduler.load_state_dict(last['scheduler'])
  history=last['history'];best=last['best'];best_brier=last['best_brier'];best_epoch=last['best_epoch'];bad=last['bad'];first_epoch=last['epoch']+1
  torch.set_rng_state(last['torch_rng'].cpu());torch.cuda.set_rng_state_all([t.cpu() for t in last['cuda_rng']]);np.random.set_state(last['numpy_rng'])
  import random;random.setstate(last['python_rng'])
 save_json(run/'environment.json',{'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'precision':'FP32','deterministic':torch.are_deterministic_algorithms_enabled(),'training_lock_sha256':b.sha(LOCKFILE),'gate':lock['execution_gate']})
 torch.cuda.reset_peak_memory_stats();schedule={(x['seed'],x['epoch']):x for x in lock['schedule']}
 stop_already=(first_epoch>c['min_epochs'] and bad>=c['patience'])
 for epoch in (() if stop_already else range(first_epoch,c['max_epochs']+1)):
  started=time.monotonic();model.train();entry=schedule[(seed,epoch)]
  masks=torch.from_numpy(np.load(entry['mask_path'],allow_pickle=False));expected_order=np.load(entry['order_path'],allow_pickle=False)
  generator=torch.Generator().manual_seed(seed+epoch*100003)
  loader=DataLoader(data['train'],batch_size=c['batch_size'],shuffle=True,generator=generator,num_workers=0,drop_last=False)
  sums=0.;total=0;maxgrad=0.;seen=[];weights=[]
  for batch in loader:
   idx=batch['row'];seen.extend(idx.tolist());features={m:batch[m].cuda() for m in b.MODALITIES};labels=batch['label'].cuda();mask=masks[idx].cuda()
   optimizer.zero_grad(set_to_none=True);logits=model(features,mask);b.check(logits.shape==labels.shape and torch.isfinite(logits).all(),'Malformed/nonfinite training logits')
   loss=criterion(logits,labels);b.check(torch.isfinite(loss),'Nonfinite W2 BCE');loss.backward()
   active=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
   for name,p in active:b.check(p.grad is not None,'Disconnected trainable gradient '+name)
   grad=torch.nn.utils.clip_grad_norm_([p for _,p in active],c['gradient_clip'],error_if_nonfinite=True);maxgrad=max(maxgrad,float(grad));optimizer.step()
   sums+=float(loss.detach())*len(idx);total+=len(idx);weights.append(model.last_weights.cpu().numpy())
  b.check(total==5416 and np.array_equal(np.asarray(seen,dtype=np.int64),expected_order),'Mask/shuffle case assignment differs')
  validation,selection,logs=evaluate(model,data['validation'],c['batch_size'])
  improved=selection['AUPRC']>best or (selection['AUPRC']==best and selection['Brier']<best_brier)
  if improved:best,best_brier,best_epoch,bad=selection['AUPRC'],selection['Brier'],epoch,0
  else:bad+=1
  row={'epoch':epoch,'train_loss':sums/total,'train_bce':sums/total,'consistency':0.,'teacher_loaded':False,'validation':validation,'selection':selection,'lr':[g['lr'] for g in optimizer.param_groups],
       'gradient_norm_max':maxgrad,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'frozen_encoders_absent_from_graph':True,'mask_counts':entry['counts'],'mask_file_sha256':entry['mask_file_sha256'],'order_sha256':hashlib.sha256(np.asarray(seen,dtype=np.int64).tobytes()).hexdigest(),'seconds':time.monotonic()-started,'mean_modality_weights':np.concatenate(weights).mean(0).tolist()}
  history.append(row);save_json(run/'history.json',history)
  with (run/'train.log').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
  scheduler.step(selection['AUPRC'])
  import random
  state={'model':model.state_dict(),'config':cfg,'epoch':epoch,'best_epoch':best_epoch,'best':best,'best_brier':best_brier,'bad':bad,'validation':validation,'selection':selection,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'history':history,'training_lock_sha256':b.sha(LOCKFILE),'initial_state_sha256':init}
  if improved:atomic_checkpoint(run/'best.ckpt',state)
  atomic_checkpoint(run/'last.ckpt',state)
  print(json.dumps({'seed':seed,'epoch':epoch,'validation_macro7_AUPRC':selection['AUPRC'],'best_epoch':best_epoch,'bad':bad}),flush=True)
  if epoch>=c['min_epochs'] and bad>=c['patience']:break
  if (BASE/'PAUSE_REQUESTED').exists():save_json(run/'PAUSED.json',{'epoch':epoch,'resume_exact_state_saved':True});return {'paused':True,'seed':seed}
 beststate=torch.load(run/'best.ckpt',map_location='cuda',weights_only=False);model.load_state_dict(beststate['model'],strict=True)
 validation,selection,logs=evaluate(model,data['validation'],c['batch_size'])
 b.check(abs(selection['AUPRC']-best)<1e-12 and abs(selection['Brier']-best_brier)<1e-7,'Best validation replay mismatch')
 save_predictions(run,data['validation'],cfg,logs)
 save_json(run/'validation_metrics.json',{'validation':validation,'selection':selection,'best_epoch':best_epoch})
 done={'status':'COMPLETE','seed':seed,'epochs':len(history),'best_epoch':best_epoch,'best_checkpoint_sha256':b.sha(run/'best.ckpt'),'last_checkpoint_sha256':b.sha(run/'last.ckpt'),'training_seconds':sum(x['seconds'] for x in history),'trainable_parameters':history[0]['trainable_parameters'],'teacher_loaded':False,'only_train_validation':True,'training_lock_sha256':b.sha(LOCKFILE),'peak_allocated_gpu_bytes':torch.cuda.max_memory_allocated(),'checkpoint':str(run/'best.ckpt'),'validation_predictions_sha256':b.sha(run/'validation_predictions.parquet')}
 save_json(run/'COMPLETE.json',done,exclusive=True);del model,optimizer,scheduler,data;torch.cuda.empty_cache();return done

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
 lock=verify_lock(require_gate=not args.verify_only)
 if args.verify_only:print(json.dumps({'status':'LOCK_VERIFIED_NOT_TRAINED','seeds':lock['seeds'],'gate_required_for_training':lock['required_gate']}));return
 b.check(torch.cuda.is_available(),'Fixed FP32 CUDA training requires CUDA');results=[]
 try:
  for rec in lock['configs']:
   b.check(b.sha(rec['path'])==rec['sha256'],'Config changed');done=fit(b.read(rec['path']),lock,args.resume);results.append(done)
   if done.get('paused'):return
  verify_lock(require_gate=True)
  save_json(BASE/'W2_ALL5_FROZEN.json',{'status':'FROZEN','runs':results,'training_lock_sha256':b.sha(LOCKFILE),'only_train_validation':True,'supplementary_evaluation_permitted_after_this_lock':True},exclusive=True)
  p=BASE/'W2_ALL5_FROZEN.json';p.with_suffix('.sha256').write_text(b.sha(p)+'  '+p.name+'\n',encoding='ascii')
 except Exception:
  save_json(BASE/'TRAINING_FAILURE.json',{'traceback':traceback.format_exc(),'completed_runs':results,'automatic_retry':False});raise
if __name__=='__main__':main()