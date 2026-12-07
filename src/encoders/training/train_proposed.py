"""U12 ordered training/search. Train/validation only until step98 test lock.

Official Adam/ReduceLROnPlateau/BCE/gradient clipping plus existing Trainer
checkpoint/RNG/log lifecycle. The task adaptation is whole-modality dropout,
seven-view macro validation and optional stopped full-reference supervision.
"""
import argparse, collections, copy, json, math, platform, shutil, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from src.training.fusion_locked import ROOT,CFG,AUD,RUN,PLAN,plan,read,rel,once,require,accept,digest,check_hashes,config_for,folder_for,lock_code
from src.models.masked_transformer import ProposedModel
from src.models.projection_heads import MODALITIES
from src.data.complete_feature_cache import make_feature_loader,cache_path
from src.data.modality_dropout import ModalityDropout
from src.data.mask_generator import COMBINATIONS,combination_masks
from src.data.tri_modal_dataset import sample_hash
from src.training.trainer import Trainer,move_batch,write_json
from src.evaluation.evaluator import binary_metrics
from src.utils.seed import seed_everything

METRICS=('AUPRC','AUROC','Brier','loss','F1','Sensitivity','Specificity')

def check_code(stage):
    lock=read(CFG/f'step{stage}_code_lock.json')
    if lock['plan_sha256']!=digest(PLAN): raise ValueError('Plan changed')
    check_hashes(lock['sources']);return lock

def reconcile_views(frame,cohort,split):
    expected={sample_hash(s):int(y) for s,y in zip(cohort.sample_id,cohort.hospital_expire_flag)}
    if len(frame)!=7*len(expected) or frame.duplicated(['sample_id_hash','modality_mask']).any():
        raise ValueError('Wrong prediction coverage')
    for c in COMBINATIONS:
        f=frame[frame.modality_mask.eq(c)]
        if set(f.sample_id_hash)!=set(expected) or len(f)!=len(expected): raise ValueError('Combination coverage mismatch')
        if any(expected[k]!=y for k,y in zip(f.sample_id_hash,f.label)): raise ValueError('Label mismatch')
    if set(frame.split)!={split}: raise ValueError('Split mismatch')

@torch.inference_mode()
def evaluate_seven(model,loader,config,*,save_predictions=False):
    if loader.dataset.split not in ('train','validation'): raise ValueError('No test access in U12 selection evaluator')
    model.eval();records={c:[] for c in COMBINATIONS};all_logits={c:[] for c in COMBINATIONS}
    for original in loader:
        batch=move_batch(original,'cuda');keys=original['sample_id_hash'];labels=original['label'].int().tolist()
        for c in COMBINATIONS:
            current=dict(batch)
            current['availability_mask']=torch.as_tensor(combination_masks(keys,c,seed=config['seed']),device='cuda')
            z=model(current).detach().double().cpu()
            if z.shape!=(len(keys),) or not torch.isfinite(z).all(): raise FloatingPointError('Invalid seven-view logits')
            prob=torch.sigmoid(z).numpy();all_logits[c].extend(z.tolist())
            for key,y,p in zip(keys,labels,prob):
                records[c].append({'sample_id_hash':key,'label':int(y),'probability':float(p),
                    'modality_mask':c,'model_id':config['run_id'],'seed':config['seed'],'split':loader.dataset.split})
    by={};frames=[]
    for c in COMBINATIONS:
        f=pd.DataFrame(records[c]);frames.append(f)
        by[c]=binary_metrics(f.label.to_numpy(),f.probability.to_numpy(),logits=all_logits[c],threshold=.5)
    frame=pd.concat(frames,ignore_index=True);reconcile_views(frame,loader.dataset.cohort,loader.dataset.split)
    macro={metric:float(np.mean([by[c][metric] for c in COMBINATIONS])) for metric in METRICS}
    macro.update(n=len(loader.dataset),positives=by['111']['positives'],prevalence=by['111']['prevalence'],
        combinations=by,aggregation='equal mean of seven per-combination metrics; not pooled duplicated labels')
    return macro,frame if save_predictions else None

class ProposedTrainer(Trainer):
    def __init__(self,*args,dropout,teacher_targets=None,**kwargs):
        super().__init__(*args,**kwargs);self.modality_dropout=dropout;self.teacher_targets=teacher_targets

    def train_epoch(self,loader,epoch,prepare_epoch=None):
        self.model.train();self.model.prepare_epoch(epoch)
        masks=self.modality_dropout.set_epoch(loader.dataset.keys,epoch)
        counts=collections.Counter(''.join(str(int(x)) for x in row) for row in masks)
        seen=[];n=0;loss_sum=0.;bce_sum=0.;cons_sum=0.;largest=0.;partial_count=0
        for number,raw in enumerate(loader,1):
            if set(raw['split'])!={'train'}: raise ValueError('Non-train sample in optimizer')
            if len(set(raw['sample_id_hash']))!=len(raw['sample_id_hash']): raise ValueError('Duplicate training batch key')
            seen.extend(raw['sample_id_hash']);batch=self.modality_dropout(move_batch(raw,self.device))
            y=batch['label'].float();self.optimizer.zero_grad(set_to_none=True)
            logits=self.model(batch)
            if logits.shape!=y.shape or not bool(((y==0)|(y==1)).all()): raise ValueError('Label shape/value mismatch')
            bce=self.criterion(logits,y);cons=logits.sum()*0
            if self.config['lambda_cons']>0:
                from src.training.consistency_loss import consistency_loss
                target=torch.tensor([self.teacher_targets[k] for k in raw['sample_id_hash']],device=self.device,dtype=torch.float32)
                cons=consistency_loss(logits,target,batch['availability_mask'],kind=self.config['consistency_kind'])
            loss=bce+self.config['lambda_cons']*cons
            if not bool(torch.isfinite(torch.stack([bce,cons,loss])).all()): raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad],
                self.config['gradient_clip_norm'],error_if_nonfinite=True)
            if not math.isfinite(float(grad)) or float(grad)<=0: raise FloatingPointError('Invalid/zero gradient')
            self.optimizer.step();largest=max(largest,float(grad))
            size=len(y);n+=size;loss_sum+=float(loss.detach())*size;bce_sum+=float(bce.detach())*size;cons_sum+=float(cons.detach())*size
            partial_count+=int((~batch['availability_mask'].all(1)).sum())
            if number%100==0: self.log('train_progress',epoch=epoch,batches=number,samples=n,loss=loss_sum/n)
        if n!=len(loader.dataset) or len(set(seen))!=n or set(seen)!=set(loader.dataset.keys):
            raise ValueError('Training coverage lost or duplicated')
        if any(p.grad is not None for p in self.model.encoders.parameters()): raise ValueError('Frozen encoder received gradient')
        return {'train_loss':loss_sum/n,'train_BCE':bce_sum/n,'train_consistency':cons_sum/n,
            'train_samples':n,'combination_counts':{c:counts[c] for c in COMBINATIONS},
            'partial_samples':partial_count,'max_preclip_grad_norm':largest,'amp_skips':0}

    def fit(self,train_loader,val_loader):
        if (self.run_dir/'last.ckpt').exists(): raise FileExistsError('Existing run is never overwritten')
        for epoch in range(1,self.config['max_epochs']+1):
            start=time.perf_counter();training=self.train_epoch(train_loader,epoch)
            metrics,_=evaluate_seven(self.model,val_loader,self.config)
            score=metrics['AUPRC']
            if not math.isfinite(score): raise ValueError('Undefined validation macro AUPRC')
            improved=score>self.best+self.config['min_delta']
            if improved: self.best,self.best_epoch,self.bad_epochs=score,epoch,0
            else: self.bad_epochs+=1
            # Both scheduler and checkpoint selection use the SAME validation score.
            self.scheduler.step(score)
            row={'epoch':epoch,'seconds':time.perf_counter()-start,**training,'validation':metrics,
                'learning_rates':[g['lr'] for g in self.optimizer.param_groups],
                'best_epoch':self.best_epoch,'improved':improved}
            self.history.append(row);self.log('epoch_complete',**row)
            if improved: self.save('best.ckpt',epoch)
            self.save('last.ckpt',epoch);write_json(self.run_dir/'history.json',self.history)
            if epoch>=self.config['min_epochs'] and self.bad_epochs>=self.config['patience']:
                self.log('early_stopping',epoch=epoch,best_epoch=self.best_epoch);break
        state=torch.load(self.run_dir/'best.ckpt',map_location='cpu',weights_only=False)
        self.model.load_state_dict(state['model'],strict=True)
        return self.history

def teacher_targets():
    info=read(RUN/'teacher_targets/manifest.json');p=plan()
    if info['teacher_checkpoint_sha256']!=p['teacher']['checkpoint_sha256'] or info['plan_sha256']!=digest(PLAN):
        raise ValueError('Teacher target version mismatch')
    if digest(RUN/'teacher_targets/train_predictions.parquet')!=info['predictions_sha256']: raise ValueError('Teacher targets changed')
    frame=pd.read_parquet(RUN/'teacher_targets/train_predictions.parquet')
    if set(frame.split)!={'train'} or set(frame.modality_mask)!={'111'} or not frame.sample_id_hash.is_unique:
        raise ValueError('Wrong teacher target keys/split')
    return dict(zip(frame.sample_id_hash,frame.probability))

def verify_run(config):
    folder=folder_for(config);m=read(folder/'run_manifest.json')
    if m['status']!='COMPLETE' or m['plan_sha256']!=digest(PLAN) or read(folder/'config.json')!=config:
        raise ValueError('Run incomplete/changed')
    if digest(folder/'config.json')!=m['configuration_sha256']: raise ValueError('Config changed')
    check_hashes({rel(folder/n):h for n,h in m['artifacts'].items()})
    return m

def train_one(candidate,number,stage):
    if stage==95:
        require(94)
        if candidate!='p00_base' or number!=1: raise ValueError('Step95 only base seed01')
    elif stage==97:
        require(96)
        if number!=1: raise ValueError('Step97 only registered search seed01')
    elif stage==98:
        require(97);lock=read(CFG/'proposed_selection_lock.json')
        if candidate!=lock['selected_candidate'] or number not in (2,3,4,5): raise ValueError('Unselected final configuration')
    else: raise ValueError('Wrong stage')
    code_stage=95 if stage==95 else 97;code_lock=check_code(code_stage)
    p=plan();config=config_for(candidate,number);folder=folder_for(config)
    if folder.exists(): return verify_run(config)
    sources=p['encoder_sources'][config['seed_label']]
    folder.mkdir(parents=True);write_json(folder/'config.json',config)
    (folder/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    for name,sha in code_lock['sources'].items():
        target=folder/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    torch.set_num_threads(config['threads']);seed_everything(config['seed'])
    write_json(folder/'environment.txt',{'python':sys.version,'torch':torch.__version__,
        'platform':platform.platform(),'gpu':torch.cuda.get_device_name(),'env_spec_hash':p['env_hash'],
        'precision':'FP32','threads':config['threads'],'cuda':torch.version.cuda})
    manifest={'status':'RUNNING','run_id':config['run_id'],'candidate':candidate,'stage':stage,
        'seed':config['seed'],'plan_sha256':digest(PLAN),'code_lock_sha256':digest(CFG/f'step{code_stage}_code_lock.json'),
        'configuration_sha256':digest(folder/'config.json'),'cohort_sha256':p['cohort_sha256'],
        'encoder_sources':sources,'source_hashes':code_lock['sources'],'command':[sys.executable,*sys.argv],
        'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'test_evaluations':0,
        'selection_splits':['train','validation'],'evaluation_reference':'real_gt',
        'feature_cache_manifest_sha256':digest(cache_path(config['seed_label'])/'manifest.json')}
    write_json(folder/'run_manifest.json',manifest);started=time.perf_counter()
    try:
        model=ProposedModel(config,sources).cuda()
        loaders={s:make_feature_loader(config,sources,s) for s in ('train','validation')}
        if (len(loaders['train'].dataset),len(loaders['validation'].dataset))!=(5416,418): raise ValueError('Wrong cohort split')
        train_gt=loaders['train'].dataset.cohort
        if int(train_gt.hospital_expire_flag.sum())!=514: raise ValueError('Wrong training labels')
        targets=teacher_targets() if config['lambda_cons']>0 else None
        if targets is not None and set(targets)!=set(loaders['train'].dataset.keys): raise ValueError('Teacher/student admission mismatch')
        optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
            lr=config['learning_rate'],betas=tuple(config['betas']),weight_decay=config['weight_decay'])
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=config['scheduler_factor'],patience=config['scheduler_patience'])
        dropout=ModalityDropout(seed=config['seed'],balanced=config['balanced'],probabilities=config['dropout_probabilities'])
        trainer=ProposedTrainer(model,optimizer,config,folder,scheduler=scheduler,dropout=dropout,teacher_targets=targets)
        initial,_=evaluate_seven(model,loaders['validation'],config)
        write_json(folder/'initial_validation.json',initial)
        seed_everything(config['seed']);torch.cuda.reset_peak_memory_stats()
        history=trainer.fit(loaders['train'],loaders['validation'])
        validation,pred=evaluate_seven(model,loaders['validation'],config,save_predictions=True)
        if abs(validation['AUPRC']-trainer.best)>1e-12: raise ValueError('Best checkpoint replay mismatch')
        training,train_pred=evaluate_seven(model,loaders['train'],config,save_predictions=True)
        pred.to_parquet(folder/'predictions.parquet',index=False);train_pred.to_parquet(folder/'train_predictions.parquet',index=False)
        per_combo_improved={c:validation['combinations'][c]['loss']<initial['combinations'][c]['loss'] for c in COMBINATIONS}
        overfit={c:{'best_checkpoint_epoch':trainer.best_epoch,'last_epoch':len(history),
            'train_loss_fell_after_best':history[-1]['train_BCE']<history[trainer.best_epoch-1]['train_BCE'],
            'validation_AP_fell_after_best':history[-1]['validation']['combinations'][c]['AUPRC']<validation['combinations'][c]['AUPRC'],
            'validation_loss_rose_after_best':history[-1]['validation']['combinations'][c]['loss']>validation['combinations'][c]['loss']} for c in COMBINATIONS}
        checks={'finite_nonzero_gradients':all(r['max_preclip_grad_norm']>0 and math.isfinite(r['max_preclip_grad_norm']) for r in history),
            'full_train_coverage':all(r['train_samples']==5416 and sum(r['combination_counts'].values())==5416 for r in history),
            'all_combinations_seen_every_epoch':all(all(r['combination_counts'][c]>0 for c in COMBINATIONS) for r in history),
            'best_checkpoint_replay':True,'encoder_no_grad':all(q.grad is None and not q.requires_grad for q in model.encoders.parameters()),
            'all_validation_probabilities_finite':bool(np.isfinite(pred.probability).all()),'predictions_aligned':True}
        if not all(checks.values()): raise ValueError('Training acceptance failure')
        write_json(folder/'metrics.json',{'validation_macro7':validation,'train_at_best_macro7':training,
            'best_epoch':trainer.best_epoch,'test_evaluated':False,'initial_validation':initial,
            'per_combination_loss_improved_vs_initial':per_combo_improved,'late_overfit_by_combination':overfit,
            'macro_train_minus_validation_AP':training['AUPRC']-validation['AUPRC']})
        check_code(code_stage)
        artifacts=['config.json','config.yaml','environment.txt','best.ckpt','last.ckpt','history.json',
            'initial_validation.json','metrics.json','predictions.parquet','train_predictions.parquet']
        trainer.log('run_finished',status='COMPLETE',best_epoch=trainer.best_epoch,validation_macro_AP=validation['AUPRC'])
        artifacts.append('train.log')
        manifest.update(status='COMPLETE',epochs=len(history),best_epoch=trainer.best_epoch,
            elapsed_seconds=time.perf_counter()-started)
        manifest.update(validation_macro7=validation,checks=checks,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            artifacts={name:digest(folder/name) for name in artifacts})
        write_json(folder/'run_manifest.json',manifest)
        if stage==95:
            passed=all(per_combo_improved.values()) and validation['AUPRC']>validation['prevalence'] and validation['combinations']['111']['AUPRC']>validation['prevalence']
            if not passed: raise RuntimeError('Step95 convergence acceptance failed; stop before consistency')
            accept(95,[folder/'run_manifest.json',folder/'metrics.json',folder/'predictions.parquet'],
                run_id=config['run_id'],epochs=len(history),best_epoch=trainer.best_epoch,
                validation_macro7_AUPRC=validation['AUPRC'],validation_full_AUPRC=validation['combinations']['111']['AUPRC'],
                all_combination_loss_improved_vs_initial=per_combo_improved,issues=[])
        print(json.dumps({'event':'U12_RUN_COMPLETE','candidate':candidate,'seed':number,'epochs':len(history),
            'best_epoch':trainer.best_epoch,'macro_AP':validation['AUPRC'],'macro_Brier':validation['Brier']}),flush=True)
        del model,trainer,loaders;torch.cuda.empty_cache();return manifest
    except BaseException as error:
        manifest.update(status='ERROR',error=repr(error),traceback=traceback.format_exc())
        write_json(folder/'run_manifest.json',manifest);raise

def search():
    require(96);check_code(97);p=plan();rows=[]
    for entry in p['candidates']:
        candidate=entry['candidate'];config=config_for(candidate)
        m=verify_run(config) if candidate=='p00_base' else train_one(candidate,1,97)
        metrics=read(folder_for(config)/'metrics.json');v=metrics['validation_macro7']
        rows.append({'candidate':candidate,'run_id':config['run_id'],'seed':config['seed'],
            **{k:config[k] for k in ('embedding_dim','transformer_layers','attention_heads','lambda_cons')},
            'dropout_probabilities':json.dumps(config['dropout_probabilities']),
            'validation_macro_AUPRC':v['AUPRC'],'validation_macro_Brier':v['Brier'],'validation_macro_AUROC':v['AUROC'],
            'validation_full_AUPRC':v['combinations']['111']['AUPRC'],'best_epoch':m['best_epoch'],'epochs':m['epochs'],
            'late_overfit_warning':any(x['train_loss_fell_after_best'] and (x['validation_AP_fell_after_best'] or x['validation_loss_rose_after_best']) for x in metrics['late_overfit_by_combination'].values()),
            'run_manifest_sha256':digest(folder_for(config)/'run_manifest.json'),'status':'COMPLETE'})
    table=pd.DataFrame(rows);path=ROOT/'07_analysis/proposed_hparam_search.csv'
    if path.exists(): raise FileExistsError('Do not overwrite search results')
    table.to_csv(path,index=False)
    ranked=sorted(rows,key=lambda r:(-r['validation_macro_AUPRC'],r['validation_macro_Brier'],-r['validation_macro_AUROC'],r['candidate']))
    selected=ranked[0]['candidate'];best=config_for(selected)
    lock={'status':'LOCKED','selected_candidate':selected,'selected_config':best,'plan_sha256':digest(PLAN),
        'search_code_lock_sha256':digest(CFG/'step97_code_lock.json'),'search_csv_sha256':digest(path),
        'selection_rule':p['selection_rule'],'selection_splits':['validation'],'test_access':False,
        'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'rows':rows,
        'selected_seed01_run':rel(folder_for(best)),'selected_seed01_checkpoint_sha256':digest(folder_for(best)/'best.ckpt'),
        'final_seed_numbers':[1,2,3,4,5],'no_additional_search_authorized':True}
    once(CFG/'proposed_selection_lock.json',lock)
    accept(97,[path,CFG/'proposed_selection_lock.json'],candidates=7,selection_seed=1,
        selected_candidate=selected,validation_macro_AUPRC=ranked[0]['validation_macro_AUPRC'],
        no_test_access=True,issues=['One-seed finite OFAT search; not exhaustive interaction search.'])

def train_final():
    require(97);selected=read(CFG/'proposed_selection_lock.json')['selected_candidate']
    verify_run(config_for(selected,1))
    for number in (2,3,4,5): train_one(selected,number,98)
    entries=[]
    for number in range(1,6):
        c=config_for(selected,number);m=verify_run(c);folder=folder_for(c)
        entries.append({'seed_number':number,'seed':c['seed'],'run':rel(folder),'config':c,
            'checkpoint_sha256':digest(folder/'best.ckpt'),'run_manifest_sha256':digest(folder/'run_manifest.json')})
    once(CFG/'proposed_test_evaluation_lock.json',{'status':'LOCKED_BEFORE_TEST','plan_sha256':digest(PLAN),
        'selection_lock_sha256':digest(CFG/'proposed_selection_lock.json'),'entries':entries,
        'test_mask_manifest_sha256':plan()['test_mask_manifest_sha256'],'test_mask_path':plan()['test_mask_path'],
        'evaluation_only_no_selection':True,'created_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
    print(json.dumps({'event':'ALL_FIVE_CHECKPOINTS_FROZEN','selected':selected}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['base','search','final']);args=parser.parse_args()
    if args.action=='base':
        if not (CFG/'step95_code_lock.json').exists(): lock_code(95)
        train_one('p00_base',1,95)
    elif args.action=='search':
        if not (CFG/'step97_code_lock.json').exists(): lock_code(97)
        search()
    else: train_final()
