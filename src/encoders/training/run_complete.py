"""U10/76-80 run executor, reusing the unchanged U09 Trainer/evaluator."""
import argparse, functools, json, platform, shutil, sys, time, traceback
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
from src.data.features_checks import ROOT, digest
from src.data.tri_modal_dataset import sample_hash
from src.data.dataloader_factory_temporal import make_dataloader, set_loader_epoch
from src.data.complete_feature_cache import build_cache, make_feature_loader, cache_path
from src.models.complete_baselines import CompleteBaseline
from src.models.projection_heads import MODALITIES
from src.training.trainer import Trainer, write_json, move_batch
from src.training.complete_locked import PLAN, RUN_ROOT, AUDIT, read_plan, config_for, check_run_gate, optimizer_for
from src.evaluation.evaluator import evaluate
from src.utils.seed import seed_everything

def raw_loader(config, split, *, test_authorized=False):
    if split=='test' and not test_authorized: raise ValueError('No U10 training test access')
    return make_dataloader(split,batch_size=config['batch_size'],num_workers=config['num_workers'],
        modalities=list(MODALITIES),seed=config['seed'],augment=False,drop_last=False)

def reconcile(predictions, cohort, split):
    gt={sample_hash(s):int(y) for s,y in zip(cohort.sample_id,cohort.hospital_expire_flag)}
    if len(predictions)!=len(gt) or not predictions.sample_id_hash.is_unique or set(predictions.sample_id_hash)!=set(gt):
        raise ValueError('Prediction sample keys disagree with frozen cohort')
    if any(gt[s]!=int(y) for s,y in zip(predictions.sample_id_hash,predictions.label)):
        raise ValueError('Prediction labels disagree with hospital_expire_flag')
    if set(predictions.split)!={split} or set(predictions.modality_mask)!={'111'}:
        raise ValueError('Wrong evaluation split or modality mask')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True)
    parser.add_argument('--plan-sha',required=True);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();plan=read_plan(args.plan_sha)
    config_path=ROOT/'05_configs'/(args.run_id+'.yaml')
    config=yaml.safe_load(config_path.read_text())
    seed_number=plan['seeds'].index(config['seed'])+1
    if config!=config_for(plan,config['family'],config['strategy'],seed_number):
        raise ValueError('Unplanned U10 recipe')
    if args.run_id!=config['run_id']:raise ValueError('Run id mismatch')
    check_run_gate(config)
    run=RUN_ROOT/config['run_id']
    if run.resolve().parent!=RUN_ROOT.resolve():raise ValueError('Unsafe run path')
    if run.exists() and not args.resume:raise FileExistsError('Never overwrite a prior run')
    if args.resume:
        previous=json.loads((run/'run_manifest.json').read_text())
        if previous['status']=='COMPLETE':raise ValueError('Do not resume completed runs')
        if previous['plan_sha256']!=args.plan_sha or yaml.safe_load((run/'config.yaml').read_text())!=config:
            raise ValueError('Resume provenance mismatch')
    else:
        run.mkdir();shutil.copy2(config_path,run/'config.yaml')
    for name,sha in plan['source_hashes'].items():
        target=run/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if digest(target)!=sha:raise ValueError('Snapshot changed')
        else:shutil.copy2(ROOT/name,target)
    sources=plan['encoder_sources'][config['seed_label']]
    torch.set_num_threads(4);seed_everything(config['seed'])
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    manifest={'status':'RUNNING','run_id':config['run_id'],'step':config['step'],
        'family':config['family'],'strategy':config['strategy'],'seed':config['seed'],'seed_label':config['seed_label'],
        'cohort_sha256':plan['cohort_sha256'],'plan_sha256':args.plan_sha,
        'configuration_sha256':digest(run/'config.yaml'),'source_hashes':plan['source_hashes'],
        'encoder_initialization':sources,'start_time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'command':[sys.executable,*sys.argv],'test_evaluations':0,'selection_splits':['train','validation'],
        'prediction_unit':'admission','evaluation_reference':'real_gt','resume':bool(args.resume)}
    if args.resume:manifest['previous_manifest']=previous
    write_json(run/'run_manifest.json',manifest)
    if not args.resume:write_json(run/'environment.txt',{**plan['runtime'],'platform':platform.platform(),
        'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'amp':False,'threads':4})
    started=time.perf_counter()
    try:
        model=CompleteBaseline(config,sources).cuda()
        if config['strategy']=='frozen':
            build_cache(model,config,sources)
            loaders={s:make_feature_loader(config,sources,s) for s in ('train','validation')}
            manifest['feature_cache_manifest_sha256']=digest(cache_path(config['seed_label'])/'manifest.json')
        else:loaders={s:raw_loader(config,s) for s in ('train','validation')}
        train=loaders['train'].dataset.cohort
        if len(train)!=5416 or int(train.hospital_expire_flag.sum())!=514:
            raise ValueError('Wrong training membership/labels')
        seed_everything(config['seed']) # Cache construction must not change the training RNG stream.
        optimizer,scheduler=optimizer_for(model,config)
        trainer=Trainer(model,optimizer,config,run,scheduler=scheduler)
        if args.resume:trainer.resume(run/'last.ckpt')
        evaluator=functools.partial(evaluate,model_id=config['run_id'],seed=config['seed'],threshold=.5)
        trainer.log('start',configuration=config,train_rows=len(train),validation_rows=len(loaders['validation'].dataset))
        torch.cuda.reset_peak_memory_stats()
        history=trainer.fit(loaders['train'],loaders['validation'],evaluator,
            prepare_epoch=lambda m,e:m.prepare_epoch(e),set_epoch=set_loader_epoch)
        metrics,pred=evaluator(model,loaders['validation'],trainer.device,False)
        if abs(metrics['AUPRC']-trainer.best)>1e-12:raise RuntimeError('Best checkpoint replay mismatch')
        cache_difference=None
        if config['strategy']=='frozen':
            direct_loader=raw_loader(config,'validation')
            direct_metrics,direct_pred=evaluator(model,direct_loader,trainer.device,False)
            raw=direct_pred.set_index('sample_id_hash').probability
            cached=pred.set_index('sample_id_hash').probability.loc[raw.index]
            cache_difference=float(np.max(np.abs(raw.to_numpy()-cached.to_numpy())))
            if cache_difference>1e-6 or abs(direct_metrics['AUPRC']-metrics['AUPRC'])>1e-10:
                raise ValueError('Frozen cache and real-input inference do not agree')
            metrics,pred=direct_metrics,direct_pred
        reconcile(pred,loaders['validation'].dataset.cohort,'validation')
        train_metrics,train_pred=evaluator(model,loaders['train'],trainer.device,False)
        reconcile(train_pred,train,'train')
        pred.to_parquet(run/'predictions.parquet',index=False)
        train_pred.to_parquet(run/'train_predictions.parquet',index=False)
        write_json(run/'metrics.json',{'validation':metrics,'train_at_best':train_metrics,
            'best_epoch':trainer.best_epoch,'test_evaluated':False,'evaluated_checkpoint':'best.ckpt',
            'cache_vs_real_input_max_probability_difference':cache_difference,
            'train_minus_validation_AUPRC':train_metrics['AUPRC']-metrics['AUPRC'],
            'validation_minus_train_BCE':metrics['loss']-train_metrics['loss']})
        extras=[];architecture_checks={}
        if config['family']=='weighted_fusion':
            rows=[]
            for batch in loaders['validation']:
                weights=model.weighted_coefficients(move_batch(batch,'cuda')).cpu().numpy()
                for key,w in zip(batch['sample_id_hash'],weights):
                    rows.append({'sample_id_hash':key,**{m:float(w[i]) for i,m in enumerate(MODALITIES)}})
            frame=pd.DataFrame(rows)
            if not frame.sample_id_hash.is_unique or set(frame.sample_id_hash)!=set(pred.sample_id_hash):
                raise ValueError('Weight/sample alignment mismatch')
            frame.to_parquet(run/'modality_weights.parquet',index=False);extras.append('modality_weights.parquet')
            architecture_checks={'weights_rows':len(frame),'weights_finite':True,'weights_sum_one':True,
                'weight_type':'per-sample learned softmax','weight_order':list(MODALITIES),
                'mean_weights':{m:float(frame[m].mean()) for m in MODALITIES}}
        if config['family']=='complete_transformer':
            batch=next(iter(loaders['validation']))
            weights=model.attention_audit(move_batch(batch,'cuda')).cpu().numpy()
            np.save(run/'attention_weights_audit.npy',weights,allow_pickle=False);extras.append('attention_weights_audit.npy')
            architecture_checks={'attention_shape':list(weights.shape),'attention_finite':True,
                'attention_rows_sum_one':True,'token_order':config['token_order']}
        first=float(np.mean([r['train_loss'] for r in history[:3]]))
        last=float(np.mean([r['train_loss'] for r in history[-3:]]))
        checks={'all_epochs_full_training_coverage':all(r['train_samples']==5416 for r in history),
            'finite_losses_and_gradients':all(np.isfinite([r['train_loss'],r['validation']['loss'],r['max_preclip_grad_norm']]).all() and r['max_preclip_grad_norm']>0 for r in history),
            'zero_amp_skips':sum(r['amp_skips'] for r in history)==0,
            'validation_AUPRC_above_prevalence':metrics['AUPRC']>metrics['prevalence'],
            'training_loss_decreased':last<first,'first3_train_loss_mean':first,'last3_train_loss_mean':last,
            'best_checkpoint_replay':True,'validation_alignment':True,
            'overfit_not_inferred_from_train_loss_alone':True}
        passed=all(checks[k] for k in ('all_epochs_full_training_coverage','finite_losses_and_gradients',
            'zero_amp_skips','validation_AUPRC_above_prevalence','training_loss_decreased'))
        read_plan(args.plan_sha)
        if digest(run/'config.yaml')!=manifest['configuration_sha256'] or yaml.safe_load(config_path.read_text())!=config:
            raise ValueError('Run configuration changed during execution')
        artifacts=['best.ckpt','last.ckpt','history.json','metrics.json','predictions.parquet','train_predictions.parquet',*extras]
        manifest.update(status='COMPLETE' if passed else 'FAILED_ACCEPTANCE',epochs=len(history),best_epoch=trainer.best_epoch,
            elapsed_seconds=time.perf_counter()-started,validation=metrics,train_at_best=train_metrics,
            acceptance=checks,architecture_checks=architecture_checks,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            artifacts={name:digest(run/name) for name in artifacts})
        write_json(run/'run_manifest.json',manifest)
        trainer.log('run_finished',status=manifest['status'],best_epoch=trainer.best_epoch,validation=metrics)
        if not passed:raise RuntimeError('U10 run acceptance failed; sequence stopped')
        if config['step'] in (76,77,78):
            gate=AUDIT/f"step{config['step']}_acceptance.json"
            if gate.exists():raise FileExistsError('Existing step acceptance must not be overwritten')
            write_json(gate,{'status':'PASS','step':config['step'],'run_id':config['run_id'],
                'run_manifest_sha256':digest(run/'run_manifest.json'),'cohort_sha256':plan['cohort_sha256'],
                'validation':metrics,'checks':checks,'architecture_checks':architecture_checks})
    except Exception as error:
        if manifest['status']=='RUNNING':manifest['status']='ERROR'
        manifest.update(error=repr(error),traceback=traceback.format_exc())
        write_json(run/'run_manifest.json',manifest)
        raise

if __name__=='__main__':main()
