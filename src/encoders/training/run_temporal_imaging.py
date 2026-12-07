"""Step73 single run, unchanged selected recipe with a new prespecified seed."""
from pathlib import Path
import argparse,functools,importlib.metadata,json,platform,shutil,sys,time,traceback
import numpy as np
import torch,yaml
from src.data.features_checks import ROOT
from src.data.dataloader_factory import set_loader_epoch
from src.evaluation.evaluator import evaluate
from src.training.trainer import Trainer,write_json
from src.training.ecg_filter_loader import digest
from src.training.temporal_imaging_locked import read_plan,expected_config,build_model,build_optimizer,make_loader,set_criterion
from src.utils.seed import seed_everything

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--plan-sha',required=True)
    p.add_argument('--resume',action='store_true');args=p.parse_args()
    plan=read_plan(args.plan_sha)
    entry=next(e for e in plan['runs'] if e['run_id']==args.run_id)
    if entry['reuse_seed01']:raise ValueError('Historical selected seed01 must not be retrained or overwritten')
    modality=entry['modality'];config_path=ROOT/'05_configs'/f'{args.run_id}.yaml'
    if digest(config_path)!=entry['configuration_sha256']:raise ValueError('New seed config changed')
    config=yaml.safe_load(config_path.read_text())
    if config!=expected_config(plan,entry):raise ValueError('Selected training recipe changed')
    run=ROOT/'06_runs'/args.run_id
    if run.resolve().parent!=(ROOT/'06_runs').resolve():raise ValueError('Invalid run id')
    if run.exists() and not args.resume:raise FileExistsError('Historical run requires explicit resume')
    if args.resume:
        previous=json.loads((run/'run_manifest.json').read_text())
        if previous['status']=='COMPLETE':raise ValueError('Completed run cannot resume')
        if previous['plan_sha256']!=args.plan_sha or yaml.safe_load((run/'config.yaml').read_text())!=config:
            raise ValueError('Resume provenance mismatch')
    else:
        run.mkdir();shutil.copy2(config_path,run/'config.yaml')
    for name,sha in plan['source_hashes'].items():
        target=run/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if digest(target)!=sha:raise ValueError('Resume source snapshot changed')
        else:shutil.copy2(ROOT/name,target)
    torch.set_num_threads(4);seed_everything(config['seed'])
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    manifest=dict(run_id=args.run_id,step=73,modality=modality,status='RUNNING',
        start_time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),command=[sys.executable,*sys.argv],
        seed=entry['seed'],seed_label=entry['seed_label'],source_hashes=plan['source_hashes'],
        configuration_sha256=digest(run/'config.yaml'),plan_sha256=args.plan_sha,
        cohort_sha256=plan['cohort_sha256'],selected_recipe_source=plan['models'][modality],
        test_evaluations=0,selection_splits=['train','validation'],prediction_unit='admission',
        gpu=torch.cuda.get_device_name(),resume=bool(args.resume))
    if args.resume:manifest['previous_manifest']=previous
    write_json(run/'run_manifest.json',manifest)
    if not args.resume:
        write_json(run/'environment.txt',dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,
            cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),amp=config['amp'],threads=torch.get_num_threads(),
            environment='topic02_local@978921a8',packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scikit-learn','torchvision','pyarrow']}))
    started=time.perf_counter()
    try:
        loaders={s:make_loader(modality,config,s) for s in ['train','validation']}
        policy=json.loads((ROOT/'05_configs/class_balance_policy_g3.json').read_text())
        train=loaders['train'].dataset.cohort
        if len(train)!=policy['fit_rows'] or int(train.hospital_expire_flag.sum())!=policy['positive']:
            raise ValueError('Training labels changed')
        if loaders['train'].dataset.cohort_sha256!=plan['cohort_sha256']:raise ValueError('Wrong current cohort')
        model=build_model(modality,config).cuda()
        optimizer,scheduler=build_optimizer(model,modality,config)
        trainer=Trainer(model,optimizer,config,run,scheduler=scheduler);set_criterion(trainer,modality,config)
        if args.resume:trainer.resume(run/'last.ckpt')
        evaluator=functools.partial(evaluate,model_id=args.run_id,seed=entry['seed'],threshold=config['prediction_threshold'])
        trainer.log('start',configuration=config,modality=modality,train_rows=len(train),
            validation_rows=len(loaders['validation'].dataset),parameters=sum(p.numel() for p in model.parameters()))
        torch.cuda.reset_peak_memory_stats()
        hook=(lambda m,e:m.prepare_epoch(e)) if modality=='cxr' else None
        history=trainer.fit(loaders['train'],loaders['validation'],evaluator,prepare_epoch=hook,set_epoch=set_loader_epoch)
        metrics,predictions=evaluator(model,loaders['validation'],trainer.device,trainer.amp)
        if abs(metrics['AUPRC']-trainer.best)>1e-12:raise RuntimeError('Best checkpoint replay mismatch')
        mask={'cxr':'100','ecg':'010','labs':'001'}[modality]
        if set(predictions.modality_mask)!={mask} or set(predictions.split)!={'validation'}:
            raise ValueError('Prediction alignment mismatch')
        import pandas as pd
        from src.data.tri_modal_dataset import sample_hash
        val=loaders['validation'].dataset.cohort
        gt={sample_hash(s):int(y) for s,y in zip(val.sample_id,val.hospital_expire_flag)}
        if not predictions.sample_id_hash.is_unique or set(predictions.sample_id_hash)!=set(gt):raise ValueError('GT key mismatch')
        if any(gt[s]!=int(y) for s,y in zip(predictions.sample_id_hash,predictions.label)):raise ValueError('GT label mismatch')
        predictions.to_parquet(run/'predictions.parquet',index=False)
        write_json(run/'metrics.json',dict(validation=metrics,best_epoch=trainer.best_epoch,
            evaluated_checkpoint='best.ckpt',prediction_unit='admission',test_evaluated=False))
        fine=[r for r in history if modality!='cxr' or r['epoch']>config['freeze_epochs']]
        initial=float(np.mean([r['train_loss'] for r in fine[:3]]));final=float(np.mean([r['train_loss'] for r in fine[-3:]]))
        checks=dict(finite_loss_and_finite_successful_gradient_norms=all(np.isfinite(r['train_loss']) and
            np.isfinite(r['max_preclip_grad_norm']) and r['max_preclip_grad_norm']>0 for r in history),
            validation_metrics_finite=all(all(r['validation'][k] is not None and np.isfinite(r['validation'][k])
                for k in ['loss','AUROC','AUPRC','Brier']) for r in history),
            all_epochs_full_training_coverage=all(r['train_samples']==len(train) for r in history),
            total_amp_skips=sum(r['amp_skips'] for r in history),amp_enabled=config['amp'],
            amp_skips_within_locked_budget=all(r['amp_skips']<=config['max_amp_skips_per_epoch'] for r in history),
            checkpoint_replay=True,auprc_above_prevalence=metrics['AUPRC']>metrics['prevalence'],
            first3_train_loss_mean=initial,last3_train_loss_mean=final,training_loss_decreased=final<initial,
            full_finetuning_epochs=len(fine),read_errors=0)
        passed=all(checks[k] for k in ['finite_loss_and_finite_successful_gradient_norms','validation_metrics_finite',
            'all_epochs_full_training_coverage','amp_skips_within_locked_budget','auprc_above_prevalence','training_loss_decreased'])
        if modality=='cxr':passed=passed and len(fine)>=5
        # A later edit must not be silently mixed into this run's source attribution.
        read_plan(args.plan_sha)
        manifest.update(status='COMPLETE' if passed else 'FAILED_ACCEPTANCE',epochs=len(history),best_epoch=trainer.best_epoch,
            elapsed_seconds=time.perf_counter()-started,parameters=sum(p.numel() for p in model.parameters()),
            validation=metrics,acceptance=checks,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            artifacts={n:digest(run/n) for n in ['best.ckpt','last.ckpt','history.json','metrics.json','predictions.parquet']})
        write_json(run/'run_manifest.json',manifest)
        trainer.log('run_finished',status=manifest['status'],best_epoch=trainer.best_epoch,validation=metrics)
        if not passed:raise RuntimeError('Locked run acceptance failed; stop the seed sequence')
    except Exception as error:
        if manifest['status']=='RUNNING':manifest['status']='ERROR'
        manifest.update(error=repr(error),traceback=traceback.format_exc());write_json(run/'run_manifest.json',manifest)
        raise

if __name__=='__main__':main()
