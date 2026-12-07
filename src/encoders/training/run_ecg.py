"""U09/69-70 ECG runner. No test loader, no cohort changes, no historical overwrite."""
from pathlib import Path
import argparse,functools,importlib.metadata,json,platform,shutil,sys,time,traceback
import numpy as np
import torch,yaml
from src.data.features_checks import ROOT
from src.data.dataloader_factory import set_loader_epoch
from src.evaluation.evaluator import evaluate
from src.models.ecg_baseline import ECGBaseline
from src.training.trainer import Trainer,write_json
from src.training.ecg_filter_loader import make_ecg_loader,prepare_filter_cache,digest
from src.utils.seed import seed_everything

SOURCE_PATHS=['src/training/trainer.py','src/evaluation/evaluator.py','src/models/ecg_baseline.py',
    'src/models/ribeiro_official.py','src/training/run_ecg.py','src/training/ecg_filter_loader.py',
    'src/training/run_ecg_selection.py','src/data/tri_modal_dataset.py','src/data/dataloader_factory.py',
    'src/data/ecg_pipeline.py','src/data/ecg_reader.py','src/data/ecg_preprocessing.py',
    'src/data/ecg_batch_read.py','src/utils/seed.py']
def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--resume',action='store_true')
    args=p.parse_args();config=yaml.safe_load(Path(args.config).read_text())
    plan=json.loads((ROOT/'05_configs/ecg_model_selection_plan.json').read_text())
    base_path=ROOT/'05_configs/ecg_seed01.yaml'
    if digest(base_path)!=plan['base_config_sha256']:raise ValueError('Predeclared baseline config changed')
    base=yaml.safe_load(base_path.read_text())
    variant=next(v for v in plan['variants'] if v['run_id']==config['run_id'])
    expected={**base,**variant['changes'],'run_id':variant['run_id'],'step':69 if variant['factor']=='initial' else 70}
    if config!=expected:raise ValueError('Configuration differs from locked plan')
    for step in ([65,66,68] if config['step']==69 else [65,66,68,69]):
        gate=json.loads((ROOT/f'01_inventory/u09/step{step}_acceptance.json').read_text())
        if gate['status']!='PASS':raise RuntimeError(f'Step{step} not accepted')
    if config['test_access'] or config['amp'] or config['selection_metric']!='validation_AUPRC':
        raise ValueError('ECG numeric/selection protocol violation')
    for path,key in [('02_cohort/cohort_index_v1.parquet','cohort_sha256'),
        ('src/models/ribeiro_official.py','official_backbone_sha256'),
        ('03_processed/ecg/v1/ecg_normalization.json','normalization_sha256'),
        ('03_processed/ecg/v1/ecg_filter_config.yaml','filter_config_sha256')]:
        if digest(ROOT/path)!=config[key]:raise ValueError('Pinned artifact changed: '+path)
    policy=json.loads((ROOT/'05_configs/class_balance_policy.json').read_text())
    if config['pos_weight']!=policy['pos_weight']:raise ValueError('Train-only class weight changed')
    run=ROOT/'06_runs'/config['run_id']
    if run.resolve().parent!=(ROOT/'06_runs').resolve():raise ValueError('Invalid run id')
    if run.exists() and not args.resume:raise FileExistsError('Historical run must not be overwritten')
    run.mkdir(exist_ok=args.resume)
    if args.resume and yaml.safe_load((run/'config.yaml').read_text())!=config:raise ValueError('Resume config changed')
    if not args.resume:shutil.copy2(args.config,run/'config.yaml')
    torch.set_num_threads(4);seed_everything(config['seed'])
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no silent CPU fallback')
    source_hashes={s:digest(ROOT/s) for s in SOURCE_PATHS}
    for s in SOURCE_PATHS:
        dest=run/'code_snapshot'/s;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if digest(dest)!=source_hashes[s]:raise ValueError('Resume source changed')
        else:shutil.copy2(ROOT/s,dest)
    manifest=dict(run_id=config['run_id'],step=config['step'],status='RUNNING',
        start_time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),command=[sys.executable,*sys.argv],
        source_hashes=source_hashes,cohort_sha256=config['cohort_sha256'],seed=config['seed'],
        configuration_sha256=digest(run/'config.yaml'),plan_sha256=digest(ROOT/'05_configs/ecg_model_selection_plan.json'),
        test_evaluations=0,selection_splits=['train','validation'],prediction_unit='admission',
        gpu=torch.cuda.get_device_name(),pretrained_weights_used=False)
    write_json(run/'run_manifest.json',manifest)
    (run/'environment.txt').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),
        torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        amp=False,compute_environment='topic02_local@978921a8',cpu_threads=torch.get_num_threads(),
        packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','pyarrow','wfdb','PyYAML']},
        official_backbone_sha256=config['official_backbone_sha256']),indent=2),encoding='utf-8')
    started=time.perf_counter()
    try:
        manifest['filter_cache']=prepare_filter_cache(config,run)
        loaders={s:make_ecg_loader(config,s,run) for s in ['train','validation']}
        train=loaders['train'].dataset.cohort
        if len(train)!=policy['fit_rows'] or int(train.hospital_expire_flag.sum())!=policy['positive']:
            raise ValueError('Training policy mismatch')
        model=ECGBaseline(config).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],betas=tuple(config['betas']),weight_decay=config['weight_decay'])
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=config['scheduler_factor'],
            patience=config['scheduler_patience'],min_lr=config['scheduler_min_lr'])
        trainer=Trainer(model,optimizer,config,run,scheduler=scheduler)
        evaluator=functools.partial(evaluate,model_id=config['run_id'],seed=config['seed'],threshold=config['prediction_threshold'])
        if args.resume:trainer.resume(run/'last.ckpt')
        trainer.log('start',configuration=config,train_rows=len(train),validation_rows=len(loaders['validation'].dataset),
            parameters=sum(p.numel() for p in model.parameters()),official_backbone_unmodified=True)
        torch.cuda.reset_peak_memory_stats()
        history=trainer.fit(loaders['train'],loaders['validation'],evaluator,set_epoch=set_loader_epoch)
        metrics,predictions=evaluator(model,loaders['validation'],trainer.device,False)
        if abs(metrics['AUPRC']-trainer.best)>1e-12:raise RuntimeError('Best checkpoint replay mismatch')
        if set(predictions.modality_mask)!={'010'} or set(predictions.split)!={'validation'}:raise ValueError('Prediction modality/split mismatch')
        predictions.to_parquet(run/'predictions.parquet',index=False)
        write_json(run/'metrics.json',dict(validation=metrics,best_epoch=trainer.best_epoch,
            evaluated_checkpoint='best.ckpt',prediction_unit='admission',test_evaluated=False))
        checks=dict(auprc_above_prevalence=metrics['AUPRC']>metrics['prevalence'],
            finite_loss_and_gradients=all(np.isfinite(r['train_loss']) and np.isfinite(r['max_preclip_grad_norm']) and r['max_preclip_grad_norm']>0 for r in history),
            total_amp_skips=sum(r['amp_skips'] for r in history),amp_enabled=False,
            all_epochs_full_training_coverage=all(r['train_samples']==len(train) for r in history),
            input_shape=[12,5000],checkpoint_replay=True,read_errors=0,
            first3_train_loss_mean=float(np.mean([r['train_loss'] for r in history[:3]])),
            last3_train_loss_mean=float(np.mean([r['train_loss'] for r in history[-3:]])),
            max_preclip_grad_norm=max(r['max_preclip_grad_norm'] for r in history))
        stable=checks['finite_loss_and_gradients'] and checks['total_amp_skips']==0 and checks['all_epochs_full_training_coverage']
        # Step69 expressly requires above-baseline AUPRC. Step70 keeps even weaker
        # stable candidates in the comparison table; it must not erase a negative result.
        passed=stable and (config['step']==70 or checks['auprc_above_prevalence'])
        manifest.update(status='COMPLETE' if passed else 'FAILED_ACCEPTANCE',epochs=len(history),
            elapsed_seconds=time.perf_counter()-started,best_epoch=trainer.best_epoch,validation=metrics,
            acceptance=checks,parameters=sum(p.numel() for p in model.parameters()),
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            artifacts={s:digest(run/s) for s in ['best.ckpt','last.ckpt','metrics.json','predictions.parquet','history.json']})
        write_json(run/'run_manifest.json',manifest)
        if config['step']==69:
            write_json(ROOT/'01_inventory/u09/step69_acceptance.json',dict(step=69,status='PASS' if passed else 'FAIL',
                run_id=config['run_id'],checks=checks,validation=metrics,cohort_sha256=config['cohort_sha256']))
        trainer.log('run_finished',status=manifest['status'],best_epoch=trainer.best_epoch,validation=metrics)
        if not passed:raise RuntimeError('ECG acceptance failed; do not proceed')
    except Exception as exc:
        if manifest['status']=='RUNNING':manifest['status']='ERROR'
        manifest.update(error=repr(exc),traceback=traceback.format_exc())
        write_json(run/'run_manifest.json',manifest)
        raise
if __name__=='__main__':main()

