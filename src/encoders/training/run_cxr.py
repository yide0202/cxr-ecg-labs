"""Step67 runner. Only train and validation loaders are instantiated."""
from pathlib import Path
import argparse, functools, hashlib, importlib.metadata, inspect, json, platform, shutil, subprocess, sys, time, traceback
import numpy as np
import pandas as pd
import torch
import torchvision
import yaml
from src.data.dataloader_factory import make_dataloader,set_loader_epoch
from src.data.features_checks import ROOT
from src.evaluation.evaluator import evaluate
from src.models.cxr_baseline import CXRBaseline,WEIGHT_SHA
from src.training.trainer import Trainer,write_json
from src.utils.seed import seed_everything
from src.training.cxr_resolution_loader import make_cxr_loader

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--config',required=True); parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(); config=yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    for step in [65,66]:
        if json.loads((ROOT/f'01_inventory/u09/step{step}_acceptance.json').read_text())['status']!='PASS':
            raise RuntimeError(f'Step {step} not accepted')
    if config['test_access'] or config['selection_metric']!='validation_AUPRC': raise ValueError('Selection protocol violation')
    if config['step']==68:
        if json.loads((ROOT/'01_inventory/u09/step67_acceptance.json').read_text())['status']!='PASS':
            raise RuntimeError('Step67 gate not passed')
    cohort=ROOT/'02_cohort/cohort_index_v1.parquet'
    if digest(cohort)!=config['cohort_sha256']: raise ValueError('Frozen cohort changed')
    policy=json.loads((ROOT/'05_configs/class_balance_policy.json').read_text())
    if config['pos_weight']!=policy['pos_weight']: raise ValueError('Training class weight changed')
    run=ROOT/'06_runs'/config['run_id']
    if not run.resolve().parent== (ROOT/'06_runs').resolve(): raise ValueError('Invalid run id')
    if run.exists() and not args.resume: raise FileExistsError('Historical run must not be overwritten')
    run.mkdir(exist_ok=args.resume)
    if args.resume and yaml.safe_load((run/'config.yaml').read_text())!=config: raise ValueError('Resume config mismatch')
    if not args.resume: (run/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True),encoding='utf-8')
    torch.set_num_threads(4); seed_everything(config['seed'])
    if not torch.cuda.is_available(): raise RuntimeError('CUDA missing; no silent CPU fallback')
    started=time.time()
    source_paths=['src/training/trainer.py','src/evaluation/evaluator.py','src/models/cxr_baseline.py',
        'src/training/run_cxr.py','src/data/tri_modal_dataset.py','src/data/dataloader_factory.py',
        'src/data/cxr_train_transform.py','src/data/cxr_val_transform.py','src/utils/seed.py',
        'src/training/cxr_resolution_loader.py']
    source_hashes={p:digest(ROOT/p) for p in source_paths}
    for name in source_paths:
        target=run/'code_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if digest(target)!=source_hashes[name]: raise ValueError('Resume source snapshot changed')
        else: shutil.copy2(ROOT/name,target)
    manifest=dict(run_id=config['run_id'],step=config['step'],status='RUNNING',start_time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        command=[sys.executable,*sys.argv],cohort_sha256=config['cohort_sha256'],source_hashes=source_hashes,
        official_weight_sha256=WEIGHT_SHA,test_evaluations=0,selection_splits=['train','validation'],
        seed=config['seed'],gpu=torch.cuda.get_device_name(),configuration_sha256=digest(run/'config.yaml'))
    write_json(run/'run_manifest.json',manifest)
    env=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,torchvision=torchvision.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),packages={p:importlib.metadata.version(p)
        for p in ['numpy','pandas','scikit-learn','pyarrow','PyYAML']},
        installed_torchvision_resnet_sha256=digest(inspect.getfile(__import__('torchvision.models.resnet',fromlist=['ResNet']).ResNet)))
    (run/'environment.txt').write_text(json.dumps(env,indent=2),encoding='utf-8')
    try:
        loaders={s:make_cxr_loader(config,s) for s in ['train','validation']}
        train=loaders['train'].dataset.cohort
        if len(train)!=policy['fit_rows'] or int(train.hospital_expire_flag.sum())!=policy['positive']:
            raise ValueError('Training class policy no longer matches cohort')
        model=CXRBaseline(ROOT/config['weights'],config['freeze_epochs'],config['freeze_strategy']).cuda()
        optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'],betas=tuple(config['betas']),weight_decay=config['weight_decay'])
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=config['scheduler_factor'],patience=config['scheduler_patience'])
        trainer=Trainer(model,optimizer,config,run,scheduler=scheduler)
        evaluator=functools.partial(evaluate,model_id=config['run_id'],seed=config['seed'],threshold=config['prediction_threshold'])
        if args.resume: trainer.resume(run/'last.ckpt')
        trainer.log('start',configuration=config,train_rows=len(train),validation_rows=len(loaders['validation'].dataset))
        torch.cuda.reset_peak_memory_stats()
        history=trainer.fit(loaders['train'],loaders['validation'],evaluator,
            prepare_epoch=lambda m,e:m.prepare_epoch(e),set_epoch=set_loader_epoch)
        metrics,predictions=evaluator(model,loaders['validation'],trainer.device,trainer.amp)
        if abs(metrics['AUPRC']-trainer.best)>1e-12: raise RuntimeError('Best checkpoint replay mismatch')
        predictions.to_parquet(run/'predictions.parquet',index=False)
        write_json(run/'metrics.json',dict(validation=metrics,best_epoch=trainer.best_epoch,
            evaluated_checkpoint='best.ckpt',prediction_unit='admission',test_evaluated=False))
        frozen=[r for r in history if r['epoch']<=config['freeze_epochs']]
        fine=[r for r in history if r['epoch']>config['freeze_epochs']]
        # Predeclared convergence gate: finite run, all samples, >=5 full fine-tune epochs,
        # final-three mean TRAIN weighted loss below first-three full-finetune mean.
        converged=len(fine)>=5 and np.mean([r['train_loss'] for r in fine[-3:]])<np.mean([r['train_loss'] for r in fine[:3]])
        checks=dict(auprc_above_prevalence=metrics['AUPRC']>metrics['prevalence'],
            full_finetuning_epochs=len(fine),frozen_epochs=len(frozen),training_loss_decreased=bool(converged),
            initial_full_loss_mean=float(np.mean([r['train_loss'] for r in fine[:3]])),
            final_full_loss_mean=float(np.mean([r['train_loss'] for r in fine[-3:]])),
            all_epochs_full_training_coverage=all(r['train_samples']==len(train) for r in history),
            total_amp_skips=sum(r['amp_skips'] for r in history),checkpoint_replay=True)
        passed=checks['auprc_above_prevalence'] and converged and len(frozen)==config['freeze_epochs'] and checks['all_epochs_full_training_coverage']
        manifest.update(status='COMPLETE' if passed else 'FAILED_ACCEPTANCE',elapsed_seconds=time.time()-started,
            epochs=len(history),best_epoch=trainer.best_epoch,validation=metrics,acceptance=checks,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            artifacts={p:digest(run/p) for p in ['best.ckpt','predictions.parquet','metrics.json','history.json']})
        write_json(run/'run_manifest.json',manifest)
        if config['step']==67:
            write_json(ROOT/'01_inventory/u09/step67_acceptance.json',dict(step=67,status='PASS' if passed else 'FAIL',
                run_id=config['run_id'],cohort_sha256=config['cohort_sha256'],checks=checks,validation=metrics))
        trainer.log('run_finished',status=manifest['status'],best_epoch=trainer.best_epoch,validation=metrics)
        if not passed: raise RuntimeError('Training completed but acceptance failed; do not start step68')
    except Exception as exc:
        if manifest['status']=='RUNNING': manifest['status']='ERROR'
        manifest['error']=repr(exc); manifest['traceback']=traceback.format_exc()
        write_json(run/'run_manifest.json',manifest)
        raise

if __name__=='__main__': main()
