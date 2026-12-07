"""U09 steps71-72; official MLP, frozen Labs, shared trainer/evaluator, no test use."""
from pathlib import Path
import argparse,functools,importlib.metadata,json,platform,shutil,sys,time,traceback
import numpy as np
import torch,yaml
from src.data.features_checks import ROOT
from src.data.dataloader_factory import make_dataloader,set_loader_epoch
from src.evaluation.evaluator import evaluate
from src.models.labs_baseline import LabsBaseline,OfficialFocalLoss
from src.training.trainer import Trainer,write_json
from src.training.ecg_filter_loader import digest
from src.utils.seed import seed_everything

PLAN_SHA='a3e171a75ee74b12b7d6e7c10d6a949f183a109b112bb7b771f765348ce36765'
SOURCE_PATHS=['src/models/labs_baseline.py','src/models/rtdl_official.py','src/training/run_labs.py',
    'src/training/setup_labs_sources.py','src/training/trainer.py','src/evaluation/evaluator.py',
    'src/data/u08_audit.py','src/data/tri_modal_dataset.py','src/data/dataloader_factory.py','src/data/collate.py',
    'src/utils/seed.py','src/data/cxr_train_transform.py','src/data/cxr_val_transform.py',
    'src/training/ecg_filter_loader.py','tests/test_labs_baseline.py']

def loader(config,split):
    if split not in ['train','validation'] or config['test_access']:raise ValueError('Labs search test access forbidden')
    return make_dataloader(split,batch_size=config['batch_size'],num_workers=config['num_workers'],
        modalities=['labs'],seed=config['seed'],augment=False,drop_last=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);args=p.parse_args()
    config_path=Path(args.config);config=yaml.safe_load(config_path.read_text())
    plan_path=ROOT/'05_configs/labs_model_selection_plan.json'
    if digest(plan_path)!=PLAN_SHA:raise ValueError('Labs locked plan changed')
    plan=json.loads(plan_path.read_text());base_path=ROOT/'05_configs/labs_seed01.yaml'
    if digest(base_path)!=plan['base_config_sha256']:raise ValueError('Base configuration changed')
    base=yaml.safe_load(base_path.read_text());v=next(v for v in plan['variants'] if v['run_id']==config['run_id'])
    expected={**base,**v['changes'],'run_id':v['run_id'],'step':71 if v['factor']=='initial' else 72}
    if config!=expected:raise ValueError('Configuration differs from predeclared comparison')
    for step in ([65,66,70] if config['step']==71 else [65,66,70,71]):
        if json.loads((ROOT/f'01_inventory/u09/step{step}_acceptance.json').read_text())['status']!='PASS':raise RuntimeError(f'Step{step} not accepted')
    for path,key in [('02_cohort/cohort_index_v1.parquet','cohort_sha256'),
        ('03_processed/labs/v1/labs_features_v1.parquet','labs_tensor_sha256'),('03_processed/labs/v1/stats.json','labs_stats_sha256')]:
        if digest(ROOT/path)!=config[key]:raise ValueError('Frozen input changed: '+path)
    if config['test_access'] or config['amp'] or config['selection_metric']!='validation_AUPRC':raise ValueError('Labs search protocol violation')
    policy=json.loads((ROOT/'05_configs/class_balance_policy.json').read_text())
    run=ROOT/'06_runs'/config['run_id']
    if run.resolve().parent!=(ROOT/'06_runs').resolve():raise ValueError('Invalid run id')
    if run.exists():raise FileExistsError('Historical run must not be overwritten')
    run.mkdir();shutil.copy2(config_path,run/'config.yaml')
    torch.set_num_threads(4);seed_everything(config['seed'])
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    sources={s:digest(ROOT/s) for s in SOURCE_PATHS}
    for s in sources:
        dest=run/'code_snapshot'/s;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/s,dest)
    manifest=dict(run_id=config['run_id'],step=config['step'],status='RUNNING',
      start_time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),command=[sys.executable,*sys.argv],source_hashes=sources,
      cohort_sha256=config['cohort_sha256'],configuration_sha256=digest(run/'config.yaml'),plan_sha256=PLAN_SHA,
      seed=config['seed'],test_evaluations=0,selection_splits=['train','validation'],prediction_unit='admission',
      gpu=torch.cuda.get_device_name(),pretrained_weights_used=False,official_mlp_unmodified=True)
    write_json(run/'run_manifest.json',manifest)
    write_json(run/'environment.txt',dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,
      cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),environment='topic02_local@978921a8',
      amp=False,threads=torch.get_num_threads(),packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','torchvision']}))
    started=time.perf_counter()
    try:
        loaders={s:loader(config,s) for s in ['train','validation']}
        train=loaders['train'].dataset.cohort
        if len(train)!=policy['fit_rows'] or int(train.hospital_expire_flag.sum())!=policy['positive']:raise ValueError('Training policy mismatch')
        model=LabsBaseline(config).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'],betas=tuple(config['betas']))
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=config['scheduler_factor'],patience=config['scheduler_patience'],min_lr=config['scheduler_min_lr'])
        trainer=Trainer(model,optimizer,config,run,scheduler=scheduler)
        if config['loss']=='official_sigmoid_focal':trainer.criterion=OfficialFocalLoss(config)
        elif config['loss']!='weighted_bce':raise ValueError('Unknown training loss')
        evaluator=functools.partial(evaluate,model_id=config['run_id'],seed=config['seed'],threshold=config['prediction_threshold'])
        trainer.log('start',configuration=config,train_rows=len(train),validation_rows=len(loaders['validation'].dataset),parameters=sum(p.numel() for p in model.parameters()))
        torch.cuda.reset_peak_memory_stats()
        history=trainer.fit(loaders['train'],loaders['validation'],evaluator,set_epoch=set_loader_epoch)
        metrics,predictions=evaluator(model,loaders['validation'],trainer.device,False)
        if abs(metrics['AUPRC']-trainer.best)>1e-12:raise RuntimeError('Best checkpoint replay mismatch')
        if set(predictions.modality_mask)!={'001'} or set(predictions.split)!={'validation'}:raise ValueError('Prediction scope mismatch')
        predictions.to_parquet(run/'predictions.parquet',index=False)
        write_json(run/'metrics.json',dict(validation=metrics,best_epoch=trainer.best_epoch,evaluated_checkpoint='best.ckpt',prediction_unit='admission',test_evaluated=False))
        checks=dict(finite_loss_and_gradients=all(np.isfinite(r['train_loss']) and np.isfinite(r['max_preclip_grad_norm']) and r['max_preclip_grad_norm']>0 for r in history),
          validation_metrics_finite=all(all(r['validation'][k] is not None and np.isfinite(r['validation'][k]) for k in ['loss','AUPRC','AUROC','Brier']) for r in history),
          all_epochs_full_training_coverage=all(r['train_samples']==len(train) for r in history),
          total_amp_skips=sum(r['amp_skips'] for r in history),amp_enabled=False,input_shape=[100],checkpoint_replay=True,read_errors=0,
          first3_train_loss_mean=float(np.mean([r['train_loss'] for r in history[:3]])),last3_train_loss_mean=float(np.mean([r['train_loss'] for r in history[-3:]])),
          max_preclip_grad_norm=max(r['max_preclip_grad_norm'] for r in history),auprc_above_prevalence=metrics['AUPRC']>metrics['prevalence'])
        passed=checks['finite_loss_and_gradients'] and checks['validation_metrics_finite'] and checks['all_epochs_full_training_coverage'] and checks['total_amp_skips']==0
        manifest.update(status='COMPLETE' if passed else 'FAILED_ACCEPTANCE',epochs=len(history),best_epoch=trainer.best_epoch,
          elapsed_seconds=time.perf_counter()-started,validation=metrics,acceptance=checks,parameters=sum(p.numel() for p in model.parameters()),
          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
          artifacts={n:digest(run/n) for n in ['best.ckpt','last.ckpt','history.json','metrics.json','predictions.parquet']})
        write_json(run/'run_manifest.json',manifest)
        if config['step']==71:write_json(ROOT/'01_inventory/u09/step71_acceptance.json',dict(step=71,status='PASS' if passed else 'FAIL',run_id=config['run_id'],checks=checks,validation=metrics,scope='Numeric/loader/checkpoint stability; five-seed performance stability belongs to steps73-74.'))
        trainer.log('run_finished',status=manifest['status'],best_epoch=trainer.best_epoch,validation=metrics)
        if not passed:raise RuntimeError('Labs acceptance failed')
    except Exception as error:
        manifest.update(status='FAILED',error=repr(error),traceback=traceback.format_exc());write_json(run/'run_manifest.json',manifest)
        raise
if __name__=='__main__':main()
