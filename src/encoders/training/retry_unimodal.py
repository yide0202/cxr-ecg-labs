"""User-authorized U09 supplemental trials; reuse all locked model/training components.

Only new glue: predeclared trial paths and a one-time learning-rate change at thaw.
No test loader, no calibration, no edits to the previous 15-run selection.
"""
from pathlib import Path
import argparse, copy, functools, hashlib, importlib.metadata, json, platform
import shutil, sys, time, traceback
import numpy as np
import torch
import yaml
from src.data.features_checks import ROOT
from src.data.dataloader_factory import set_loader_epoch
from src.evaluation.evaluator import evaluate, binary_metrics
from src.training.trainer import Trainer, write_json
from src.training.ecg_filter_loader import digest
from src.training.unimodal_locked import (
    SOURCE_PATHS, build_model, build_optimizer, make_loader, set_criterion)
from src.utils.seed import seed_everything

PLAN = ROOT/'05_configs/u09_retry_20260907_plan.json'
AMENDED_PLAN = ROOT/'05_configs/u09_retry_20260907_plan_r1.json'
INVENTORY = ROOT/'01_inventory/u09/retry_20260907'
TRIALS = [
    ('labs_seed01_retry_focal', 'labs', 'labs_seed01_focal', {}),
    ('cxr_seed01_retry_finetune1e5', 'cxr', 'cxr_seed01_noaug',
     {'finetune_learning_rate': 1e-5}),
    ('cxr_seed01_retry_freeze5', 'cxr', 'cxr_seed01_noaug',
     {'freeze_epochs': 5, 'min_epochs': 10}),
]

def write_once(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Preserve existing artifact: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        handle.write(value)

def hashes(paths):
    return {str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in paths}

def check_hashes(expected):
    for relative, sha in expected.items():
        if digest(ROOT/relative) != sha:
            raise ValueError('Frozen artifact changed: '+relative)

def initialize():
    if PLAN.exists():
        raise FileExistsError('Trial plan already exists; no implicit replacement')
    spec = json.loads((ROOT/'05_configs/env-spec.json').read_text(encoding='utf-8'))
    spec_hash = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',',':')).encode()).hexdigest()[:8]
    if spec_hash != '978921a8':
        raise RuntimeError('Environment specification changed; stop before training')
    reference_env = json.loads((ROOT/'06_runs/labs_seed05/environment.txt').read_text(encoding='utf-8'))
    if sys.version != reference_env['python'] or torch.__version__ != reference_env['torch']:
        raise RuntimeError('Runtime differs from the last completed training')
    for package, version in reference_env['packages'].items():
        if importlib.metadata.version(package) != version:
            raise RuntimeError('Runtime package changed: '+package)
    lock_sha = digest(ROOT/'requirements.lock')
    sources = list(dict.fromkeys(SOURCE_PATHS + [
        'src/training/retry_unimodal.py', 'tests/test_retry_unimodal.py']))
    protected = [ROOT/p for p in sources]
    protected += [ROOT/'requirements.lock', ROOT/'06_runs/labs_seed05/environment.txt',
                  ROOT/'06_runs/run_index.csv', ROOT/'05_configs/unimodal_seed_plan.json',
                  ROOT/'09_tables/unimodal_baseline_report.xlsx',
                  ROOT/'06_runs/U09三模态单模态基线执行与结果简报.docx']
    protected += list((ROOT/'01_inventory/u09').glob('step*_acceptance.json'))
    protected += [ROOT/'09_tables/cxr_model_selection.csv', ROOT/'09_tables/labs_model_selection.csv',
                  ROOT/'01_inventory/u09/labs_audit/step72_user_selection.json']
    for run in [p for p in (ROOT/'06_runs').iterdir() if p.is_dir() and
                (p.name.startswith(('cxr_seed','ecg_seed','labs_seed')))]:
        protected += [p for p in run.iterdir() if p.is_file() and
                      p.name in ['config.yaml','run_manifest.json','evaluation_manifest.json',
                                 'metrics.json','history.json','predictions.parquet','test_predictions.parquet']]
    cohort_sha = digest(ROOT/'02_cohort/cohort_index_v1.parquet')
    data_paths = ['02_cohort/cohort_index_v1.parquet',
        '03_processed/labs/v1/labs_features_v1.parquet','03_processed/labs/v1/stats.json',
        '05_configs/class_balance_policy.json','05_configs/dataloader_config.json']
    runs = []
    for run_id, modality, base_id, changes in TRIALS:
        base_path = ROOT/f'05_configs/{base_id}.yaml'
        base = yaml.safe_load(base_path.read_text(encoding='utf-8'))
        config = {**copy.deepcopy(base), **changes, 'run_id':run_id}
        config['supplemental_scope'] = 'User-requested single-seed train/validation retry, not step73 relock'
        config['retry_base_run'] = base_id
        config['trial_plan'] = '05_configs/u09_retry_20260907_plan.json'
        if config['seed'] != 20260904 or config['test_access'] or config['cohort_sha256'] != cohort_sha:
            raise ValueError('Trial scope mismatch')
        if (ROOT/'06_runs'/run_id).exists():
            raise FileExistsError('Trial run already exists: '+run_id)
        path = ROOT/f'05_configs/{run_id}.yaml'
        write_once(path, yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        runs.append(dict(run_id=run_id, modality=modality, base_run=base_id, changes=changes,
                         configuration_sha256=digest(path), base_config_sha256=digest(base_path)))
        protected.append(base_path)
    plan = dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        user_authorization='Retry previously unselected Labs focal loss and CXR thaw-LR/freeze-duration optimization.',
        scope='Three supplemental single-seed trials; same original seed20260904, not new independent seed evidence.',
        environment='topic02_local@'+spec_hash, environment_rebuilt=False, runs=runs,
        runtime_reference='06_runs/labs_seed05/environment.txt', requirements_lock_sha256=lock_sha,
        environment_note='Early ledger lock hash is stale; requirements.lock predates this trial. Python, torch and recorded core package versions match the prior completed training. No environment rebuild or installs.',
        selection_splits=['train','validation'], test_evaluations=0, auto_advance_to_step73=False,
        known_G3='Unresolved: 279 late-available Labs results in 54 admissions. User deferred remediation. These runs are exploratory and cannot establish leakage-free performance.',
        earlier_test_exposure='Old test results were already seen; new optimization uses validation only and is disclosed as supplemental.',
        cxr_comparison='Compare each trial with cxr_seed01_noaug, same seed. Primary validation AUPRC, disclose Brier/loss/sensitivity and whether best checkpoint precedes thaw.',
        labs_comparison='User selected focal candidate. Joint AUPRC/Brier and mean raw sigmoid probability review against original focal and BCE weight1; do not hide calibration tradeoff.',
        changed_lr_semantics='Set all optimizer-group learning rates once at epoch freeze_epochs+1; keep official plateau scheduler state and all other settings.',
        freeze_duration_semantics='5 frozen epochs; min_epochs=10 preserves at least five full-finetuning epochs, not another searched factor.',
        preservation_hashes=hashes(protected), data_hashes=hashes([ROOT/p for p in data_paths]),
        source_hashes={s:digest(ROOT/s) for s in sources})
    write_once(PLAN, json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False))
    print(json.dumps(dict(status='PLAN_LOCKED', plan_sha256=digest(PLAN),
                          runs=[r['run_id'] for r in runs]), ensure_ascii=False), flush=True)

def read_plan(expected_sha):
    candidates = [p for p in [PLAN,AMENDED_PLAN] if p.exists() and digest(p)==expected_sha]
    if not candidates:
        raise ValueError('Trial plan hash mismatch')
    plan = json.loads(candidates[0].read_text(encoding='utf-8'))
    check_hashes(plan['source_hashes'])
    check_hashes(plan['data_hashes'])
    return plan

def amend_postcheck():
    old = json.loads(PLAN.read_text(encoding='utf-8'))
    allowed = {'src/training/retry_unimodal.py','tests/test_retry_unimodal.py'}
    check_hashes({p:h for p,h in old['preservation_hashes'].items() if p not in allowed})
    check_hashes(old['data_hashes'])
    revised = copy.deepcopy(old)
    revised.update(parent_plan_sha256=digest(PLAN),
        amendment='Correct post-training label verification: Dataset exposes hashes separately from cohort.sample_id. No training, data, hyperparameter, seed, or selection change.',
        amendment_created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        original_source_hashes={p:old['source_hashes'][p] for p in allowed})
    for p in allowed:
        revised['source_hashes'][p]=digest(ROOT/p)
        revised['preservation_hashes'][p]=digest(ROOT/p)
    write_once(AMENDED_PLAN,json.dumps(revised,indent=2,ensure_ascii=False,allow_nan=False))
    print(json.dumps({'status':'POSTCHECK_AMENDMENT_LOCKED','plan_sha256':digest(AMENDED_PLAN)}),flush=True)

def verify_prediction_labels(predictions, dataset):
    from src.data.tri_modal_dataset import sample_hash
    expected = {sample_hash(s):int(y) for s,y in
                zip(dataset.cohort.sample_id,dataset.cohort.hospital_expire_flag)}
    if len(expected)!=len(dataset.cohort) or set(predictions.sample_id_hash)!=set(expected):
        raise ValueError('Frozen sample-key mismatch')
    if predictions.sample_id_hash.duplicated().any():
        raise ValueError('Duplicate prediction key')
    for sample,label in zip(predictions.sample_id_hash,predictions.label):
        if expected[sample]!=int(label):
            raise ValueError('Frozen label mismatch')

def prepare_cxr_epoch(model, epoch, optimizer, config, log=None):
    model.prepare_epoch(epoch)
    if epoch == config['freeze_epochs']+1 and 'finetune_learning_rate' in config:
        before = [group['lr'] for group in optimizer.param_groups]
        for group in optimizer.param_groups:
            group['lr'] = config['finetune_learning_rate']
        if log:
            log('thaw_learning_rate_change', epoch=epoch, before=before,
                after=[group['lr'] for group in optimizer.param_groups])

def train(run_id, expected_sha, finalize_only=False):
    plan = read_plan(expected_sha)
    entry = next(r for r in plan['runs'] if r['run_id']==run_id)
    for earlier in plan['runs'][:plan['runs'].index(entry)]:
        prior = ROOT/'06_runs'/earlier['run_id']/'run_manifest.json'
        if not prior.exists() or json.loads(prior.read_text())['status']!='COMPLETE':
            raise RuntimeError('Prior trial not accepted: '+earlier['run_id'])
    path = ROOT/f'05_configs/{run_id}.yaml'
    if digest(path) != entry['configuration_sha256']:
        raise ValueError('Trial configuration changed')
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    if config['run_id'] != run_id or config['test_access'] or config['selection_metric']!='validation_AUPRC':
        raise ValueError('Forbidden configuration')
    run = ROOT/'06_runs'/run_id
    if run.resolve().parent != (ROOT/'06_runs').resolve():
        raise ValueError('Invalid run path')
    if run.exists() and not finalize_only:
        raise FileExistsError('No implicit resume or overwrite')
    previous = None
    if finalize_only:
        previous=json.loads((run/'run_manifest.json').read_text(encoding='utf-8'))
        if previous['status']!='ERROR' or 'sample_id_hash' not in previous.get('error',''):
            raise ValueError('Only the documented postcheck error can be finalized')
        if digest(run/'config.yaml')!=digest(path):
            raise ValueError('Recovery config changed')
        if (run/'run_manifest_postcheck_error.json').exists():
            raise FileExistsError('Recovery already attempted')
        shutil.copy2(run/'run_manifest.json',run/'run_manifest_postcheck_error.json')
    else:
        run.mkdir()
        shutil.copy2(path, run/'config.yaml')
    for source in ([] if finalize_only else plan['source_hashes']):
        destination = run/'code_snapshot'/source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/source, destination)
    torch.set_num_threads(4)
    seed_everything(config['seed'])
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    manifest = dict(run_id=run_id, modality=entry['modality'], status='RUNNING',
        start_time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), command=[sys.executable,*sys.argv],
        seed=config['seed'], configuration_sha256=digest(path), plan_sha256=expected_sha,
        cohort_sha256=config['cohort_sha256'], source_hashes=plan['source_hashes'],
        selection_splits=['train','validation'], test_evaluations=0,
        known_G3=plan['known_G3'], supplemental=True, new_independent_seed=False)
    if finalize_only:
        manifest = {**previous,'status':'RUNNING','plan_sha256':expected_sha,
            'training_plan_sha256':previous['plan_sha256'],
            'postcheck_recovery_source_hashes':plan['source_hashes'],
            'postcheck_recovery_command':[sys.executable,*sys.argv],
            'postcheck_recovery':'Evaluation only from saved best.ckpt; no optimization rerun',
            'original_error_manifest':'run_manifest_postcheck_error.json'}
    write_json(run/'run_manifest.json', manifest)
    runtime = dict(python=sys.version, platform=platform.platform(),
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        environment=plan['environment'], rebuilt=False, threads=torch.get_num_threads(),
        packages={p:importlib.metadata.version(p) for p in ['numpy','torchvision','scikit-learn','pandas']})
    write_json(run/('postcheck_environment.json' if finalize_only else 'environment.txt'),runtime)
    started = time.perf_counter()
    try:
        modality = entry['modality']
        loaders = {s:make_loader(modality,config,s) for s in ['train','validation']}
        policy = json.loads((ROOT/'05_configs/class_balance_policy.json').read_text())
        train_cohort = loaders['train'].dataset.cohort
        if len(train_cohort)!=policy['fit_rows'] or int(train_cohort.hospital_expire_flag.sum())!=policy['positive']:
            raise ValueError('Training labels changed')
        model = build_model(modality,config).cuda()
        optimizer,scheduler = build_optimizer(model,modality,config)
        trainer = Trainer(model,optimizer,config,run,scheduler=scheduler)
        set_criterion(trainer,modality,config)
        evaluator = functools.partial(evaluate,model_id=run_id,seed=config['seed'],threshold=.5)
        hook = functools.partial(prepare_cxr_epoch,optimizer=optimizer,config=config,log=trainer.log) if modality=='cxr' else None
        trainer.log('start',configuration=config,train_rows=len(train_cohort),
                    validation_rows=len(loaders['validation'].dataset))
        torch.cuda.reset_peak_memory_stats()
        if finalize_only:
            state=torch.load(run/'best.ckpt',map_location='cpu',weights_only=False)
            if state['config']!=config:
                raise ValueError('Saved checkpoint configuration mismatch')
            model.load_state_dict(state['model'])
            trainer.best,trainer.best_epoch=state['best'],state['best_epoch']
            history=json.loads((run/'history.json').read_text(encoding='utf-8'))
            preserved_checkpoints={n:digest(run/n) for n in ['best.ckpt','last.ckpt','history.json']}
            trainer.log('postcheck_recovery_start',optimization_performed=False,completed_epochs=len(history))
        else:
            history = trainer.fit(loaders['train'],loaders['validation'],evaluator,
                                  prepare_epoch=hook,set_epoch=set_loader_epoch)
        metrics,predictions = evaluator(model,loaders['validation'],trainer.device,trainer.amp)
        if abs(metrics['AUPRC']-trainer.best)>1e-12:
            raise ValueError('Best checkpoint replay mismatch')
        expected_mask = '100' if modality=='cxr' else '001'
        if set(predictions.split)!={'validation'} or set(predictions.modality_mask)!={expected_mask}:
            raise ValueError('Prediction scope mismatch')
        verify_prediction_labels(predictions,loaders['validation'].dataset)
        rechecked = binary_metrics(predictions.label.to_numpy(), predictions.probability.to_numpy())
        if any(abs(rechecked[k]-metrics[k])>1e-12 for k in ['AUROC','AUPRC','Brier','Sensitivity','Specificity','F1']):
            raise ValueError('Saved prediction metric mismatch')
        predictions.to_parquet(run/'predictions.parquet',index=False)
        mean_probability = float(predictions.probability.mean())
        write_json(run/'metrics.json', dict(validation=metrics,
            validation_mean_probability=mean_probability, best_epoch=trainer.best_epoch,
            evaluated_checkpoint='best.ckpt',test_evaluated=False))
        fine = [h for h in history if modality!='cxr' or h['epoch']>config['freeze_epochs']]
        checks = dict(
            finite=all(np.isfinite([h['train_loss'],h['max_preclip_grad_norm'],h['validation']['loss'],
                                   h['validation']['AUPRC'],h['validation']['Brier']]).all() for h in history),
            full_coverage=all(h['train_samples']==len(train_cohort) for h in history),
            amp_within_budget=all(h['amp_skips']<=config['max_amp_skips_per_epoch'] for h in history),
            auprc_above_prevalence=metrics['AUPRC']>metrics['prevalence'],
            full_finetuning_epochs=len(fine), total_amp_skips=sum(h['amp_skips'] for h in history),
            first3_train_loss=float(np.mean([h['train_loss'] for h in fine[:3]])),
            last3_train_loss=float(np.mean([h['train_loss'] for h in fine[-3:]])),
            best_checkpoint_replay=True, prediction_label_alignment=True)
        checks['train_loss_decreased'] = checks['last3_train_loss']<checks['first3_train_loss']
        passed = all(checks[k] for k in ['finite','full_coverage','amp_within_budget',
                     'auprc_above_prevalence','train_loss_decreased'])
        if modality=='cxr':
            passed = passed and len(fine)>=5
        read_plan(expected_sha)
        check_hashes(plan['preservation_hashes'])
        manifest.update(status='COMPLETE' if passed else 'FAILED_ACCEPTANCE',
            epochs=len(history),best_epoch=trainer.best_epoch,validation=metrics,
            validation_mean_probability=mean_probability, acceptance=checks,
            elapsed_seconds=time.perf_counter()-started,parameters=sum(p.numel() for p in model.parameters()),
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            artifacts={n:digest(run/n) for n in ['best.ckpt','last.ckpt','history.json','metrics.json','predictions.parquet']})
        if finalize_only:
            if any(digest(run/n)!=h for n,h in preserved_checkpoints.items()):
                raise ValueError('Recovery modified a checkpoint or training history')
            manifest['postcheck_recovery_seconds']=manifest.pop('elapsed_seconds')
            manifest['training_epoch_seconds']=sum(h['seconds'] for h in history)
            manifest.pop('error',None)
            manifest.pop('traceback',None)
        write_json(run/'run_manifest.json',manifest)
        trainer.log('run_finished',status=manifest['status'],validation=metrics,mean_probability=mean_probability)
        if not passed:
            raise RuntimeError('Trial acceptance failed; stop the sequence')
    except Exception as exc:
        if manifest['status']=='RUNNING':
            manifest['status']='ERROR'
        manifest.update(error=repr(exc),traceback=traceback.format_exc())
        write_json(run/'run_manifest.json',manifest)
        raise

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--initialize',action='store_true')
    parser.add_argument('--amend-postcheck',action='store_true')
    parser.add_argument('--finalize-only',action='store_true')
    parser.add_argument('--run-id')
    parser.add_argument('--plan-sha')
    args = parser.parse_args()
    if args.amend_postcheck:
        amend_postcheck()
    elif args.initialize:
        initialize()
    elif args.run_id and args.plan_sha:
        train(args.run_id,args.plan_sha,args.finalize_only)
    else:
        parser.error('Use --initialize or --run-id plus --plan-sha')
