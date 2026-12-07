"""Preregister then run exactly three training recipes x five fixed seeds.

No raw dataset or test loading. No cache creation, encoder tuning or reference promotion.
All outputs have a new versioned location. Existing project artifacts are read-only.
"""
import argparse
import functools
import inspect
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from src.data.features_checks import ROOT, digest
from src.data.complete_feature_cache import verify_cache, cache_path
from src.data.dataloader_factory_temporal import set_loader_epoch
from src.models.complete_transformer_revision import RevisedCompleteTransformer
from src.evaluation.evaluator import evaluate
from src.training.trainer import write_json, move_batch
from src.training.transformer_training_protocol import (
    RECIPES, ProtocolTrainer, make_loader, optimizer_for, tensor_state_hash, reconcile_cache)
from src.utils.seed import seed_everything

VERSION = 'transformer_training_protocol_v1'
PLAN = ROOT / '05_configs' / (VERSION + '_plan.json')
AUDIT = ROOT / '01_inventory/u10' / VERSION
RUNS = ROOT / '06_runs/complete_runs' / VERSION
OLD_PLAN = ROOT / '05_configs/transformer_revision_v1_plan.json'
OLD_RUNS = ROOT / '06_runs/complete_runs/transformer_revision_v1'
NEW_SOURCES = [
    'src/training/transformer_training_protocol.py',
    'src/training/run_transformer_training_protocol.py',
    'src/analysis/compare_transformer_training_protocol.py',
    'tests/test_transformer_training_protocol.py',
]


def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def initialize():
    if PLAN.exists() or RUNS.exists(): raise FileExistsError('Never replace a preregistration or run tree')
    old = read_json(OLD_PLAN)
    if old['seeds'] != [20260904, 20260905, 20260906, 20260907, 20260908]:
        raise ValueError('Unexpected fixed seeds')
    for path, sha in old['source_hashes'].items():
        if digest(ROOT / path) != sha: raise ValueError('Existing source drift: ' + path)
    hashes = {**old['source_hashes'], **{p: digest(ROOT / p) for p in NEW_SOURCES}}
    # Hash preservation receipts; never parse raw cohort or test data.
    preserved = {str(OLD_PLAN.relative_to(ROOT)): digest(OLD_PLAN),
        '05_configs/full_reference_manifest.json': digest(ROOT/'05_configs/full_reference_manifest.json'),
        '05_configs/env-spec.json': digest(ROOT/'05_configs/env-spec.json')}
    configs = {}
    for i, seed in enumerate(old['seeds'], 1):
        label = f'seed{i:02d}'
        prior = OLD_RUNS / f'complete_transformer_postln1_{label}'
        base = read_json(prior / 'config.json')
        fixed = dict(transformer_layers=1, norm_first=False, embedding_dim=128, attention_heads=4,
            transformer_ff_dim=256, strategy='frozen', modality_type_embedding=False,
            batch_size=16, amp=False, precision='float32', pos_weight=1.0,
            prediction_threshold=0.5, learning_rate=0.0001, max_epochs=50, patience=15)
        if any(base[k] != v for k, v in fixed.items()): raise ValueError('Wrong requested backbone/protocol')
        if base['seed'] != seed: raise ValueError('Seed mismatch')
        manifest = verify_cache(base, old['encoder_sources'][label])
        for name in ['manifest.json', *manifest['artifacts']]:
            path = cache_path(label) / name
            preserved[str(path.relative_to(ROOT))] = digest(path)
        for source in old['encoder_sources'][label].values():
            path = source['checkpoint']
            sha = digest(ROOT / path)
            if sha != source['checkpoint_sha256']: raise ValueError('Encoder checkpoint drift')
            preserved[path] = sha
        for name in ['config.json', 'metrics.json', 'history.json', 'run_manifest.json', 'best.ckpt']:
            path = prior / name
            preserved[str(path.relative_to(ROOT))] = digest(path)
        for recipe, changes in RECIPES.items():
            run_id = recipe + '_' + label
            configs[run_id] = {**base, **changes, 'recipe': recipe, 'run_id': run_id, 'revision': VERSION}
    official = {}
    for cls in [torch.optim.Adam, torch.optim.AdamW, torch.optim.lr_scheduler.ReduceLROnPlateau]:
        path = Path(inspect.getsourcefile(cls))
        official[cls.__name__] = {'path': str(path), 'sha256': digest(path),
            'url': 'https://github.com/pytorch/pytorch/blob/v2.12.1/torch/optim/' + path.name}
    order = [f'{recipe}_seed{i:02d}' for recipe in RECIPES for i in range(1, 6)]
    plan = dict(status='LOCKED', created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        version=VERSION, seeds=old['seeds'], recipes=RECIPES, configurations=configs, run_order=order,
        budget='Exactly 15 runs: 3 preregistered recipes x 5 fixed seeds; no additions after any result',
        backbone='Unmodified 1-layer Post-LN d128 heads4 FF256, 3 modality tokens + CLS; 452865 head parameters',
        selection_rule='Across all five fixed seeds, highest mean validation AUPRC; mean Brier is a secondary review, no numeric gate. Exact AP ties: lower mean Brier, then recipe name. Never choose best seed.',
        overfitting_rule='Descriptive only, not selection: from AP-best epoch through final epoch, record raw train_loss, validation AUPRC and validation loss endpoint deltas and OLS slopes. Endpoints: train loss decreases AND (AP decreases OR validation loss increases). Trend: train slope <0 AND (AP slope <0 OR validation loss slope >0). Fewer than 2 points yields null. No new thresholds.',
        stopping_rule='After these 15 runs, report positive or negative results and stop. No additional structure/optimizer/search, no full-reference replacement.',
        control_replay_rule='Fresh Adam/BCE controls must match original same-seed epoch count, best epoch, LR sequence, epoch AP exactly and scalar losses/gradients within absolute 1e-7; halt on mismatch, do not tune around it.',
        allowed_differences=['optimizer Adam vs AdamW', 'weight_decay 0 vs 0.01', 'plateau validation BCE/min vs validation AUPRC/max'],
        weight_decay_scope='Same original parameter grouping, all head/projection/CLS parameters including bias and LayerNorm; frozen encoder grad=None so no AdamW update. No new exclusions.',
        unchanged=['data', 'cohort', 'splits', 'labels', 'unimodal checkpoints', 'feature caches', 'model source',
            'learning rates', 'batch size', 'FP32', 'epochs', 'patience', 'dropout', 'class weight', '.5 threshold'],
        forbidden=['test loading/evaluation/selection', 'U12 mechanisms', 'new tokens/features', 'structure changes', 'calibration', 'adaptive search'],
        input_access='Only existing train.npz and validation.npz. Legacy all-ones availability metadata remains an input contract assertion; no attention masking mechanism.',
        test_access=False, test_tuning=False, new_reference_freezing=False,
        source_hashes=hashes, preserved_hashes=preserved, encoder_sources=old['encoder_sources'],
        cohort_sha256=old['cohort_sha256'], official_implementations=official,
        torch_version=torch.__version__, env_spec_hash=old['env_spec_hash'],
        caveat='Previously inspected validation split: exploratory training comparison, not a new independent holdout. Prior test is not used this round.')
    AUDIT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir()
    for name in NEW_SOURCES:
        dest = AUDIT / 'code_snapshot' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    write_json(PLAN, plan)
    print(json.dumps({'event': 'plan_locked', 'sha256': digest(PLAN), 'runs': order}), flush=True)


def load_plan(expected, *, all_preserved=False):
    if digest(PLAN) != expected: raise ValueError('Preregistration changed')
    p = read_json(PLAN)
    for path, sha in p['source_hashes'].items():
        if digest(ROOT / path) != sha: raise ValueError('Locked source changed: ' + path)
    for value in p['official_implementations'].values():
        if digest(value['path']) != value['sha256']: raise ValueError('Official implementation changed')
    if all_preserved:
        for path, sha in p['preserved_hashes'].items():
            if digest(ROOT / path) != sha: raise ValueError('Protected artifact changed: ' + path)
    return p


def check_replay(history, label):
    old = read_json(OLD_RUNS / f'complete_transformer_postln1_{label}' / 'history.json')
    if len(old) != len(history): raise ValueError('Original control epoch count did not reproduce')
    max_difference = 0.0
    for a, b in zip(old, history):
        for k in ['epoch', 'best_epoch', 'learning_rates', 'train_samples', 'amp_skips', 'trainable_parameters']:
            if a[k] != b[k]: raise ValueError('Original control replay mismatch: ' + k)
        if a['validation']['AUPRC'] != b['validation']['AUPRC']:
            raise ValueError('Original control validation AP did not reproduce')
        for x, y in [(a['train_loss'], b['train_loss']), (a['validation']['loss'], b['validation']['loss']),
                     (a['max_preclip_grad_norm'], b['max_preclip_grad_norm'])]:
            delta = abs(x-y)
            max_difference = max(max_difference, delta)
            if delta > 1e-7: raise ValueError('Original control numerical replay mismatch')
    return {'epoch_count': len(old), 'exact_AP_LR_best_epoch': True, 'max_scalar_difference': max_difference}


def run(run_id, sha):
    p = load_plan(sha)
    if run_id not in p['configurations']: raise ValueError('Unplanned run')
    config = p['configurations'][run_id]
    label, recipe = config['seed_label'], config['recipe']
    folder = RUNS / run_id
    if folder.exists(): raise FileExistsError('Never overwrite a previous attempt')
    sources = p['encoder_sources'][label]
    verify_cache(config, sources)
    folder.mkdir()
    write_json(folder/'config.json', config)
    manifest = dict(status='RUNNING', run_id=run_id, recipe=recipe, seed=config['seed'], seed_label=label,
        plan_sha256=sha, source_hashes=p['source_hashes'], cohort_sha256=p['cohort_sha256'],
        encoder_sources=sources, configuration_sha256=digest(folder/'config.json'),
        selection_splits=['train', 'validation'], test_evaluations=0,
        started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), command=[sys.executable, *sys.argv])
    write_json(folder/'run_manifest.json', manifest)
    started = time.perf_counter()
    try:
        torch.set_num_threads(4)
        seed_everything(config['seed'])
        model = RevisedCompleteTransformer(config, sources).cuda()
        initial_hash = tensor_state_hash(model.state_dict())
        encoder_hash = tensor_state_hash(model.encoders.state_dict())
        if recipe != 'adam_bce':
            control = read_json(RUNS / ('adam_bce_' + label) / 'run_manifest.json')
            if control['status'] != 'COMPLETE' or control['initial_state_sha256'] != initial_hash:
                raise ValueError('Paired model initialization is not identical')
        loaders = {s: make_loader(config, sources, s) for s in ('train', 'validation')}
        seed_everything(config['seed'])
        opt, sched = optimizer_for(model, config)
        trainer = ProtocolTrainer(model, opt, config, folder, scheduler=sched)
        ev = functools.partial(evaluate, model_id=run_id, seed=config['seed'], threshold=.5)
        trainer.log('protocol_start', configuration=config, initial_state_sha256=initial_hash)
        torch.cuda.reset_peak_memory_stats()
        history = trainer.fit(loaders['train'], loaders['validation'], ev,
            prepare_epoch=lambda m, e: m.prepare_epoch(e), set_epoch=set_loader_epoch)
        replay = check_replay(history, label) if recipe == 'adam_bce' else None
        vm, vp = ev(model, loaders['validation'], 'cuda', False)
        tm, tp = ev(model, loaders['train'], 'cuda', False)
        if abs(vm['AUPRC'] - trainer.best) > 1e-12: raise ValueError('Best checkpoint replay mismatch')
        for split, pred in [('train', tp), ('validation', vp)]: reconcile_cache(pred, loaders[split].dataset)
        if tensor_state_hash(model.encoders.state_dict()) != encoder_hash: raise ValueError('Frozen encoder changed')
        if any(x.requires_grad or x.grad is not None for x in model.encoders.parameters()):
            raise ValueError('Encoder gradients unexpectedly enabled')
        weights = model.attention_audit(move_batch(next(iter(loaders['validation'])), 'cuda'))
        if tuple(weights.shape) != (16, 1, 4, 4, 4): raise ValueError('Changed token or attention structure')
        head_params = sum(x.numel() for n, x in model.named_parameters() if not n.startswith('encoders.'))
        if head_params != 452865: raise ValueError('Model capacity changed')
        checks = dict(full_epoch_coverage=all(r['train_samples'] == 5416 for r in history),
            finite_training=all(np.isfinite([r['train_loss'], r['validation']['loss'], r['max_preclip_grad_norm']]).all() for r in history),
            no_amp_skips=all(r['amp_skips'] == 0 for r in history),
            encoder_unchanged=True, cached_labels_aligned=True, best_replay=True, fixed_capacity=True)
        if not all(checks.values()): raise ValueError('Training integrity check failed')
        vp.to_parquet(folder/'predictions.parquet', index=False)
        tp.to_parquet(folder/'train_predictions.parquet', index=False)
        np.save(folder/'attention_audit.npy', weights.cpu().numpy(), allow_pickle=False)
        write_json(folder/'metrics.json', dict(validation=vm, train_at_best=tm, best_epoch=trainer.best_epoch, test_evaluated=False))
        load_plan(sha)
        verify_cache(config, sources)
        manifest.update(status='COMPLETE', epochs=len(history), best_epoch=trainer.best_epoch,
            validation=vm, checks=checks, control_replay=replay, initial_state_sha256=initial_hash,
            encoder_initial_final_sha256=encoder_hash, head_parameters=head_params,
            elapsed_seconds=time.perf_counter()-started, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            artifacts={name: digest(folder/name) for name in ['best.ckpt', 'last.ckpt', 'history.json',
                'metrics.json', 'predictions.parquet', 'train_predictions.parquet', 'attention_audit.npy']})
        write_json(folder/'run_manifest.json', manifest)
        trainer.log('protocol_finished', status='COMPLETE', validation=vm)
    except BaseException as exc:
        manifest.update(status='ERROR', error=repr(exc), traceback=traceback.format_exc())
        write_json(folder/'run_manifest.json', manifest)
        raise


def queue(sha):
    p = load_plan(sha, all_preserved=True)
    if (AUDIT/'queue_started.json').exists(): raise FileExistsError('Queue already attempted; inspect before any resume')
    write_json(AUDIT/'queue_started.json', dict(plan_sha256=sha, command=[sys.executable, *sys.argv], time=time.time()))
    for rid in p['run_order']:
        print(json.dumps({'event': 'dispatch', 'run_id': rid}), flush=True)
        subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', 'src.training.run_transformer_training_protocol',
            'run', '--run-id', rid, '--plan-sha', sha], cwd=ROOT, check=True)
    load_plan(sha, all_preserved=True)
    write_json(AUDIT/'queue_completion.json', dict(status='COMPLETE', plan_sha256=sha,
        completed=p['run_order'], all_protected_hashes_unchanged=True, test_evaluations=0, time=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['initialize', 'run', 'queue', 'verify'])
    parser.add_argument('--plan-sha')
    parser.add_argument('--run-id')
    args = parser.parse_args()
    if args.action == 'initialize': initialize()
    elif args.action == 'queue': queue(args.plan_sha)
    elif args.action == 'verify': load_plan(args.plan_sha, all_preserved=True)
    else: run(args.run_id, args.plan_sha)
