"""Prespecified U09 train/validation sensitivity; never changes old encoders.

Only the new version's artifacts are writable. The existing Trainer, optimizer,
scheduler, loss and evaluator are reused. Poor scores are retained outcomes;
integrity or numerical errors stop the queue for review.
"""
from __future__ import annotations
import argparse
import functools
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
import pandas as pd
import torch
import yaml
from src.data.dataloader_factory import set_loader_epoch
from src.data.unimodal_sensitivity_loader import make_loader
from src.evaluation.evaluator import evaluate
from src.training.trainer import Trainer
from src.training.unimodal_locked import build_model, build_optimizer
from src.utils.seed import seed_everything

ROOT = Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
CFG = ROOT / '05_configs/u09_sensitivity_v1'
RUNS = ROOT / '06_runs/u09_sensitivity_v1'
INV = ROOT / '01_inventory/u09/sensitivity_v1'
ANALYSIS = ROOT / '07_analysis/u09_sensitivity_v1'
PLAN = CFG / 'plan.json'
SEEDS = list(range(20260904, 20260909))
COHORT = '02_cohort/g3_storetime/cohort_index_v1.parquet'
COHORT_SHA = 'ba84d8afbcfdc6d23f72fac9ab3f2d9375991ddfae3004507aede28b2e8ca0a7'
ENV_REFERENCE = '06_runs/ecg_seed05_g3/environment.txt'
POS_WEIGHT = 4902 / 514
CANDIDATES = (
    dict(candidate='cxr_current_full', modality='cxr', reuse=True, cxr_scope='full'),
    dict(candidate='cxr_frozen', modality='cxr', reuse=False, cxr_scope='frozen'),
    dict(candidate='cxr_layer4', modality='cxr', reuse=False, cxr_scope='layer4'),
    dict(candidate='ecg_current_weighted_lr001', modality='ecg', reuse=True,
         pos_weight=POS_WEIGHT, learning_rate=.001),
    dict(candidate='ecg_weight1_lr001', modality='ecg', reuse=False,
         pos_weight=1., learning_rate=.001),
    dict(candidate='ecg_weighted_lr0003', modality='ecg', reuse=False,
         pos_weight=POS_WEIGHT, learning_rate=.0003),
    dict(candidate='ecg_weight1_lr0003', modality='ecg', reuse=False,
         pos_weight=1., learning_rate=.0003),
)
BASELINE_FILES = ('config.yaml', 'best.ckpt', 'history.json', 'predictions.parquet',
                  'metrics.json', 'run_manifest.json', 'environment.txt')
SMALL_PROTECTED = (
    COHORT, '05_configs/env-spec.json', '05_configs/dataloader_config.json',
    '05_configs/class_balance_policy_g3.json', '05_configs/imaging_g3_seed_plan.json',
    '05_configs/current_u10_reference.json', '05_configs/u10_preln1_v1/mainline_plan.json',
    '05_configs/u10_preln1_v1/full_reference_manifest.json',
    '05_configs/u12_v1/proposed_plan.json', '05_configs/u12_v1/proposed_selection_lock.json',
    '03_processed/cxr/v1/cxr_processed_index.csv',
    '03_processed/ecg/v2_g3/ecg_processed_index.csv',
    '03_processed/ecg/v2_g3/ecg_normalization.json', 'requirements.lock',
)

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def once(path, value):
    """Create exclusively, including on an identical retry."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = value if isinstance(value, str) else json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(text)

def _update(path, value):
    """Atomic progress updates only inside this version's output trees."""
    path = Path(path).resolve()
    if not any(path.is_relative_to(folder.resolve()) for folder in (RUNS, INV, ANALYSIS)):
        raise ValueError('Progress write outside sensitivity outputs')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
    temporary.replace(path)

def _relative(path):
    return Path(path).relative_to(ROOT).as_posix()

def _source_paths():
    paths = list((ROOT / 'src').rglob('*.py'))
    paths += [p for p in (ROOT / 'tests').rglob('*.py') if 'sensitivity' in p.name]
    return sorted({_relative(p) for p in paths if '__pycache__' not in p.parts})

def _preserved_stats():
    """Metadata only: never deserialize old test outputs or tensor rows."""
    result = {}
    excluded = (CFG.resolve(), RUNS.resolve(), ANALYSIS.resolve())
    for folder in ROOT.iterdir():
        if not folder.is_dir() or not folder.name.startswith(
                ('02_', '03_', '04_', '05_', '06_', '07_', '09_')):
            continue
        for path in folder.rglob('*'):
            if '__pycache__' in path.parts or any(
                    path.resolve().is_relative_to(p) for p in excluded):
                continue
            if path.is_file():
                stat = path.stat()
                result[_relative(path)] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    return result

def verify_environment():
    spec = read(ROOT / '05_configs/env-spec.json')
    canonical = hashlib.sha256(json.dumps(
        spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if canonical[:8] != '978921a8':
        raise ValueError('Canonical environment specification changed')
    reference = read(ROOT / ENV_REFERENCE)
    if sys.version != reference['python'] or str(torch.__version__) != reference['torch']:
        raise ValueError('Python/PyTorch differ from original ECG runtime')
    packages = {}
    for name, version in reference['packages'].items():
        actual = importlib.metadata.version(name)
        if actual != version:
            raise ValueError('Original runtime package changed: ' + name)
        packages[name] = actual
    for phase in spec['pip_phases']:
        for requirement in phase:
            if '==' not in requirement:
                continue
            name, expected = requirement.split('==', 1)
            actual = importlib.metadata.version(name)
            if actual.split('+', 1)[0] != expected:
                raise ValueError('Environment spec package changed: ' + name)
            packages[name] = actual
    if torch.version.cuda != reference['cuda']:
        raise ValueError('CUDA runtime changed')
    return dict(python=sys.version, platform=platform.platform(), torch=str(torch.__version__),
        cuda=torch.version.cuda, packages=packages, environment='topic02_local@978921a8',
        environment_spec_sha256=canonical, reference_sha256=sha(ROOT / ENV_REFERENCE),
        threads=torch.get_num_threads(), executable=sys.executable)

def _cohort_check():
    if sha(ROOT / COHORT) != COHORT_SHA:
        raise ValueError('Frozen G3 cohort changed')
    columns = ['sample_id', 'subject_id', 'hadm_id', 'split', 'hospital_expire_flag',
               'admittime', 'dischtime', 'analysis_anchor', 'cxr_time', 'ecg_time',
               'cxr_hours_from_admit', 'ecg_hours_from_admit']
    frame = pd.read_parquet(ROOT / COHORT, columns=columns,
                           filters=[('split', 'in', ['train', 'validation'])], engine='pyarrow')
    train = frame[frame.split.eq('train')]
    val = frame[frame.split.eq('validation')]
    if (len(frame) != 5834 or len(train) != 5416 or len(val) != 418
            or int(train.hospital_expire_flag.sum()) != 514
            or int(val.hospital_expire_flag.sum()) != 53
            or not frame.sample_id.is_unique or not frame.hadm_id.is_unique
            or frame[columns].isna().any().any()
            or not frame.hospital_expire_flag.isin([0, 1]).all()
            or set(train.subject_id) & set(val.subject_id)):
        raise ValueError('Train/validation identity, label or subject separation changed')
    admit = pd.to_datetime(frame.admittime)
    anchor = pd.to_datetime(frame.analysis_anchor)
    discharge = pd.to_datetime(frame.dischtime)
    if not anchor.lt(discharge).all():
        raise ValueError('Analysis anchor/discharge contract changed')
    for modality in ('cxr', 'ecg'):
        measured = pd.to_datetime(frame[modality + '_time'])
        hours = (measured - admit).dt.total_seconds() / 3600
        window = (hours.gt(24) & hours.le(72)) if modality == 'cxr' else hours.between(0, 24)
        if (not (window & measured.le(anchor)).all()
                or not np.allclose(hours, frame[modality + '_hours_from_admit'], rtol=0, atol=1e-9)):
            raise ValueError('Pre-anchor modality time contract changed: ' + modality)
    return dict(train_rows=len(train), train_positive=514, validation_rows=len(val),
        validation_positive=53, subject_disjoint=True, pre_anchor_verified=True,
        selection_splits=['train', 'validation'], test_rows_materialized=0)

def _expected_config(candidate, seed_number):
    baseline_id = f"{candidate['modality']}_seed{seed_number:02d}_g3"
    path = ROOT / f'06_runs/{baseline_id}/config.yaml'
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    canonical_path = ROOT / f"06_runs/{candidate['modality']}_seed01_g3/config.yaml"
    canonical = yaml.safe_load(canonical_path.read_text(encoding='utf-8'))
    recipe = lambda value: {k: v for k, v in value.items()
                            if k not in {'run_id', 'seed', 'seed_label'}}
    if recipe(config) != recipe(canonical):
        raise ValueError('Historical recipe differs across seeds: ' + baseline_id)
    if sha(path) != sha(ROOT / f'05_configs/{baseline_id}.yaml'):
        raise ValueError('Baseline saved configuration mismatch: ' + baseline_id)
    if (config['seed'] != SEEDS[seed_number - 1] or config['cohort_sha256'] != COHORT_SHA
            or config['test_access'] is not False or config['max_epochs'] != 50
            or config['pos_weight'] != POS_WEIGHT or config['data_revision'] != 'g3_matched_v1'):
        raise ValueError('Baseline recipe identity changed: ' + baseline_id)
    config['run_id'] = f"{candidate['candidate']}_seed{seed_number:02d}"
    if candidate['modality'] == 'cxr':
        if (config['model'] != 'resnet50' or config['freeze_epochs'] != 2
                or config['freeze_strategy'] != 'head_only' or config['augmentation'] is not False):
            raise ValueError('Locked full CXR recipe changed')
        config['cxr_scope'] = candidate['cxr_scope']
    else:
        if config['learning_rate'] != .001 or config['model'] != 'cava_ribeiro_resnet1d':
            raise ValueError('Locked ECG recipe changed')
        config['pos_weight'] = candidate['pos_weight']
        config['learning_rate'] = candidate['learning_rate']
    return baseline_id, config

def initialize():
    if PLAN.exists() or (CFG / 'code_snapshot').exists():
        raise FileExistsError('Plan/snapshot exists; no overwrite or reinitialization')
    paths = [CFG / f"{c['candidate']}_seed{n:02d}.yaml" for c in CANDIDATES for n in range(1, 6)]
    if any(p.exists() for p in paths) or (RUNS.exists() and any(RUNS.iterdir())):
        raise FileExistsError('Sensitivity configs or run outputs already exist')
    if not (CFG / 'protocol.md').is_file():
        raise FileNotFoundError('Prespecified protocol.md is required before initialization')
    environment = verify_environment()
    cohort = _cohort_check()
    sources = {name: sha(ROOT / name) for name in _source_paths()}
    if not any(name.startswith('tests/') for name in sources):
        raise ValueError('Sensitivity tests must exist before source locking')
    protected_stats = _preserved_stats()
    protected = {name: sha(ROOT / name) for name in SMALL_PROTECTED if (ROOT / name).is_file()}
    baseline_hashes, entries, configs = {}, [], []
    for candidate in CANDIDATES:
        for n, seed in enumerate(SEEDS, 1):
            baseline_id, config = _expected_config(candidate, n)
            baseline = f'06_runs/{baseline_id}'
            if baseline not in baseline_hashes:
                baseline_hashes[baseline] = {name: sha(ROOT / baseline / name) for name in BASELINE_FILES}
            config_path = CFG / (config['run_id'] + '.yaml')
            configs.append((config_path, yaml.safe_dump(config, sort_keys=False, allow_unicode=True)))
            entries.append(dict(run_id=config['run_id'], candidate=candidate['candidate'],
                candidate_id=candidate['candidate'], modality=candidate['modality'], seed=seed,
                seed_label=f'seed{n:02d}', reuse=candidate['reuse'], reused=candidate['reuse'],
                baseline_run=baseline_id, baseline_run_id=baseline_id, baseline_path=baseline,
                config_path=_relative(config_path)))
    # All read-only assertions precede creating any configuration or snapshot.
    for path, content in configs:
        once(path, content)
    for entry in entries:
        entry['configuration_sha256'] = sha(ROOT / entry['config_path'])
    for name, expected in sources.items():
        destination = CFG / 'code_snapshot' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as handle:
            handle.write((ROOT / name).read_bytes())
        if sha(destination) != expected or sha(ROOT / name) != expected:
            raise ValueError('Source changed during plan snapshot: ' + name)
    once(CFG / 'environment_lock.json', environment)
    once(CFG / 'preserved_artifact_stats.json', protected_stats)
    plan = dict(version='u09_sensitivity_v1', created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        seeds=SEEDS, candidates=list(CANDIDATES), runs=entries, cohort_sha256=COHORT_SHA,
        cohort_validation=cohort, source_hashes=sources, baseline_hashes=baseline_hashes,
        protected_hashes=protected, protocol_sha256=sha(CFG / 'protocol.md'),
        environment_lock_sha256=sha(CFG / 'environment_lock.json'),
        protected_stats_sha256=sha(CFG / 'preserved_artifact_stats.json'),
        new_training_runs=25, reused_controls=10, maximum_new_epochs=1250,
        test_access=False, labs_access=False, selection_splits=['train', 'validation'],
        encoder_replacement_authorized=False)
    once(PLAN, plan)
    locked = sha(PLAN)
    load_plan(locked)
    print(json.dumps(dict(status='PLAN_LOCKED', plan_sha256=locked, runs=35, new_trainings=25)), flush=True)
    return plan

def load_plan(expected_sha):
    if not expected_sha or sha(PLAN) != expected_sha:
        raise ValueError('Plan checksum mismatch')
    plan = read(PLAN)
    if (plan['version'] != 'u09_sensitivity_v1' or plan['seeds'] != SEEDS
            or plan['candidates'] != list(CANDIDATES) or len(plan['runs']) != 35
            or plan['cohort_sha256'] != COHORT_SHA or plan['test_access']
            or plan['labs_access'] or plan['maximum_new_epochs'] != 1250):
        raise ValueError('Sensitivity plan scope changed')
    if set(_source_paths()) != set(plan['source_hashes']):
        raise ValueError('Source inventory changed after plan lock')
    for name, expected in plan['source_hashes'].items():
        if sha(ROOT / name) != expected or sha(CFG / 'code_snapshot' / name) != expected:
            raise ValueError('Locked Python source changed: ' + name)
    for filename, key in (('protocol.md', 'protocol_sha256'),
            ('environment_lock.json', 'environment_lock_sha256'),
            ('preserved_artifact_stats.json', 'protected_stats_sha256')):
        if sha(CFG / filename) != plan[key]:
            raise ValueError('Locked plan artifact changed: ' + filename)
    if _preserved_stats() != read(CFG / 'preserved_artifact_stats.json'):
        raise ValueError('An existing protected artifact was added, removed, or modified')
    for name, expected in plan['protected_hashes'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('Protected config/data index changed: ' + name)
    for baseline, files in plan['baseline_hashes'].items():
        for filename, expected in files.items():
            if sha(ROOT / baseline / filename) != expected:
                raise ValueError('Original validation baseline changed: ' + baseline + '/' + filename)
    expected_entries = [(c, n) for c in CANDIDATES for n in range(1, 6)]
    for entry, (candidate, n) in zip(plan['runs'], expected_entries):
        baseline_id, config = _expected_config(candidate, n)
        if (entry['run_id'] != config['run_id'] or entry['candidate'] != candidate['candidate']
                or entry['seed'] != SEEDS[n - 1] or entry['modality'] != candidate['modality']
                or entry['reuse'] != candidate['reuse'] or entry['baseline_run'] != baseline_id
                or entry['baseline_path'] != f'06_runs/{baseline_id}'
                or entry['config_path'] != _relative(CFG / (config['run_id'] + '.yaml'))):
            raise ValueError('Locked run mapping mismatch')
        path = ROOT / entry['config_path']
        if sha(path) != entry['configuration_sha256'] or yaml.safe_load(path.read_text()) != config:
            raise ValueError('Locked sensitivity recipe changed: ' + entry['run_id'])
    verify_environment()
    return plan

def prepare_cxr(model, epoch, scope):
    """Called after Trainer.model.train(): freeze parameters AND BN buffers."""
    if scope not in ('full', 'frozen', 'layer4') or not isinstance(epoch, int) or epoch < 1:
        raise ValueError('Invalid CXR sensitivity scope or epoch')
    if scope == 'full':
        model.prepare_epoch(epoch)
        return
    train_layer4 = scope == 'layer4' and epoch > model.freeze_epochs
    model.backbone.eval()
    model.backbone.fc.train()
    if train_layer4:
        model.backbone.layer4.train()
    for name, parameter in model.backbone.named_parameters():
        parameter.requires_grad_(name.startswith('fc.') or (train_layer4 and name.startswith('layer4.')))

def _frozen_digest(model, scope, warmup=False):
    digest = hashlib.sha256()
    count = 0
    for name, tensor in model.backbone.state_dict().items():
        if name.startswith('fc.') or (scope == 'layer4' and not warmup and name.startswith('layer4.')):
            continue
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        count += 1
    return dict(sha256=digest.hexdigest(), state_entries=count)

def _validate_predictions(predictions, dataset, modality, seed):
    expected = dict(zip(dataset.hashes, dataset.cohort.hospital_expire_flag.astype(int)))
    if (len(predictions) != len(dataset) or not predictions.sample_id_hash.is_unique
            or set(predictions.sample_id_hash) != set(expected)
            or set(predictions.split) != {'validation'}
            or set(predictions.modality_mask) != {{'cxr': '100', 'ecg': '010'}[modality]}
            or set(predictions.seed) != {seed}
            or not np.isfinite(predictions.probability).all()
            or not predictions.probability.between(0, 1).all()
            or any(expected[key] != int(label) for key, label in zip(
                predictions.sample_id_hash, predictions.label))):
        raise ValueError('Validation prediction identity/GT/coverage/numeric mismatch')

def _metric_difference(actual, expected, prefix=''):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError('Validation metric structure changed: ' + prefix)
        return max((_metric_difference(actual[k], expected[k], prefix + '/' + k)
                    for k in expected), default=0.)
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or not math.isfinite(actual) or not math.isfinite(expected):
            raise ValueError('Nonfinite validation metric: ' + prefix)
        return abs(float(actual) - float(expected))
    if actual != expected:
        raise ValueError('Validation metric mismatch: ' + prefix)
    return 0.

def _snapshot(run, plan, config_path):
    shutil.copy2(config_path, run / 'config.yaml')
    once(run / 'environment.txt', verify_environment())
    for name, expected in plan['source_hashes'].items():
        destination = run / 'code_snapshot' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CFG / 'code_snapshot' / name, destination)
        if sha(destination) != expected:
            raise ValueError('Run source snapshot mismatch: ' + name)

def _manifest(entry, plan, expected_sha):
    return dict(run_id=entry['run_id'], candidate=entry['candidate'], modality=entry['modality'],
        seed=entry['seed'], seed_label=entry['seed_label'], status='RUNNING',
        reused=entry['reuse'], reuse=entry['reuse'], baseline_run=entry['baseline_run'],
        baseline_checkpoint_path=entry['baseline_path'] + '/best.ckpt',
        baseline_checkpoint_sha256=plan['baseline_hashes'][entry['baseline_path']]['best.ckpt'],
        configuration_sha256=entry['configuration_sha256'], plan_sha256=expected_sha,
        cohort_sha256=COHORT_SHA, source_hashes=plan['source_hashes'],
        start_time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), command=[sys.executable, *sys.argv],
        selection_splits=['train', 'validation'], prediction_unit='admission',
        test_evaluations=0, test_access=False, labs_access=False, encoder_replaced=False)

def _entry(plan, run_id):
    matches = [entry for entry in plan['runs'] if entry['run_id'] == run_id]
    if len(matches) != 1 or (RUNS / run_id).resolve().parent != RUNS.resolve():
        raise ValueError('Run ID is not in the locked sensitivity plan')
    return matches[0]

def verify_completed(plan, entry, expected_sha):
    run = RUNS / entry['run_id']
    manifest = read(run / 'run_manifest.json')
    if (manifest['status'] != 'COMPLETE' or manifest['plan_sha256'] != expected_sha
            or manifest['run_id'] != entry['run_id'] or manifest['seed'] != entry['seed']
            or manifest['reused'] != entry['reuse'] or manifest['test_evaluations'] != 0
            or manifest.get('test_access') is not False or manifest.get('labs_access') is not False
            or manifest.get('encoder_replaced') is not False
            or manifest['cohort_sha256'] != COHORT_SHA or manifest['source_hashes'] != plan['source_hashes']
            or sha(run / 'config.yaml') != entry['configuration_sha256']):
        raise ValueError('Existing sensitivity run is incomplete or has mismatched provenance')
    required = {'config.yaml', 'environment.txt', 'history.json', 'metrics.json', 'predictions.parquet'}
    if not entry['reuse']:
        required.update({'best.ckpt', 'last.ckpt'})
        if entry['modality'] == 'cxr':
            required.add('frozen_scope_audit.json')
    if set(manifest.get('artifacts', {})) != required:
        raise ValueError('Completed run artifact inventory is incomplete or unexpected')
    if entry['reuse'] and manifest.get('control_replay', {}).get('status') != 'PASS':
        raise ValueError('Reused control lacks a passing replay receipt')
    if not entry['reuse']:
        checks = manifest.get('integrity_checks', {})
        if not checks or any(value is not True for key, value in checks.items()
                             if key != 'performance_gate_applied'):
            raise ValueError('New training lacks complete passing integrity checks')
    for name, expected in manifest['artifacts'].items():
        path = (run / name).resolve()
        if not path.is_relative_to(run.resolve()) or sha(path) != expected:
            raise ValueError('Completed sensitivity artifact changed: ' + name)
    for name, expected in plan['source_hashes'].items():
        if sha(run / 'code_snapshot' / name) != expected:
            raise ValueError('Completed run code snapshot changed: ' + name)
    return manifest

def controls(expected_sha):
    plan = load_plan(expected_sha)
    if (INV / 'controls_replay.json').exists():
        raise FileExistsError('Control gate already exists; do not overwrite it')
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for original-precision control replay')
    results = []
    for entry in (entry for entry in plan['runs'] if entry['reuse']):
        load_plan(expected_sha)
        run = RUNS / entry['run_id']
        if run.exists():
            raise FileExistsError('Existing control directory requires review: ' + entry['run_id'])
        run.mkdir(parents=True)
        manifest = _manifest(entry, plan, expected_sha)
        _update(run / 'run_manifest.json', manifest)
        started = time.perf_counter()
        try:
            _snapshot(run, plan, ROOT / entry['config_path'])
            config = yaml.safe_load((run / 'config.yaml').read_text())
            seed_everything(entry['seed'])
            loader = make_loader(entry['modality'], config, 'validation', root=ROOT)
            model = build_model(entry['modality'], config).cuda()
            baseline = ROOT / entry['baseline_path']
            checkpoint = torch.load(baseline / 'best.ckpt', map_location='cpu', weights_only=False)
            original_config = yaml.safe_load((baseline / 'config.yaml').read_text())
            if checkpoint['config'] != original_config:
                raise ValueError('Original checkpoint configuration mismatch')
            model.load_state_dict(checkpoint['model'], strict=True)
            metrics, predictions = evaluate(model, loader, 'cuda', config['amp'],
                model_id=entry['run_id'], seed=entry['seed'], threshold=config['prediction_threshold'])
            _validate_predictions(predictions, loader.dataset, entry['modality'], entry['seed'])
            original = pd.read_parquet(baseline / 'predictions.parquet',
                filters=[('split', '==', 'validation')], engine='pyarrow')
            _validate_predictions(original, loader.dataset, entry['modality'], entry['seed'])
            left = predictions.set_index('sample_id_hash').sort_index()
            right = original.set_index('sample_id_hash').sort_index()
            if not left.label.equals(right.label):
                raise ValueError('Original validation GT mismatch')
            max_difference = float(np.max(np.abs(left.probability.to_numpy() - right.probability.to_numpy())))
            old_metrics = read(baseline / 'metrics.json')
            metric_difference = _metric_difference(metrics, old_metrics['validation'])
            if max_difference > 1e-7 or metric_difference > 1e-7:
                raise ValueError(f'Control mismatch: probability={max_difference}, metrics={metric_difference}')
            if int(checkpoint['best_epoch']) != int(old_metrics['best_epoch']):
                raise ValueError('Original best epoch mismatch')
            shutil.copy2(baseline / 'history.json', run / 'history.json')
            predictions.to_parquet(run / 'predictions.parquet', index=False)
            once(run / 'metrics.json', dict(validation=metrics, best_epoch=int(checkpoint['best_epoch']),
                evaluated_checkpoint=entry['baseline_path'] + '/best.ckpt', test_evaluated=False,
                prediction_unit='admission', reused=True))
            load_plan(expected_sha)
            manifest.update(status='COMPLETE', epochs=len(read(run / 'history.json')),
                best_epoch=int(checkpoint['best_epoch']), validation=metrics,
                elapsed_seconds=time.perf_counter() - started,
                control_replay=dict(status='PASS', max_probability_difference=max_difference,
                                    max_metric_difference=metric_difference, tolerance=1e-7),
                artifacts={name: sha(run / name) for name in
                    ('config.yaml', 'environment.txt', 'history.json', 'metrics.json', 'predictions.parquet')})
            _update(run / 'run_manifest.json', manifest)
            results.append(dict(run_id=entry['run_id'], **manifest['control_replay']))
            print(json.dumps(dict(status='CONTROL_COMPLETE', control=results[-1])), flush=True)
            del model, checkpoint, loader
            torch.cuda.empty_cache()
        except Exception as error:
            manifest.update(status='ERROR', error=repr(error), traceback=traceback.format_exc())
            _update(run / 'run_manifest.json', manifest)
            once(INV / 'controls_replay.json', dict(status='ERROR', plan_sha256=expected_sha,
                completed=results, failed_run=entry['run_id'], error=repr(error)))
            raise
    if len(results) != 10:
        raise ValueError('Incomplete control replay coverage')
    for entry in (entry for entry in plan['runs'] if entry['reuse']):
        verify_completed(plan, entry, expected_sha)
    once(INV / 'controls_replay.json', dict(status='PASS', plan_sha256=expected_sha,
        control_count=10, controls=results, test_access=False, labs_access=False))

def _require_gates(plan, expected_sha):
    for name in ('preflight_gate.json', 'controls_replay.json'):
        gate = read(INV / name)
        if gate.get('status') != 'PASS' or gate.get('plan_sha256') != expected_sha:
            raise ValueError('Missing or mismatched gate: ' + name)
    if read(INV / 'controls_replay.json').get('control_count') != 10:
        raise ValueError('Control replay count mismatch')
    for entry in (entry for entry in plan['runs'] if entry['reuse']):
        verify_completed(plan, entry, expected_sha)

def train(expected_sha, run_id):
    plan = load_plan(expected_sha)
    _require_gates(plan, expected_sha)
    entry = _entry(plan, run_id)
    if entry['reuse']:
        raise ValueError('Original controls must never be retrained')
    run = RUNS / run_id
    if run.exists():
        raise FileExistsError('Existing runs are never overwritten or auto-resumed')
    if os.environ.get('PYTHONHASHSEED') != str(entry['seed']):
        raise ValueError('Start training in a subprocess with locked PYTHONHASHSEED')
    if any(os.environ.get(name) != '4' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('Thread environment must be four before process startup')
    run.mkdir(parents=True)
    manifest = _manifest(entry, plan, expected_sha)
    _update(run / 'run_manifest.json', manifest)
    started = time.perf_counter()
    try:
        torch.set_num_threads(4)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        _snapshot(run, plan, ROOT / entry['config_path'])
        config = yaml.safe_load((run / 'config.yaml').read_text())
        seed_everything(config['seed'])
        loaders = {split: make_loader(entry['modality'], config, split, root=ROOT)
                   for split in ('train', 'validation')}
        train_frame = loaders['train'].dataset.cohort
        validation_frame = loaders['validation'].dataset.cohort
        if (len(train_frame) != 5416 or int(train_frame.hospital_expire_flag.sum()) != 514
                or len(validation_frame) != 418 or int(validation_frame.hospital_expire_flag.sum()) != 53
                or set(train_frame.subject_id) & set(validation_frame.subject_id)
                or any(loader.dataset.cohort_sha256 != COHORT_SHA for loader in loaders.values())):
            raise ValueError('Train/validation identity or split error')
        model = build_model(entry['modality'], config).cuda()
        optimizer, scheduler = build_optimizer(model, entry['modality'], config)
        trainer = Trainer(model, optimizer, config, run, scheduler=scheduler)
        evaluator = functools.partial(evaluate, model_id=run_id, seed=entry['seed'],
                                      threshold=config['prediction_threshold'])
        scope = config.get('cxr_scope')
        frozen_initial = _frozen_digest(model, scope) if scope else None
        warmup_initial = _frozen_digest(model, scope, warmup=True) if scope else None
        frozen_rows = []

        def checked_evaluator(current_model, loader, device, amp):
            metrics, predictions = evaluator(current_model, loader, device, amp)
            _validate_predictions(predictions, loader.dataset, entry['modality'], entry['seed'])
            if scope:
                epoch = len(trainer.history) + 1
                frozen_current = _frozen_digest(current_model, scope)
                if frozen_current != frozen_initial:
                    raise ValueError('Frozen CXR weights or BatchNorm buffers changed')
                warmup_ok = None
                if epoch <= config['freeze_epochs']:
                    warmup_ok = _frozen_digest(current_model, scope, warmup=True) == warmup_initial
                    if not warmup_ok:
                        raise ValueError('CXR warmup weights or BatchNorm buffers changed')
                frozen_rows.append(dict(epoch=epoch, frozen_state_unchanged=True,
                    frozen_state=frozen_current, warmup_state_unchanged=warmup_ok,
                    trainable_parameters=sum(p.numel() for p in current_model.parameters() if p.requires_grad)))
                _update(run / 'frozen_scope_audit.json', dict(scope=scope, initial=frozen_initial, epochs=frozen_rows))
            return metrics, predictions

        hook = functools.partial(prepare_cxr, scope=scope) if scope else None
        torch.cuda.reset_peak_memory_stats()
        history = trainer.fit(loaders['train'], loaders['validation'], checked_evaluator,
                              prepare_epoch=hook, set_epoch=set_loader_epoch)
        metrics, predictions = evaluator(model, loaders['validation'], trainer.device, trainer.amp)
        _validate_predictions(predictions, loaders['validation'].dataset, entry['modality'], entry['seed'])
        best_row = next(row for row in history if row['epoch'] == trainer.best_epoch)
        if _metric_difference(metrics, best_row['validation']) > 1e-7 or abs(metrics['AUPRC'] - trainer.best) > 1e-12:
            raise ValueError('Best checkpoint validation replay mismatch')
        if scope:
            frozen_final = _frozen_digest(model, scope)
            if frozen_final != frozen_initial:
                raise ValueError('Best checkpoint frozen state changed')
            _update(run / 'frozen_scope_audit.json', dict(status='PASS', scope=scope,
                initial=frozen_initial, epochs=frozen_rows, best_checkpoint_frozen_state=frozen_final))
        checks = dict(
            finite_training=all(math.isfinite(row['train_loss']) and math.isfinite(row['max_preclip_grad_norm'])
                                and row['max_preclip_grad_norm'] > 0 for row in history),
            finite_validation=all(all(row['validation'][key] is not None
                and math.isfinite(row['validation'][key]) for key in ('loss', 'AUROC', 'AUPRC', 'Brier')) for row in history),
            complete_training_coverage=all(row['train_samples'] == 5416 for row in history),
            amp_skip_budget=all(row['amp_skips'] <= config['max_amp_skips_per_epoch'] for row in history),
            epoch_budget=0 < len(history) <= 50, checkpoint_replay=True,
            validation_identity=True, performance_gate_applied=False)
        if not all(value for name, value in checks.items() if name != 'performance_gate_applied'):
            raise ValueError('Numerical or coverage integrity failure')
        predictions.to_parquet(run / 'predictions.parquet', index=False)
        once(run / 'metrics.json', dict(validation=metrics, best_epoch=trainer.best_epoch,
            evaluated_checkpoint='best.ckpt', prediction_unit='admission', test_evaluated=False))
        load_plan(expected_sha)
        names = ['config.yaml', 'environment.txt', 'best.ckpt', 'last.ckpt',
                 'history.json', 'metrics.json', 'predictions.parquet']
        if scope:
            names.append('frozen_scope_audit.json')
        manifest.update(status='COMPLETE', epochs=len(history), best_epoch=trainer.best_epoch,
            elapsed_seconds=time.perf_counter() - started, validation=metrics, integrity_checks=checks,
            parameters=sum(p.numel() for p in model.parameters()), gpu=torch.cuda.get_device_name(),
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            artifacts={name: sha(run / name) for name in names})
        _update(run / 'run_manifest.json', manifest)
        trainer.log('sensitivity_complete', run_id=run_id, best_epoch=trainer.best_epoch, validation=metrics)
    except Exception as error:
        manifest.update(status='ERROR', error=repr(error), traceback=traceback.format_exc(),
                        elapsed_seconds=time.perf_counter() - started)
        _update(run / 'run_manifest.json', manifest)
        raise

def queue(expected_sha):
    plan = load_plan(expected_sha)
    _require_gates(plan, expected_sha)
    status_path = INV / 'queue_status.json'
    if status_path.exists():
        previous = read(status_path)
        if previous.get('plan_sha256') != expected_sha:
            raise ValueError('Existing queue belongs to another plan')
        if previous.get('status') == 'TRAINING_COMPLETE':
            for entry in plan['runs']:
                verify_completed(plan, entry, expected_sha)
            expected_names = {'sensitivity_statistics.json', 'per_seed_results.csv',
                              'five_seed_summary.csv', 'training_curves.csv', 'results.md'}
            if set(previous.get('analysis_artifacts', {})) != expected_names:
                raise ValueError('Completed queue lacks the complete analysis inventory')
            for name, expected in previous['analysis_artifacts'].items():
                if sha(ANALYSIS / name) != expected:
                    raise ValueError('Completed analysis changed: ' + name)
            return previous
        if previous.get('status') == 'ERROR':
            raise ValueError('Failed queue requires review; no automatic retry')
    lock = INV / 'queue.lock'
    once(lock, dict(pid=os.getpid(), plan_sha256=expected_sha,
                    started=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    completed, current = [], None
    try:
        for entry in (entry for entry in plan['runs'] if not entry['reuse']):
            current = entry['run_id']
            load_plan(expected_sha)
            if (RUNS / current).exists():
                verify_completed(plan, entry, expected_sha)
                completed.append(current)
                _update(status_path, dict(status='RUNNING', plan_sha256=expected_sha,
                    current=None, completed=completed, error=None))
                continue
            _update(status_path, dict(status='RUNNING', plan_sha256=expected_sha,
                current=current, completed=completed, error=None))
            environment = dict(os.environ, PYTHONHASHSEED=str(entry['seed']), OMP_NUM_THREADS='4',
                MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1',
                CUBLAS_WORKSPACE_CONFIG=':4096:8')
            command = [sys.executable, '-B', '-u', '-m', 'src.training.u09_sensitivity',
                       'train', '--run-id', current, '--plan-sha', expected_sha]
            with (INV / (current + '_console.log')).open('x', encoding='utf-8') as console:
                result = subprocess.run(command, cwd=ROOT, env=environment,
                    stdout=console, stderr=subprocess.STDOUT, check=False,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            if result.returncode:
                raise RuntimeError(f'{current} exited {result.returncode}; inspect retained logs before review')
            load_plan(expected_sha)
            verify_completed(plan, entry, expected_sha)
            completed.append(current)
            _update(status_path, dict(status='RUNNING', plan_sha256=expected_sha,
                current=None, completed=completed, error=None))
        if len(completed) != 25:
            raise ValueError('Expected exactly 25 completed new trainings')
        for entry in plan['runs']:
            verify_completed(plan, entry, expected_sha)
        from src.analysis.summarize_unimodal_sensitivity import summarize
        summarize(expected_sha)
        load_plan(expected_sha)
        final = dict(status='TRAINING_COMPLETE', plan_sha256=expected_sha, current=None,
            completed=completed, error=None, test_access=False, encoder_replaced=False,
            analysis_artifacts={name: sha(ANALYSIS / name) for name in
                ('sensitivity_statistics.json', 'per_seed_results.csv', 'five_seed_summary.csv',
                 'training_curves.csv', 'results.md')})
        _update(status_path, final)
        print(json.dumps(final), flush=True)
        return final
    except BaseException as error:
        _update(status_path, dict(status='ERROR', plan_sha256=expected_sha, current=current,
            completed=completed, error=repr(error), traceback=traceback.format_exc()))
        raise
    finally:
        # This is the mutex created by this invocation, never a research result.
        if lock.exists() and read(lock).get('pid') == os.getpid():
            lock.unlink()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('init', 'controls', 'train', 'queue'))
    parser.add_argument('--plan-sha')
    parser.add_argument('--run-id')
    args = parser.parse_args()
    if args.command == 'init':
        if args.plan_sha or args.run_id:
            parser.error('init accepts no run or existing plan')
        initialize()
    else:
        if not args.plan_sha:
            parser.error('--plan-sha is required')
        if args.command == 'train':
            if not args.run_id:
                parser.error('--run-id is required for train')
            train(args.plan_sha, args.run_id)
        elif args.run_id:
            parser.error('--run-id is only valid for train')
        elif args.command == 'controls':
            controls(args.plan_sha)
        else:
            queue(args.plan_sha)

if __name__ == '__main__':
    main()
