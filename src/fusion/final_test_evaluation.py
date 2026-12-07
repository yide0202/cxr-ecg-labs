"""One fixed post-lock evaluation; no training, selection, threshold search, or mask generation."""
from runtime import *
import traceback
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from torch.utils.data import DataLoader
from evaluator import metrics
from final_test_data import TestDataset
from baselines_models import ZeroFillAdapter

PLAN = '05_configs/postlock_evaluation_plan.json'
DESTINATION = '07_analysis/final_test'
FULL = ('complete_concat', 'weighted_fusion', 'complete_transformer')
ZERO = dict(complete_concat='zerofill_concat', weighted_fusion='zerofill_weighted',
            complete_transformer='zerofill_transformer')
SOURCE_MODALITIES = {'C2': ('cxr', '100'), 'E0': ('ecg', '010'), 'Labs': ('labs', '001')}


def _authorize(expected_sha):
    check(isinstance(expected_sha, str) and len(expected_sha) == 64
          and all(char in '0123456789abcdefABCDEF' for char in expected_sha), 'External final-lock SHA256 required')
    from final_lock import require_final_lock
    require_final_lock(expected_sha)
    verify_u11()
    return expected_sha.lower()


def task_plan(plan):
    """Pure protocol expansion: 480 missing + 15 complete + 15 source tasks, no I/O."""
    check(plan['status'] == 'FIXED_BEFORE_TEST' and plan['suite'] == 'mainline_retrain_v2', 'Evaluation plan not fixed')
    check(plan['seeds'] == SEEDS and plan['mask_combinations'] == list(COMBINATIONS), 'Evaluation seed/combination changed')
    check(plan['threshold'] == .5 and plan['calibration'] is False, 'Locked threshold/calibration changed')
    expected_methods = list(ZERO.values()) + ['proposed', 'proposed_no_consistency', 'combination_specific', 'medfuse_style', 'drfuse_style']
    check(plan['missing_methods'] == expected_methods and plan['missing_rates'] == [.1, .3, .5, .7, .9], 'Unregistered missing experiment')
    check(plan['source_comparators'] == list(SOURCE_MODALITIES), 'Source comparator selection changed')
    tasks = []
    for seed_index, seed in enumerate(SEEDS, 1):
        label = f'seed{seed_index:02}'
        for method in plan['missing_methods']:
            protocol = 'complete_to_missing' if method.startswith('zerofill_') else 'missing_aware_to_missing'
            regime = 'complete_input' if method.startswith('zerofill_') else 'fixed_combination_routed_bank' if method == 'combination_specific' else 'full50_missing_aware'
            for code in COMBINATIONS:
                tasks.append(dict(task_id=f'{method}__{label}__comb_{code}', model_id=method, seed=seed,
                    seed_label=label, protocol=protocol, training_regime=regime, suite='7comb',
                    requested_combination=code, missing_rate=None))
            for rate in plan['missing_rates']:
                tasks.append(dict(task_id=f'{method}__{label}__rate_{round(rate*100):02}', model_id=method,
                    seed=seed, seed_label=label, protocol=protocol, training_regime=regime, suite='missing_rate',
                    requested_combination=None, missing_rate=rate))
        for method in FULL:
            tasks.append(dict(task_id=f'{method}__{label}__complete_111', model_id=method, seed=seed,
                seed_label=label, protocol='complete_to_complete', training_regime='complete_input', suite='complete',
                requested_combination='111', missing_rate=None))
        for role, (_, code) in SOURCE_MODALITIES.items():
            tasks.append(dict(task_id=f'{role}__{label}__source_{code}', model_id=role, seed=seed,
                seed_label=label, protocol='single_modal_reference', training_regime='fixed_source_encoder', suite='source',
                requested_combination=code, missing_rate=None))
    check(len(tasks) == 510 and len({task['task_id'] for task in tasks}) == 510, 'Fixed evaluation task coverage differs')
    return tasks


def _identity_hash(values):
    return hashlib.sha256('\n'.join(str(value) for value in values).encode('utf-8')).hexdigest()


def _load_masks(cohort, plan):
    """Only called after authorization; decode frozen masks and reorder by sample identity."""
    mask_manifest_path = Path(plan['mask_manifest_source']).resolve()
    check(mask_manifest_path == (MAIN / '04_masks/mask_manifest_v1.json').resolve(), 'Unexpected U11 manifest path')
    check(sha(mask_manifest_path) == plan['mask_manifest_sha256'], 'U11 mask manifest changed')
    manifest = read(mask_manifest_path)
    ids = cohort.sample_id_hash.astype(str).tolist()
    check(len(set(ids)) == len(ids), 'Duplicate evaluation sample identity')
    by_code, rates = {}, {}

    def load(relative):
        check(relative in manifest['files'], 'Mask is not listed in frozen U11 manifest')
        path = (MAIN / relative).resolve()
        check(path.is_relative_to(MAIN / '04_masks'), 'Mask path escaped frozen mask directory')
        digest = sha(path)
        check(digest == manifest['files'][relative], 'Frozen mask hash mismatch')
        with np.load(path, allow_pickle=False) as value:
            check(set(value.files) == {'sample_id_hash', 'combination', 'availability_mask', 'split'}, 'Frozen mask schema mismatch')
            keys, codes = value['sample_id_hash'].astype(str), value['combination'].astype(str)
            masks, splits = value['availability_mask'], value['split'].astype(str)
        check(splits.shape == keys.shape and np.all(splits == 'test'), 'Frozen mask split mismatch')
        check(codes.shape == keys.shape and set(codes).issubset(COMBINATIONS), 'Invalid frozen combination encoding')
        expected = np.asarray([[bit == '1' for bit in code] for code in codes], dtype=bool)
        check(masks.dtype == np.bool_ and masks.shape == (len(keys), 3) and np.array_equal(masks, expected), 'Frozen mask bits differ from codes')
        return keys, codes, masks, dict(path=relative, sha256=digest)

    keys, codes, masks, seven_receipt = load('04_masks/test_masks_7comb.npz')
    check(len(keys) == 7 * len(ids) and set(keys) == set(ids), 'Seven-combination patient coverage mismatch')
    for code in COMBINATIONS:
        positions = np.flatnonzero(codes == code)
        mapping = {keys[position]: position for position in positions}
        check(len(mapping) == len(positions) == len(ids) and set(mapping) == set(ids), 'Seven-combination duplicate/missing row')
        order = np.asarray([mapping[key] for key in ids], dtype=np.int64)
        by_code[code] = dict(mask=masks[order].copy(), codes=codes[order].copy(), receipt=seven_receipt)
    previous = {}
    for rate in plan['missing_rates']:
        keys, codes, masks, receipt = load(f'04_masks/missing_rate_masks/missing_rate_{round(rate*100):02}.npz')
        check(len(keys) == len(ids) and len(set(keys)) == len(ids) and set(keys) == set(ids), 'Frozen rate patient coverage mismatch')
        mapping = {key: position for position, key in enumerate(keys)}
        order = np.asarray([mapping[key] for key in ids], dtype=np.int64)
        selected_mask, selected_code = masks[order].copy(), codes[order].copy()
        missing = ~selected_mask.all(1)
        check(int(missing.sum()) == int(np.floor(len(ids) * rate + .5)), 'Frozen rate count differs from registered rounding')
        current = {key: code for key, code in zip(ids, selected_code) if code != '111'}
        check(set(previous).issubset(current) and all(current[key] == code for key, code in previous.items()), 'Frozen rate nesting/stable combination failed')
        previous = current
        rates[rate] = dict(mask=selected_mask, codes=selected_code, receipt=receipt,
                           actual_missing_rate=float(missing.mean()))
    return dict(by_code=by_code, rates=rates, seven_receipt=seven_receipt,
                manifest_sha256=plan['mask_manifest_sha256'], patient_order_sha256=_identity_hash(ids))


def _checkpoint_binding(cfg):
    run = output(cfg['run_relpath'])
    manifest = read(run / 'run_manifest.json')
    check(manifest['status'] == 'COMPLETE' and manifest['run_id'] == cfg['run_id'] and manifest['seed'] == cfg['seed'], 'Incomplete/wrong formal checkpoint source')
    check(read(run / 'config.yaml') == cfg, 'Formal checkpoint config changed')
    checkpoint = run / 'best.ckpt'
    check(sha(checkpoint) == manifest['artifacts']['best.ckpt'], 'Formal checkpoint hash changed')
    return dict(checkpoint=checkpoint.relative_to(ROOT).as_posix(), sha256=manifest['artifacts']['best.ckpt'],
                run_id=cfg['run_id'], seed=cfg['seed'], config_sha256=sha(run / 'config.yaml'),
                origin='mainline_retrain_v2')


def _model(cfg, cache, expected_sha):
    if cfg['run_id'] in cache:
        return cache[cfg['run_id']]['model']
    _authorize(expected_sha)
    binding = _checkpoint_binding(cfg)
    if cfg['stage'] == 13:
        from baselines_trainer import make_model
    else:
        from trainer import make_model
    model = make_model(cfg)
    state = torch.load(output(binding['checkpoint']), map_location='cpu', weights_only=False)
    check(state['config'] == cfg, 'Loaded checkpoint/config mismatch')
    model.load_state_dict(state['model'], strict=True)
    model.eval().requires_grad_(False)
    check(not any(parameter.requires_grad for parameter in model.parameters()), 'Evaluation model is not frozen')
    from trainer import state_digest
    cache[cfg['run_id']] = dict(model=model, initial_state_sha256=state_digest(model), binding=binding)
    del state
    return model


def _infer(model, dataset, code_masks):
    """Only frozen input features enter the model, never labels or sample identifiers."""
    logs = {code: np.full(len(dataset), np.nan, dtype=np.float32) for code in code_masks}
    seen = []
    model.eval()
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0, drop_last=False):
            rows = batch['row'].numpy()
            seen.extend(rows.tolist())
            features = {modality: batch[modality].cuda(non_blocking=False) for modality in MODALITIES}
            for code, mask in code_masks.items():
                availability = torch.from_numpy(np.array(mask[rows], copy=True)).cuda()
                logits = model(features, availability)
                check(logits.shape == (len(rows),) and not logits.requires_grad and torch.isfinite(logits).all().item(),
                      'Malformed, nonfinite, or gradient-enabled test output')
                logs[code][rows] = logits.cpu().numpy()
    check(seen == list(range(len(dataset))), 'Test inference omitted, duplicated, or reordered rows')
    check(all(np.isfinite(value).all() for value in logs.values()), 'Incomplete/nonfinite test predictions')
    return logs


def select_rate_logits(logs, codes):
    """Pure selection from seven existing per-patient predictions; no random sampling."""
    check(set(logs) == set(COMBINATIONS), 'Rate selection requires all seven combinations')
    codes = np.asarray(codes).astype(str)
    check(codes.ndim == 1 and set(codes).issubset(COMBINATIONS), 'Invalid rate combination vector')
    matrix = np.stack([logs[code] for code in COMBINATIONS], axis=1)
    check(matrix.shape == (len(codes), 7) and np.isfinite(matrix).all(), 'Seven-combination prediction shape/finite mismatch')
    column = np.asarray([COMBINATIONS.index(code) for code in codes], dtype=np.int64)
    return matrix[np.arange(len(codes)), column]


def _records(dataset, tasks, logs, masks, checkpoint_by_code, expected_sha):
    frames, results = [], []
    base = dataset.cohort[['sample_id_hash', 'subject_id', 'hadm_id', 'hospital_expire_flag', 'split']].rename(
        columns={'hospital_expire_flag': 'label'}).copy()
    labels = base.label.to_numpy()
    for task in tasks:
        if task['suite'] == 'missing_rate':
            item = masks['rates'][task['missing_rate']]
            codes = item['codes']
            logits = select_rate_logits(logs, codes)
        else:
            code = task['requested_combination']
            item = masks['by_code'][code]
            codes = item['codes']
            logits = np.asarray(logs[code])
        check(logits.shape == (len(base),) and np.isfinite(logits).all(), 'Invalid result coverage/values')
        frame = base.copy()
        for key, value in task.items():
            frame[key] = value
        frame['missing_rate'] = np.full(len(frame), np.nan if task['missing_rate'] is None else task['missing_rate'], dtype=np.float64)
        frame['requested_combination'] = pd.Series([task['requested_combination']] * len(frame), dtype='string')
        frame['modality_mask'] = codes
        frame['combination'] = codes
        frame['logit'] = logits.astype(np.float64)
        frame['probability'] = expit(logits.astype(np.float64))
        frame['checkpoint_sha256'] = [checkpoint_by_code[code]['sha256'] for code in codes]
        frame['mask_sha256'] = item['receipt']['sha256']
        frame['final_lock_sha256'] = expected_sha
        check(frame.sample_id_hash.is_unique and len(frame) == len(base), 'Output patient identity mismatch')
        score = metrics(labels, logits)
        check(all(value is None or not isinstance(value, (float, np.floating)) or np.isfinite(value) for value in score.values()), 'Nonfinite evaluation metric')
        results.append(dict(**task, metrics=score, n=len(frame), mask_path=item['receipt']['path'],
                            mask_sha256=item['receipt']['sha256'],
                            patient_order_sha256=masks['patient_order_sha256'],
                            actual_missing_rate=float(np.mean(codes != '111')),
                            checkpoint_hashes={code: checkpoint_by_code[code]['sha256'] for code in sorted(set(codes))}))
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    check(not combined.duplicated(['task_id', 'sample_id_hash']).any(), 'Duplicate prediction task/patient')
    return combined, results


def _bundle(dataset, tasks, masks, checkpoint_by_code, provider, expected_sha):
    method, label = tasks[0]['model_id'], tasks[0]['seed_label']
    folder = output(f'{DESTINATION}/{method}/{label}')
    binding = dict(suite='mainline_retrain_v2', method=method, seed=dataset.seed, seed_label=label,
                   final_lock_sha256=expected_sha, evaluation_plan_sha256=sha(ROOT / PLAN),
                   cohort_sha256=sha(output('03_processed/test/cohort.parquet')),
                   patient_order_sha256=masks['patient_order_sha256'], u11_manifest_sha256=masks['manifest_sha256'],
                   task_ids=[task['task_id'] for task in tasks], checkpoints=checkpoint_by_code,
                   test_designation='historically exposed internal test')
    if folder.exists():
        manifest = read(folder / 'manifest.json')
        check(manifest['status'] == 'COMPLETE', 'Incomplete/FAILED_STOP evaluation bundle cannot be overwritten')
        check(manifest['binding'] == binding, 'Completed test evaluation identity changed')
        check(set(manifest['artifacts']) == {'predictions.parquet', 'metrics.json'}, 'Evaluation artifact schema mismatch')
        check({path.name for path in folder.iterdir() if path.is_file()} == {'manifest.json', 'predictions.parquet', 'metrics.json'}, 'Unexpected/missing evaluation artifact')
        for name, expected in manifest['artifacts'].items():
            check(sha(folder / name) == expected, 'Completed test evaluation artifact changed')
        records = read(folder / 'metrics.json')['tasks']
        check([record['task_id'] for record in records] == binding['task_ids'], 'Completed metric task coverage changed')
        return records, folder
    folder.mkdir(parents=True)
    manifest = dict(status='RUNNING', binding=binding, started=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    json_write(folder / 'manifest.json', manifest, exclusive=True)
    try:
        logs = provider()
        predictions, records = _records(dataset, tasks, logs, masks, checkpoint_by_code, expected_sha)
        predictions.to_parquet(output(folder / 'predictions.parquet'), index=False)
        json_write(folder / 'metrics.json', dict(tasks=records, threshold=.5, calibrated=False,
                   model_selection=False, test_designation='historically exposed internal test'), exclusive=True)
        manifest.update(status='COMPLETE', completed=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                        artifacts={name: sha(folder / name) for name in ('predictions.parquet', 'metrics.json')})
        json_write(folder / 'manifest.json', manifest)
        return records, folder
    except Exception as exc:
        manifest.update(status='FAILED_STOP', error=repr(exc), traceback=traceback.format_exc(),
                        failed=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        json_write(folder / 'manifest.json', manifest)
        raise


def _registry(tasks, entries, expected_sha):
    expected = {task['task_id']: task for task in tasks}
    actual = {entry['task_id']: entry for entry in entries}
    check(len(actual) == len(entries) and set(actual) == set(expected), 'Step103 missing or duplicate evaluation task')
    check(len({entry['patient_order_sha256'] for entry in entries}) == 1
          and len({entry['n'] for entry in entries}) == 1, 'Methods/seeds used different test patients or row order')
    rows, metric_rows = [], []
    for task in tasks:
        entry = actual[task['task_id']]
        check(all(entry[key] == value for key, value in task.items()), 'Step103 planned/actual task mismatch')
        rows.append(dict(**task, status='COMPLETE', n=entry['n'], patient_order_sha256=entry['patient_order_sha256'],
                         mask_path=entry['mask_path'], mask_sha256=entry['mask_sha256'],
                         checkpoint_hashes=json.dumps(entry['checkpoint_hashes'], sort_keys=True),
                         predictions=entry['predictions'], predictions_sha256=entry['predictions_sha256'],
                         metrics=entry['metrics_file'], metrics_sha256=entry['metrics_sha256'],
                         final_lock_sha256=expected_sha, missing_tasks=0))
        metric_rows.append(dict(**task, **entry['metrics'], actual_missing_rate=entry['actual_missing_rate']))
    frame = pd.DataFrame(rows)
    for path in (f'{DESTINATION}/experiment_registry.csv', '07_analysis/experiment_registry.csv'):
        _immutable_csv(path, frame)
    _immutable_csv(f'{DESTINATION}/metrics_by_seed.csv', pd.DataFrame(metric_rows))
    acceptance = dict(status='PASS', planned_tasks=len(tasks),
               actual_tasks=len(entries), missing=0, duplicates=0, patient_order_hashes=sorted(set(frame.patient_order_sha256)),
               final_lock_sha256=expected_sha, U11_masks_reused_unchanged=True)
    path = output(f'{DESTINATION}/registry_acceptance.json')
    if path.exists():
        check(read(path) == acceptance, 'Existing final registry acceptance differs')
    else:
        json_write(path, acceptance, exclusive=True)


def _immutable_csv(path, frame):
    path = output(path)
    payload = frame.to_csv(index=False)
    if path.exists():
        check(path.read_text(encoding='utf-8') == payload, 'Existing final evaluation table differs: ' + str(path))
    else:
        with path.open('x', encoding='utf-8', newline='') as stream:
            stream.write(payload)


def load_evaluation_index(expected_sha):
    """Return verified post-lock bundle records; all stored paths are ROOT-relative.

    Each record has method, seed, seed_label, path, predictions, metrics, manifest,
    and artifacts. Step81 uses only the 3 FULL names and C2/E0/Labs (30 bundles).
    """
    expected_sha = _authorize(expected_sha)
    status = read(output(f'{DESTINATION}/evaluation_status.json'))
    check(status['status'] == 'COMPLETE' and status['final_lock_sha256'] == expected_sha,
          'Unified test evaluation is not complete for this final model lock')
    bundles = status['bundles']
    check(len(bundles) == 70 and len({(row['method'], row['seed']) for row in bundles}) == 70,
          'Unified evaluation bundle coverage mismatch')
    expected_bundles = {(task['model_id'], task['seed']) for task in task_plan(read(ROOT / PLAN))}
    check({(row['method'], row['seed']) for row in bundles} == expected_bundles,
          'Evaluation index method/seed set differs from the prelocked plan')
    for row in bundles:
        folder = output(row['path'])
        check(output(row['predictions']) == folder / 'predictions.parquet'
              and output(row['metrics']) == folder / 'metrics.json', 'Evaluation index path mismatch')
        manifest = read(output(row['manifest']))
        check(manifest['status'] == 'COMPLETE' and manifest['binding']['final_lock_sha256'] == expected_sha
              and manifest['binding']['method'] == row['method'] and manifest['binding']['seed'] == row['seed'],
              'Evaluation index manifest identity mismatch')
        check(manifest['artifacts'] == row['artifacts'], 'Evaluation index artifact hashes differ')
        for name, expected in row['artifacts'].items():
            check(sha(folder / name) == expected, 'Indexed prediction/metric artifact changed')
    return bundles


def evaluate_final_test(expected_sha):
    """Explicit post-lock entry. Test data/features must already have completed manifests."""
    expected_sha = _authorize(expected_sha)
    plan = read(ROOT / PLAN)
    tasks = task_plan(plan)
    destination = output(DESTINATION)
    status_path = destination / 'evaluation_status.json'
    if status_path.exists():
        existing = read(status_path)
        check(existing['status'] != 'FAILED_STOP', 'Prior final evaluation failed; no automatic retry/overwrite')
        check(existing['final_lock_sha256'] == expected_sha, 'Final evaluation belongs to another model lock')
        if existing['status'] == 'COMPLETE':
            for path, expected in existing['artifacts'].items():
                check(sha(output(path)) == expected, 'Completed unified test result changed')
            return existing
    destination.mkdir(parents=True, exist_ok=True)
    status = dict(status='RUNNING', final_lock_sha256=expected_sha, started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                  task_count=len(tasks), test_designation=plan['test_designation'], retuning_permitted=False)
    json_write(status_path, status)
    entries, bundles = [], []
    try:
        from experiment_spec import configs as core_configs
        from baselines_spec import configs as direct_configs
        from encoders import sources_for
        from trainer import state_digest
        catalog = core_configs() + direct_configs()
        check(len(catalog) == 70 and len({cfg['run_id'] for cfg in catalog}) == 70, 'Final checkpoint catalog is not the fixed 70 fits')
        for seed in SEEDS:
            _authorize(expected_sha)
            dataset = TestDataset(seed, expected_sha)
            masks = _load_masks(dataset.cohort, plan)
            cfgs = {cfg['candidate_id']: cfg for cfg in catalog if cfg['seed'] == seed}
            cache = {}
            grouped_tasks = {method: [task for task in tasks if task['seed'] == seed and task['model_id'] == method]
                             for method in [*FULL, *plan['missing_methods'], *SOURCE_MODALITIES]}

            def record(method, binding, provider):
                results, folder = _bundle(dataset, grouped_tasks[method], masks, binding, provider, expected_sha)
                bundle_manifest = read(folder / 'manifest.json')
                bundles.append(dict(method=method, seed=seed, seed_label=f'seed{SEEDS.index(seed)+1:02}',
                    path=folder.relative_to(ROOT).as_posix(), predictions=(folder / 'predictions.parquet').relative_to(ROOT).as_posix(),
                    metrics=(folder / 'metrics.json').relative_to(ROOT).as_posix(), manifest=(folder / 'manifest.json').relative_to(ROOT).as_posix(),
                    artifacts=bundle_manifest['artifacts']))
                for result in results:
                    entries.append(dict(**result, predictions=(folder / 'predictions.parquet').relative_to(ROOT).as_posix(),
                                        predictions_sha256=sha(folder / 'predictions.parquet'),
                                        metrics_file=(folder / 'metrics.json').relative_to(ROOT).as_posix(),
                                        metrics_sha256=sha(folder / 'metrics.json')))

            for method in FULL:
                cfg = cfgs[method]
                binding = _checkpoint_binding(cfg)
                record(method, {'111': binding}, lambda cfg=cfg: _infer(_model(cfg, cache, expected_sha), dataset,
                       {'111': masks['by_code']['111']['mask']}))
                record(ZERO[method], {code: binding for code in COMBINATIONS},
                       lambda cfg=cfg: _infer(ZeroFillAdapter(_model(cfg, cache, expected_sha).fusion), dataset,
                       {code: masks['by_code'][code]['mask'] for code in COMBINATIONS}))
            for method in ('proposed', 'proposed_no_consistency', 'medfuse_style', 'drfuse_style'):
                cfg = cfgs[method]
                binding = _checkpoint_binding(cfg)
                record(method, {code: binding for code in COMBINATIONS},
                       lambda cfg=cfg: _infer(_model(cfg, cache, expected_sha), dataset,
                       {code: masks['by_code'][code]['mask'] for code in COMBINATIONS}))
            combination_cfgs = {code: cfgs['combination_' + code] for code in COMBINATIONS}
            combination_bindings = {code: _checkpoint_binding(cfg) for code, cfg in combination_cfgs.items()}

            def combination_provider():
                logs = {}
                for code, cfg in combination_cfgs.items():
                    logs.update(_infer(_model(cfg, cache, expected_sha), dataset, {code: masks['by_code'][code]['mask']}))
                return logs

            record('combination_specific', combination_bindings, combination_provider)
            sources = sources_for('C2', seed)
            for role, (modality, code) in SOURCE_MODALITIES.items():
                source = sources[modality]
                check(sha(MAIN / source['checkpoint']) == source['checkpoint_sha256'], 'Single-modal source hash changed')
                binding = dict(checkpoint=source['checkpoint'], sha256=source['checkpoint_sha256'], seed=seed,
                               origin='registered_frozen_source_encoder', role=role)
                record(role, {code: binding}, lambda modality=modality, code=code: {code: np.array(dataset.source_logits[modality], copy=True)})
            for run_id, value in cache.items():
                check(state_digest(value['model']) == value['initial_state_sha256'], 'Frozen evaluation model changed: ' + run_id)
                check(not any(parameter.requires_grad for parameter in value['model'].parameters()), 'Evaluation model became trainable')
            del cache, dataset
            torch.cuda.empty_cache()
            _authorize(expected_sha)
            event('postlock_seed_evaluation_complete', seed=seed, completed_tasks=len(entries), final_lock_sha256=expected_sha)
        _registry(tasks, entries, expected_sha)
        _authorize(expected_sha)
        artifacts = {path.relative_to(ROOT).as_posix(): sha(path) for path in destination.rglob('*')
                     if path.is_file() and path != status_path}
        artifacts['07_analysis/experiment_registry.csv'] = sha(output('07_analysis/experiment_registry.csv'))
        status.update(status='COMPLETE', completed=time.strftime('%Y-%m-%dT%H:%M:%S%z'), completed_tasks=len(entries),
                      omissions=0, artifacts=artifacts, bundles=bundles,
                      step81_bootstrap='separate_root_owned_phase_not_executed_here')
        json_write(status_path, status)
        return status
    except Exception as exc:
        status.update(status='FAILED_STOP', error=repr(exc), traceback=traceback.format_exc(),
                      failed=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        json_write(status_path, status)
        raise
