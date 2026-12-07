"""Fixed U13 fitting on fresh formal frozen features; test stays sealed.

This runner never performs configuration selection, encoder optimization or
teacher loading. Only the 45 templates in u13_spec are accepted.
"""
from runtime import *
import math
import traceback
import numpy as np
import torch
from torch.utils.data import DataLoader
from cache_integrity import raw_cache, feature_file
from data_access import LocalDataset
from encoders import sources_for, build_encoders
from feature_cache import feature_paths
from evaluator import metrics
from modality_dropout import epoch_masks
from trainer import batch_cuda, phase_checks, state_digest, save_predictions
from baselines_models import CombinationSpecific, MedFuseStyle, DrFuseStyle

PLAN = '05_configs/u13_fixed_plan.json'
LOCK = '05_configs/u13_preregistration_lock.json'


def verify_u13_lock():
    from baselines_spec import templates
    sidecar = ROOT / '05_configs/u13_preregistration_lock.sha256'
    check(sidecar.is_file(), 'U13 preregistration SHA256 sidecar is missing')
    expected_line = sha(ROOT / LOCK) + '  u13_preregistration_lock.json\n'
    check(sidecar.read_text(encoding='ascii') == expected_line, 'U13 lock JSON/sidecar SHA256 mismatch')
    value = read(ROOT / LOCK)
    check(isinstance(value.get('files'), dict) and value['files'], 'U13 lock has no file hashes')
    for path, expected in value['files'].items():
        check(sha(output(path)) == expected, 'U13 locked file changed: ' + path)
    for required in (PLAN, 'src/u13_spec.py', 'src/u13_models.py',
                     'src/u13_trainer.py', 'src/u13_runner.py'):
        check(required in value['files'], 'U13 lock omits required file: ' + required)
    check(read(ROOT / PLAN) == templates(), 'U13 plan differs from fixed templates')
    return value


def approved_config(cfg):
    from baselines_spec import configs
    check(cfg in configs(), 'U13 configuration is not preregistered')
    check(cfg['stage'] == 13 and cfg['strategy'] == 'frozen' and cfg['cxr'] == 'C2',
          'U13 requires stage13 and frozen C2/E0/Labs')
    check(cfg['initialization'] == 'random' and cfg['precision'] == 'float32',
          'U13 requires fresh initialization and FP32')
    check(cfg['teacher_source'] is None and cfg['lambda_cons'] == 0., 'U13 direct controls have no teacher')
    check(cfg['source_roles'] == ['C2', 'E0', 'Labs'] and cfg['test_access'] is False,
          'U13 source/test policy mismatch')
    check(cfg['optimizer'] == 'Adam' and cfg['pos_weight'] == 1., 'U13 optimizer/loss control changed')
    check(cfg['num_workers'] == 0 and cfg['sample_distribution'] == 'full50', 'U13 loading/mask policy changed')
    return cfg


def phase_checks_u13():
    phase_checks()
    verify_u13_lock()
    check(not output('FINAL_MAINLINE_RETRAIN_V2_LOCK.json').exists(),
          'Final global model lock already exists; U13 fitting may not run after freeze/test unlock')


def make_model(cfg, device='cuda'):
    approved_config(cfg)
    seed_all(cfg['seed'])
    classes = {'medfuse_style': MedFuseStyle, 'drfuse_style': DrFuseStyle}
    model = CombinationSpecific(cfg['combination']) if cfg['family'] == 'combination_specific' else classes[cfg['family']]()
    check(all(p.requires_grad for p in model.parameters()), 'U13 fusion contains unexpectedly frozen trainable parameters')
    return model.to(device=device, dtype=torch.float32)


def datasets(cfg):
    return {split: LocalDataset(split, feature_paths('C2', cfg['seed'], split), teacher=None)
            for split in ('train', 'validation')}


def data_provenance(cfg):
    result = {}
    for split in ('train', 'validation'):
        raw = raw_cache(split)
        items = {}
        for modality, path in feature_paths('C2', cfg['seed'], split).items():
            item = feature_file(path, split, modality)
            manifest_path = output(path).parent / 'manifest.json'
            feature_manifest = read(manifest_path)
            check(feature_manifest['generation'] == 'fresh_formal_source_encoder_forward'
                  and feature_manifest['development_cache_reused'] is False,
                  'U13 may only use freshly generated formal feature caches')
            items[modality] = dict(**item, manifest_sha256=sha(manifest_path),
                                  source_checkpoint_sha256=feature_manifest['source_checkpoint_sha256'])
        result[split] = dict(rows=raw['rows'], raw_manifest_sha256=sha(ROOT / '03_processed' / split / 'manifest.json'),
                             cohort_sha256=sha(ROOT / '03_processed' / split / 'cohort.parquet'), features=items)
    return result


def encoder_capacity(cfg):
    """Count the exact registered frozen encoder modules once per seed, never forward data."""
    path = output(f"01_inventory/u13_encoder_capacity_{cfg['seed_label']}.json")
    sources = sources_for('C2', cfg['seed'])
    if path.exists():
        result = read(path)
        check(result['sources'] == sources and result['seed'] == cfg['seed']
              and result['encoders_in_optimizer'] is False, 'Frozen capacity receipt identity changed')
        return result
    models = build_encoders('C2', cfg['seed'])
    counts = {}
    for modality, model in models.items():
        check(not any(p.requires_grad for p in model.parameters()), 'Capacity check found an unfrozen encoder')
        counts[modality] = dict(embedding_parameters=sum(p.numel() for name, p in model.named_parameters()
                                                       if not name.startswith('output_head.')),
                               unused_source_classifier_parameters=sum(p.numel() for name, p in model.named_parameters()
                                                       if name.startswith('output_head.')))
    result = dict(seed=cfg['seed'], sources=sources, modalities=counts, encoders_in_optimizer=False,
                  frozen_embedding_parameters=sum(item['embedding_parameters'] for item in counts.values()),
                  source_models_forwarded=False, feature_dimensions=dict(cxr=2048, ecg=320, labs=128))
    json_write(path, result, exclusive=True)
    del models
    return result


def evaluate(model, dataset, cfg):
    split_check(dataset.split)
    check(dataset.split == 'validation', 'U13 training-control evaluation is validation-only')
    codes = (cfg['combination'],) if cfg['family'] == 'combination_specific' else COMBINATIONS
    model.eval()
    logs = {code: np.full(len(dataset), np.nan, dtype=np.float32) for code in codes}
    seen = []
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=False, num_workers=0, drop_last=False)
    with torch.no_grad():
        for batch in loader:
            indices = batch['row'].numpy()
            seen.extend(indices.tolist())
            b = batch_cuda(batch)
            for code in codes:
                mask = torch.tensor([[bit == '1' for bit in code]], dtype=torch.bool, device='cuda').expand(len(indices), -1)
                logits = model(b, mask)
                check(logits.shape == (len(indices),) and torch.isfinite(logits).all().item(), 'Invalid U13 validation output')
                logs[code][indices] = logits.cpu().numpy()
    check(seen == list(range(len(dataset))), 'U13 validation order/coverage changed')
    labels = dataset.cohort.hospital_expire_flag.to_numpy()
    check(np.isin(labels, [0, 1]).all(), 'Nonbinary validation labels')
    result = {code: metrics(labels, logits) for code, logits in logs.items()}
    selection = {key: float(np.mean([result[code][key] for code in codes])) for key in ('AUPRC', 'Brier', 'loss')}
    check(all(math.isfinite(value) for value in selection.values()), 'Nonfinite U13 control metric')
    return result, selection, logs


def completed(run, cfg):
    approved_config(cfg)
    check(output(cfg['run_relpath']) == output(run), 'U13 completed path differs from fixed config')
    manifest = read(run / 'run_manifest.json')
    check(manifest['status'] == 'COMPLETE', 'U13 partial/failed run requires explicit repair; automatic retry forbidden')
    check(manifest['suite'] == 'mainline_retrain_v2' and manifest['seed'] == cfg['seed']
          and manifest['run_id'] == cfg['run_id'], 'U13 completed identity mismatch')
    check(read(run / 'config.yaml') == cfg, 'U13 completed config changed')
    check(manifest['u13_lock_sha256'] == sha(ROOT / LOCK)
          and manifest['core_lock_sha256'] == sha(ROOT / '05_configs/preregistration_lock.json'), 'U13 run lock changed')
    check(manifest['sources'] == sources_for('C2', cfg['seed']), 'U13 encoder identity changed')
    check(manifest['teacher'] is None and manifest['inherit'] is None
          and manifest['test_access'] is False and manifest['test_evaluations'] == 0, 'U13 provenance/test violation')
    required = {'config.yaml', 'best.ckpt', 'last.ckpt', 'history.json', 'metrics.json', 'predictions.parquet',
                'initialization.json', 'data_provenance.json', 'environment.txt', 'train.log'}
    check(required.issubset(manifest['artifacts']), 'U13 completion lacks required artifacts')
    check(set(manifest['artifacts']) == {p.name for p in run.iterdir() if p.is_file() and p.name != 'run_manifest.json'},
          'Unexpected or missing U13 run artifact')
    for path, expected in manifest['artifacts'].items():
        check(sha(run / path) == expected, 'U13 completed artifact changed: ' + path)
    check(read(run / 'data_provenance.json') == data_provenance(cfg), 'U13 consumed feature identity changed')
    for path, expected in manifest['training_mask_files'].items():
        check(sha(output(path)) == expected, 'U13 shared training mask changed: ' + path)
    return manifest


def fit(cfg):
    phase_checks_u13()
    approved_config(cfg)
    run = output(cfg['run_relpath'])
    if run.exists():
        return completed(run, cfg)
    run.mkdir(parents=True)
    json_write(run / 'config.yaml', cfg, exclusive=True)
    manifest = dict(status='RUNNING', suite='mainline_retrain_v2', stage=13, run_id=cfg['run_id'],
                    candidate_id=cfg['candidate_id'], seed=cfg['seed'],
                    u13_lock_sha256=sha(ROOT / LOCK), core_lock_sha256=sha(ROOT / '05_configs/preregistration_lock.json'),
                    sources=sources_for('C2', cfg['seed']), started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                    test_access=False, test_evaluations=0, teacher=None, inherit=None,
                    training_mask_files={}, encoders_in_optimizer=False, model_selection=False)
    json_write(run / 'run_manifest.json', manifest)

    def log(event_name, **values):
        entry = dict(event=event_name, time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **values)
        with output(run / 'train.log').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(entry, allow_nan=False) + '\n')
        print(cfg['run_id'], json.dumps(entry, allow_nan=False), flush=True)

    started = time.monotonic()
    history = []
    try:
        provenance = data_provenance(cfg)
        capacity = encoder_capacity(cfg)
        active_modalities = [m for i,m in enumerate(MODALITIES)
                             if cfg['combination'] is None or cfg['combination'][i]=='1']
        active_encoder_parameters = sum(capacity['modalities'][m]['embedding_parameters'] for m in active_modalities)
        json_write(run / 'data_provenance.json', provenance, exclusive=True)
        data = datasets(cfg)
        check(all(dataset.teacher is None for dataset in data.values()), 'Unexpected U13 teacher cache')
        for split, dataset in data.items():
            check(dataset.cohort.sample_id_hash.is_unique and dataset.cohort.split.eq(split).all(), 'U13 sample/split mismatch')
            check(np.isin(dataset.cohort.hospital_expire_flag.to_numpy(), [0, 1]).all(), 'Nonbinary U13 labels')
        check(not set(data['train'].cohort.subject_id) & set(data['validation'].cohort.subject_id), 'U13 patient leakage')
        model = make_model(cfg)
        active = list(model.named_parameters())
        initial_hash = state_digest(model)
        parameter_count = sum(p.numel() for _, p in active)
        json_write(run / 'initialization.json', dict(seed=cfg['seed'], strategy='fresh_random_direct_fusion',
                   initial_state_sha256=initial_hash, fusion_checkpoint_loaded=False, teacher_loaded=False,
                   development_cache_loaded=False, encoders_in_optimizer=False, trainable_parameters=parameter_count,
                   frozen_encoder_capacity=capacity), exclusive=True)
        optimizer = torch.optim.Adam([parameter for _, parameter in active], lr=cfg['lr'],
                                     betas=tuple(cfg['betas']), weight_decay=cfg['weight_decay'])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                    factor=cfg['scheduler_factor'], patience=cfg['scheduler_patience'])
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1., device='cuda'))
        json_write(run / 'environment.txt', dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0), precision='FP32',
                   deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                   command=[sys.executable, *sys.argv]), exclusive=True)
        torch.cuda.reset_peak_memory_stats()
        best, best_brier, best_epoch, bad = -math.inf, math.inf, 0, 0
        for epoch in range(1, cfg['max_epochs'] + 1):
            epoch_started = time.monotonic()
            model.train()
            generator = torch.Generator().manual_seed(cfg['seed'] + epoch * 100003)
            loader = DataLoader(data['train'], batch_size=cfg['batch_size'], shuffle=True,
                                generator=generator, num_workers=0, drop_last=False)
            if cfg['family'] == 'combination_specific':
                masks = torch.tensor([[bit == '1' for bit in cfg['combination']]], dtype=torch.bool).expand(len(data['train']), -1)
                counts = [len(data['train']) if code == cfg['combination'] else 0 for code in COMBINATIONS]
                mask_file = None
            else:
                masks, counts = epoch_masks(len(data['train']), cfg['seed'], epoch, 'full50')
                mask_file = output(f"04_masks/train/full50/{cfg['seed_label']}_epoch{epoch:03}.npy")
                mask_file.parent.mkdir(parents=True, exist_ok=True)
                if mask_file.exists():
                    check(np.array_equal(np.load(mask_file, allow_pickle=False), masks.numpy()), 'U13 shared formal train mask changed')
                else:
                    with mask_file.open('xb') as stream:
                        np.save(stream, masks.numpy(), allow_pickle=False)
                manifest['training_mask_files'][mask_file.relative_to(ROOT).as_posix()] = sha(mask_file)
            mask_hash = hashlib.sha256(masks.numpy().tobytes()).hexdigest()
            sums, seen, total, max_grad = {}, [], 0, 0.
            for batch in loader:
                indices = batch['row']
                seen.extend(indices.tolist())
                b = batch_cuda(batch)
                mask = masks[indices].cuda()
                optimizer.zero_grad(set_to_none=True)
                if cfg['family'] == 'drfuse_style':
                    details = model(b, mask, return_details=True)
                    logits = details['logits']
                    terms = model.loss_terms(details, b['label'], mask)
                else:
                    logits = model(b, mask)
                    bce = criterion(logits, b['label'])
                    terms = dict(total=bce, final_bce=bce)
                check(logits.shape == b['label'].shape and torch.isfinite(logits).all().item(), 'Malformed/nonfinite U13 training logits')
                check(all(value.ndim == 0 and torch.isfinite(value).item() for value in terms.values()), 'Nonfinite U13 loss component')
                terms['total'].backward()
                for name, parameter in active:
                    check(parameter.grad is not None, 'Disconnected U13 active gradient: ' + name)
                    check(torch.isfinite(parameter.grad).all().item(), 'Nonfinite U13 gradient: ' + name)
                norm = torch.nn.utils.clip_grad_norm_([parameter for _, parameter in active], cfg['gradient_clip'], error_if_nonfinite=True)
                max_grad = max(max_grad, float(norm))
                optimizer.step()
                check(all(torch.isfinite(parameter).all().item() for _, parameter in active), 'Nonfinite U13 parameter after update')
                for name, value in terms.items():
                    sums[name] = sums.get(name, 0.) + float(value.detach()) * len(indices)
                total += len(indices)
            check(total == len(data['train']) and sorted(seen) == list(range(total)), 'U13 train coverage omission/duplication')
            validation, selection, _ = evaluate(model, data['validation'], cfg)
            improved = selection['AUPRC'] > best or (selection['AUPRC'] == best and selection['Brier'] < best_brier)
            if improved:
                best, best_brier, best_epoch, bad = selection['AUPRC'], selection['Brier'], epoch, 0
            else:
                bad += 1
            row = dict(epoch=epoch, train_loss=sums['total'] / total, train_bce=sums['final_bce'] / total,
                       loss_components={name: value / total for name, value in sums.items()}, validation=validation,
                       selection=selection, lr=[group['lr'] for group in optimizer.param_groups],
                       gradient_norm_max=max_grad, gradient_clip=cfg['gradient_clip'], trainable_parameters=parameter_count,
                       frozen_checks=dict(encoders_absent_from_graph=True), mask_counts=counts, mask_sha256=mask_hash,
                       mask_file=None if mask_file is None else mask_file.relative_to(ROOT).as_posix(),
                       order_sha256=hashlib.sha256(np.asarray(seen, dtype=np.int64).tobytes()).hexdigest(),
                       seconds=time.monotonic() - epoch_started)
            history.append(row)
            json_write(run / 'history.json', history)
            log('epoch', **row)
            scheduler.step(selection['AUPRC'])
            state = dict(model=model.state_dict(), config=cfg, epoch=epoch, best_epoch=best_epoch,
                         best=best, validation=validation, selection=selection, optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all(), initial_state_sha256=initial_hash,
                         u13_lock_sha256=manifest['u13_lock_sha256'], test_access=False)
            for name in (['best.ckpt', 'last.ckpt'] if improved else ['last.ckpt']):
                temporary, destination = output(run / (name + '.tmp')), output(run / name)
                torch.save(state, temporary)
                temporary.replace(destination)
            json_write(run / 'run_manifest.json', manifest)
            if epoch >= cfg['min_epochs'] and bad >= cfg['patience']:
                break
        best_state = torch.load(run / 'best.ckpt', map_location='cpu', weights_only=False)
        check(best_state['config'] == cfg and best_state['u13_lock_sha256'] == manifest['u13_lock_sha256'],
              'U13 selected checkpoint config/lock mismatch')
        model.load_state_dict(best_state['model'], strict=True)
        validation, selection, predictions = evaluate(model, data['validation'], cfg)
        check(abs(selection['AUPRC'] - best) < 1e-12 and abs(selection['Brier'] - best_brier) < 1e-7, 'U13 best checkpoint replay mismatch')
        save_predictions(run, data['validation'], cfg, predictions)
        json_write(run / 'metrics.json', dict(validation=validation, selection=selection, best_epoch=best_epoch,
                   epochs=len(history), seconds=time.monotonic() - started, peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                   trainable_parameters=parameter_count, frozen_encoder_parameters=active_encoder_parameters,
                   frozen_encoder_bank_parameters=capacity['frozen_embedding_parameters'],
                   active_modalities=active_modalities,
                   total_parameters=parameter_count + active_encoder_parameters,
                   total_parameters_definition='trainable fusion plus only the frozen encoders used by this combination; source classifier heads excluded',
                   source_classifier_parameters_excluded=True, maintenance_models_per_configuration=1,
                   test_access=False, model_selection=False), exclusive=True)
        phase_checks_u13()
        check(provenance == data_provenance(cfg), 'U13 cache changed during fit')
        artifacts = {path.name: sha(path) for path in run.iterdir() if path.is_file() and path.name != 'run_manifest.json'}
        manifest.update(status='COMPLETE', completed=time.strftime('%Y-%m-%dT%H:%M:%S%z'), artifacts=artifacts,
                        epochs=len(history), best_epoch=best_epoch, all_gradient_checks_passed=True,
                        best_replay_passed=True, fresh_fusion_initialization_sha256=initial_hash,
                        final_model_state_sha256=state_digest(model))
        json_write(run / 'run_manifest.json', manifest)
        del model, optimizer, scheduler, data
        torch.cuda.empty_cache()
        return manifest
    except Exception as exc:
        manifest.update(status='FAILED_STOP', error=repr(exc), traceback=traceback.format_exc(),
                        failed=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        json_write(run / 'run_manifest.json', manifest)
        log('FAILED_STOP', error=repr(exc))
        raise
