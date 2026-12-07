"""Fixed-configuration formal fitting; train/validation only and no model search."""
from runtime import *
import math, traceback
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from scipy.special import expit
from data_access import LocalDataset
from encoders import sources_for
from feature_cache import feature_paths
from masked_transformer import CompleteModel
from modality_dropout import epoch_masks
from consistency_loss import consistency_loss
from evaluator import metrics


def batch_cuda(batch):
    return {key: value.cuda(non_blocking=False) for key, value in batch.items()}


def approved_config(cfg):
    from experiment_spec import configs
    approved = configs()
    check(cfg in approved, 'Configuration is not one of the preregistered 25 formal fits')
    check(cfg['stage'] in (10, 12), 'Only fixed U10/U12 fits are accepted')
    check(cfg['cxr'] == 'C2' and cfg['strategy'] == 'frozen', 'Frozen C2/E0/Labs required')
    check(cfg['initialization'] == 'random', 'All formal fusion modules must initialize from scratch')
    check(cfg['precision'] == 'float32', 'Formal fitting must use FP32')
    return cfg


def make_model(cfg):
    approved_config(cfg)
    seed_all(cfg['seed'])
    # Fresh fusion only. Encoders are immutable, independently regenerated cache sources.
    return CompleteModel(cfg, encoders=None).cuda()


def datasets(cfg, teacher=None):
    return {split: LocalDataset(split, feature_paths(cfg['cxr'], cfg['seed'], split),
                                teacher if split == 'train' else None)
            for split in ('train', 'validation')}


def evaluate(model, dataset, cfg):
    split_check(dataset.split)
    check(dataset.split == 'validation', 'Training control evaluation is validation-only')
    model.eval()
    codes = COMBINATIONS if cfg['proposed'] else ('111',)
    logs = {code: np.full(len(dataset), np.nan, dtype=np.float32) for code in codes}
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=False, num_workers=0, drop_last=False)
    with torch.no_grad():
        for batch in loader:
            indices = batch['row'].numpy()
            b = batch_cuda(batch)
            for code in codes:
                mask = torch.tensor([[v == '1' for v in code]], device='cuda').expand(len(indices), -1)
                logits = model(b, mask)
                check(logits.shape == (len(indices),) and torch.isfinite(logits).all().item(),
                      'Nonfinite or malformed validation output')
                logs[code][indices] = logits.cpu().numpy()
    labels = dataset.cohort.hospital_expire_flag.to_numpy()
    result = {code: metrics(labels, logits) for code, logits in logs.items()}
    selection = {key: float(np.mean([result[code][key] for code in codes]))
                 for key in ('AUPRC', 'Brier', 'loss')}
    check(all(math.isfinite(v) for v in selection.values()), 'Nonfinite validation training-control metric')
    return result, selection, logs


def save_predictions(run, dataset, cfg, logs):
    check(dataset.split == 'validation', 'Final-fit trainer may only save validation predictions')
    frames = []
    for code, logits in logs.items():
        frame = dataset.cohort[['sample_id_hash', 'hospital_expire_flag', 'split']].rename(
            columns={'hospital_expire_flag': 'label'}).copy()
        frame['probability'] = expit(logits.astype(np.float64))
        frame['logit'] = logits
        frame['modality_mask'] = code
        frame['model_id'] = cfg['candidate_id']
        frame['seed'] = cfg['seed']
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    check(not combined.duplicated(['sample_id_hash', 'modality_mask']).any(), 'Duplicate prediction identity')
    check(len(combined) == len(dataset) * len(logs), 'Prediction coverage mismatch')
    combined.to_parquet(output(run / 'predictions.parquet'), index=False)


def source_stat_check():
    registry = read(ROOT / '01_inventory/input_registry.json')
    for path, expected in registry['data'].items():
        stat = (MAIN / path).stat()
        check([stat.st_size, stat.st_mtime_ns] == [expected['size'], expected['mtime_ns']],
              'Source data mutated: ' + path)


def phase_checks():
    verify_lock()
    verify_protected()
    verify_u11()
    source_stat_check()


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str(value.dtype).encode('ascii'))
        digest.update(str(tuple(value.shape)).encode('ascii'))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def completed(run, cfg):
    approved_config(cfg)
    check(output(cfg['run_relpath']) == output(run), 'Completed run path differs from locked configuration')
    manifest = read(run / 'run_manifest.json')
    check(manifest['status'] == 'COMPLETE', 'Incomplete/failed run requires explicit repair, not automatic retry')
    check(read(run / 'config.yaml') == cfg, 'Completed run configuration mismatch')
    check(manifest['lock_sha256'] == sha(ROOT / '05_configs/preregistration_lock.json'), 'Run lock mismatch')
    check(manifest['sources'] == sources_for(cfg['cxr'], cfg['seed']), 'Run encoder identity mismatch')
    check(manifest['test_access'] is False and manifest['test_evaluations'] == 0, 'Premature test access recorded')
    for path, expected in manifest['artifacts'].items():
        check(sha(run / path) == expected, 'Completed artifact changed: ' + path)
    if cfg['proposed']:
        from cache_integrity import teacher_file
        teacher_file(manifest['teacher'], expected_seed=cfg['seed'])
    else:
        check(manifest['teacher'] is None, 'Complete model unexpectedly has a teacher')
    return manifest


def fit(cfg, teacher=None, inherit=None):
    phase_checks()
    approved_config(cfg)
    check(inherit is None, 'Checkpoint inheritance is forbidden for formal fusion fitting')
    if cfg['proposed']:
        from cache_integrity import teacher_file
        check(teacher is not None, 'Both U12 and its lambda-zero ablation use the same registered teacher binding')
        teacher_manifest = teacher_file(teacher, expected_seed=cfg['seed'])
        check(cfg['teacher_source'] == 'formal_weighted_full_reference'
              and cfg['teacher_run_id'] == teacher_manifest['source']['run_id'],
              'Teacher differs from the locked student configuration')
    else:
        check(teacher is None, 'U10 is trained without a teacher')
    run = output(cfg['run_relpath'])
    if run.exists():
        previous = completed(run, cfg)
        check(previous['teacher'] == teacher, 'Resume teacher binding mismatch')
        return previous
    run.mkdir(parents=True)
    json_write(run / 'config.yaml', cfg, exclusive=True)
    manifest = dict(status='RUNNING', suite='mainline_retrain_v2', run_id=cfg['run_id'],
                    candidate_id=cfg['candidate_id'], seed=cfg['seed'],
                    lock_sha256=sha(ROOT / '05_configs/preregistration_lock.json'),
                    sources=sources_for(cfg['cxr'], cfg['seed']),
                    started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), test_access=False,
                    test_evaluations=0, teacher=teacher, inherit=None, mainline_readonly=True)
    json_write(run / 'run_manifest.json', manifest)

    def log(event_name, **values):
        entry = dict(event=event_name, time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **values)
        with (run / 'train.log').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(entry, allow_nan=False) + '\n')
        print(cfg['run_id'], json.dumps(entry, allow_nan=False), flush=True)

    started = time.monotonic()
    history = []
    try:
        data = datasets(cfg, teacher)
        model = make_model(cfg)
        check(model.encoders is None, 'Frozen encoders must not enter the trainable formal graph')
        initial_hash = state_digest(model)
        json_write(run / 'initialization.json', dict(seed=cfg['seed'], strategy='fresh_random_fusion',
                   initial_state_sha256=initial_hash, fusion_checkpoint_loaded=False,
                   development_cache_loaded=False, encoders_in_optimizer=False), exclusive=True)
        groups = [dict(params=[p for p in model.fusion.parameters() if p.requires_grad], lr=cfg['lr'], name='fusion')]
        optimizer = torch.optim.Adam(groups, betas=tuple(cfg['betas']), weight_decay=cfg['weight_decay'])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=cfg['scheduler_factor'], patience=cfg['scheduler_patience'])
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(cfg['pos_weight'], device='cuda'))
        best, best_brier, best_epoch, bad = -math.inf, math.inf, 0, 0
        torch.cuda.reset_peak_memory_stats()
        environment = dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                           gpu=torch.cuda.get_device_name(0), precision='FP32',
                           deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                           command=[sys.executable, *sys.argv])
        json_write(run / 'environment.txt', environment, exclusive=True)
        for epoch in range(1, cfg['max_epochs'] + 1):
            epoch_started = time.monotonic()
            scopes = model.prepare_epoch(epoch)
            check(set(scopes.values()) == {'frozen'}, 'Encoder freeze strategy changed')
            generator = torch.Generator().manual_seed(cfg['seed'] + epoch * 100003)
            loader = DataLoader(data['train'], batch_size=cfg['batch_size'], shuffle=True,
                                generator=generator, num_workers=0, drop_last=False)
            masks, counts = None, [0] * 6 + [len(data['train'])]
            if cfg['proposed']:
                masks, counts = epoch_masks(len(data['train']), cfg['seed'], epoch, cfg['sample_distribution'])
                maskfile = output(f"04_masks/train/{cfg['sample_distribution']}/{cfg['seed_label']}_epoch{epoch:03}.npy")
                maskfile.parent.mkdir(parents=True, exist_ok=True)
                if maskfile.exists():
                    check(np.array_equal(np.load(maskfile, allow_pickle=False), masks.numpy()),
                          'Shared formal training mask changed')
                else:
                    np.save(maskfile, masks.numpy(), allow_pickle=False)
            sums, total, max_grad, seen, weights = np.zeros(3), 0, 0., [], []
            for batch in loader:
                indices = batch['row']
                seen.extend(indices.tolist())
                b = batch_cuda(batch)
                mask = masks[indices].cuda() if cfg['proposed'] else torch.ones(len(indices), 3, dtype=torch.bool, device='cuda')
                optimizer.zero_grad(set_to_none=True)
                logits = model(b, mask)
                check(logits.shape == b['label'].shape and torch.isfinite(logits).all().item(),
                      'Malformed or nonfinite training logits')
                bce = criterion(logits, b['label'])
                cons = consistency_loss(logits, b['teacher'], mask, cfg['consistency']) if cfg['lambda_cons'] > 0 else logits.sum() * 0
                loss = bce + cfg['lambda_cons'] * cons
                check(torch.isfinite(loss).item() and torch.isfinite(cons).item(), 'NaN/Inf loss')
                loss.backward()
                active = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
                for name, parameter in active:
                    check(parameter.grad is not None, 'Disconnected active gradient: ' + name)
                gradient = torch.nn.utils.clip_grad_norm_([parameter for _, parameter in active],
                            cfg['gradient_clip'], error_if_nonfinite=True)
                max_grad = max(max_grad, float(gradient))
                optimizer.step()
                sums += np.array([float(loss.detach()), float(bce.detach()), float(cons.detach())]) * len(indices)
                total += len(indices)
                if model.fusion.last_weights is not None:
                    weights.append(model.fusion.last_weights.cpu().numpy())
            check(total == len(data['train']) and sorted(seen) == list(range(total)), 'Train loader omission/duplication')
            validation, selection, _ = evaluate(model, data['validation'], cfg)
            improved = selection['AUPRC'] > best or (selection['AUPRC'] == best and selection['Brier'] < best_brier)
            if improved:
                best, best_brier, best_epoch, bad = selection['AUPRC'], selection['Brier'], epoch, 0
            else:
                bad += 1
            row = dict(epoch=epoch, train_loss=float(sums[0] / total), train_bce=float(sums[1] / total),
                       consistency=float(sums[2] / total), validation=validation, selection=selection,
                       lr=[group['lr'] for group in optimizer.param_groups], gradient_norm_max=max_grad,
                       trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       frozen_checks=dict(encoders_absent_from_graph=True), encoder_scopes=scopes,
                       mask_counts=counts, order_sha256=hashlib.sha256(np.asarray(seen, dtype=np.int64).tobytes()).hexdigest(),
                       seconds=time.monotonic() - epoch_started)
            if weights:
                row['mean_modality_weights'] = np.concatenate(weights).mean(0).tolist()
            history.append(row)
            json_write(run / 'history.json', history)
            log('epoch', **row)
            scheduler.step(selection['AUPRC'])
            state = dict(model=model.state_dict(), config=cfg, epoch=epoch, best_epoch=best_epoch, best=best,
                         validation=validation, selection=selection, optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all(), initial_state_sha256=initial_hash)

            def save(name):
                path, temporary = output(run / name), output(run / (name + '.tmp'))
                torch.save(state, temporary)
                temporary.replace(path)

            if improved:
                save('best.ckpt')
            save('last.ckpt')
            if epoch >= cfg['min_epochs'] and bad >= cfg['patience']:
                break
        best_state = torch.load(run / 'best.ckpt', map_location='cpu', weights_only=False)
        check(best_state['config'] == cfg, 'Selected checkpoint configuration mismatch')
        model.load_state_dict(best_state['model'], strict=True)
        validation, selection, predictions = evaluate(model, data['validation'], cfg)
        check(abs(selection['AUPRC'] - best) < 1e-12 and abs(selection['Brier'] - best_brier) < 1e-7,
              'Best checkpoint replay mismatch')
        save_predictions(run, data['validation'], cfg, predictions)
        json_write(run / 'metrics.json', dict(validation=validation, selection=selection, best_epoch=best_epoch,
                   epochs=len(history), seconds=time.monotonic() - started,
                   peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                   total_parameters=sum(p.numel() for p in model.parameters()), test_access=False), exclusive=True)
        phase_checks()
        artifacts = {path.name: sha(path) for path in run.iterdir() if path.is_file() and path.name != 'run_manifest.json'}
        manifest.update(status='COMPLETE', completed=time.strftime('%Y-%m-%dT%H:%M:%S%z'), artifacts=artifacts,
                        epochs=len(history), best_epoch=best_epoch, all_gradient_checks_passed=True,
                        best_replay_passed=True, fresh_fusion_initialization_sha256=initial_hash)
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
