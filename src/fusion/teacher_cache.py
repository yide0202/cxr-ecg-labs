"""Fresh train-only probabilities from same-seed formal Weighted full references."""
from runtime import *
import traceback
import numpy as np
import torch
from torch.utils.data import DataLoader
from data_access import LocalDataset
from feature_cache import feature_paths


def build_weighted_teachers():
    from experiment_spec import configs
    from trainer import make_model, batch_cuda, completed, phase_checks, state_digest
    from cache_integrity import teacher_file
    phase_checks()
    weighted = [cfg for cfg in configs() if cfg['stage'] == 10 and cfg['family'] == 'weighted']
    check(sorted(cfg['seed'] for cfg in weighted) == SEEDS, 'Weighted teacher seed coverage mismatch')
    teachers = {}
    for cfg in weighted:
        run = output(cfg['run_relpath'])
        completed(run, cfg)
        checkpoint = run / 'best.ckpt'
        folder = output('03_processed/teachers/' + cfg['seed_label'])
        path = folder / 'train.npy'
        expected = dict(candidate_id=cfg['candidate_id'], run_id=cfg['run_id'], seed=cfg['seed'],
                        student_seed=cfg['seed'], checkpoint=checkpoint.relative_to(ROOT).as_posix(),
                        checkpoint_sha256=sha(checkpoint), source='formal_weighted_full_reference',
                        lock_sha256=sha(ROOT/'05_configs/preregistration_lock.json'),
                        full_reference_manifest_sha256=sha(ROOT/'05_configs/full_reference_manifest.json'),
                        split='train', test_access=False)
        if (folder / 'manifest.json').exists():
            saved = teacher_file(path, expected_seed=cfg['seed'])
            check(saved['source'] == expected, 'Existing formal teacher source changed')
        else:
            check(not folder.exists(), 'Partial/failed teacher cache cannot be silently reused or overwritten')
            folder.mkdir(parents=True)
            json_write(folder / 'build_status.json', dict(status='RUNNING', source=expected), exclusive=True)
            try:
                model = make_model(cfg)
                state = torch.load(checkpoint, map_location='cpu', weights_only=False)
                check(state['config'] == cfg, 'Teacher checkpoint configuration mismatch')
                model.load_state_dict(state['model'], strict=True)
                model.eval().requires_grad_(False)
                check(not any(parameter.requires_grad for parameter in model.parameters()), 'Teacher is not frozen')
                teacher_state_hash = state_digest(model)
                paths = feature_paths('C2', cfg['seed'], 'train')
                train = LocalDataset('train', paths)
                probability = np.full(len(train), np.nan, dtype=np.float32)
                seen = []
                with torch.no_grad():
                    for batch in DataLoader(train, batch_size=cfg['batch_size'], shuffle=False, num_workers=0, drop_last=False):
                        indices = batch['row'].numpy()
                        logits = model(batch_cuda(batch))
                        check(logits.shape == (len(indices),) and not logits.requires_grad,
                              'Teacher output shape/stop-gradient failure')
                        probability[indices] = logits.sigmoid().cpu().numpy()
                        seen.extend(indices.tolist())
                check(seen == list(range(len(train))), 'Teacher row order/coverage mismatch')
                check(np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all(),
                      'Invalid formal Weighted teacher probability')
                check(state_digest(model) == teacher_state_hash, 'Frozen teacher state changed during extraction')
                np.save(output(path), probability, allow_pickle=False)
                json_write(folder / 'manifest.json', dict(source=expected, sha256=sha(path),
                           cohort_sha256=sha(ROOT/'03_processed/train/cohort.parquet'), rows=len(train),
                           source_features=paths, stop_gradient=True, teacher_state_unchanged=True,
                           teacher_state_sha256=teacher_state_hash, test_access=False), exclusive=True)
                json_write(folder / 'build_status.json', dict(status='COMPLETE', source=expected))
                teacher_file(path, expected_seed=cfg['seed'])
                del model, train, state
                torch.cuda.empty_cache()
            except Exception as exc:
                json_write(folder / 'build_status.json', dict(status='FAILED_STOP', source=expected,
                           error=repr(exc), traceback=traceback.format_exc()))
                raise
        teachers[cfg['seed']] = path.relative_to(ROOT).as_posix()
        print('FORMAL_WEIGHTED_TEACHER_COMPLETE', cfg['seed_label'], flush=True)
    phase_checks()
    check(sorted(teachers) == SEEDS, 'Formal teacher seed coverage incomplete')
    return teachers
