"""Explicit post-final-lock test materialization; never implicitly unlock or score test.

Public entry points require the externally supplied FINAL lock SHA256. This module
does not alter the core train/validation-only split guard or any frozen U11 masks.
"""
from runtime import *
import traceback
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from data_access import LABDIR, INDEX, ARRAY, SHAPES
from encoders import SourceEncoder, DIMS, sources_for

_VERIFIED = {}
_ROLES = {'cxr': 'C2', 'ecg': 'E0', 'labs': 'Labs'}
_RAW_FILES = ('cohort.parquet', 'cxr.npy', 'ecg.npy', 'labs.npy')


def _authorize(expected_sha):
    check(isinstance(expected_sha, str) and len(expected_sha) == 64
          and all(char in '0123456789abcdefABCDEF' for char in expected_sha),
          'An external nonempty final-lock SHA256 is required before any test access')
    from final_lock import require_final_lock
    require_final_lock(expected_sha)
    verify_u11()
    return expected_sha.lower()


def _checked_file(path, expected):
    path = output(path)
    stat = path.stat()
    signature = (stat.st_size, stat.st_mtime_ns, expected)
    if _VERIFIED.get(str(path)) != signature:
        check(sha(path) == expected, 'Post-lock test cache hash mismatch: ' + str(path))
        _VERIFIED[str(path)] = signature


def _frozen_mask_identity():
    """Called only behind _authorize; reads mask identities, never creates/resamples them."""
    manifest_path = MAIN / '04_masks/mask_manifest_v1.json'
    manifest = read(manifest_path)
    candidates = [name for name in manifest['files'] if Path(name).name == 'test_masks_7comb.npz']
    check(len(candidates) == 1, 'Exactly one frozen U11 seven-combination NPZ is required')
    name = candidates[0]
    path = (MAIN / name).resolve()
    check(path.is_relative_to(MAIN / '04_masks'), 'Frozen seven-combination mask escaped U11 directory')
    check(sha(path) == manifest['files'][name], 'Frozen U11 seven-combination hash mismatch')
    with np.load(path, allow_pickle=False) as data:
        check(set(data.files) == {'sample_id_hash', 'combination', 'availability_mask', 'split'},
              'Unexpected U11 mask schema')
        ids = data['sample_id_hash'].astype(str)
        codes = data['combination'].astype(str)
        masks = data['availability_mask']
        splits = data['split'].astype(str)
    unique_ids = np.unique(ids)
    check(len(unique_ids) > 0 and len(ids) == len(unique_ids) * 7, 'U11 sample/combination coverage mismatch')
    check(splits.shape == ids.shape and np.all(splits == 'test'), 'U11 seven-combination split mismatch')
    check(codes.shape == ids.shape and set(codes) == set(COMBINATIONS), 'U11 combination encoding mismatch')
    expected_masks = np.asarray([[bit == '1' for bit in code] for code in codes], dtype=bool)
    check(masks.dtype == np.bool_ and masks.shape == (len(ids), 3)
          and np.array_equal(masks, expected_masks), 'U11 combination bits/mask mismatch')
    for sample_hash in unique_ids:
        check(sorted(codes[ids == sample_hash].tolist()) == sorted(COMBINATIONS),
              'A U11 sample does not have each combination exactly once')
    return dict(path=name, sha256=manifest['files'][name], manifest_sha256=sha(manifest_path),
                rows=int(len(unique_ids)), sample_hashes=unique_ids)


def _check_cohort(cohort, mask_identity):
    check(cohort['split'].eq('test').all() and cohort.sample_id.is_unique,
          'Test cohort split/key mismatch')
    check(len(cohort) == mask_identity['rows'], 'Test cohort count differs from frozen U11 identities')
    check(cohort.hospital_expire_flag.isin([0, 1]).all(), 'Nonbinary test ground truth')
    check(cohort.sample_id_hash.is_unique
          and set(cohort.sample_id_hash) == set(mask_identity['sample_hashes']),
          'Test sample hash set differs from frozen U11 masks')
    check(((cohort.cxr_time - cohort.admittime).dt.total_seconds() / 3600).between(
        24, 72, inclusive='right').all(), 'Test CXR window mismatch')
    for name in ('ecg_time', 'labs_first_time', 'labs_completion_time'):
        check(((cohort[name] - cohort.admittime).dt.total_seconds() / 3600).between(0, 24).all(),
              'Test time-window mismatch: ' + name)
    for name in ('cxr_time', 'ecg_time', 'labs_completion_time', 'labs_available_time'):
        check(cohort[name].le(cohort.analysis_anchor).all(), 'Test feature after anchor: ' + name)
    check(cohort.analysis_anchor.lt(cohort.dischtime).all(), 'Test anchor is not before discharge/outcome')
    keys = ['subject_id', 'hadm_id', 'sample_id', 'sample_id_hash']
    for split in ('train', 'validation'):
        other = pd.read_parquet(output(f'03_processed/{split}/cohort.parquet'), columns=keys)
        for name in keys:
            check(not set(cohort[name]) & set(other[name]), 'Test/' + split + ' leakage in ' + name)


def _raw_manifest(expected_sha):
    """Internal verifier; caller must already have called _authorize."""
    folder = output('03_processed/test')
    status = read(folder / 'build_status.json')
    check(status['status'] == 'COMPLETE', 'Incomplete/failed test cache cannot be used or silently repaired')
    manifest = read(folder / 'manifest.json')
    check(manifest['status'] == 'COMPLETE' and manifest['split'] == 'test'
          and manifest['suite'] == 'mainline_retrain_v2', 'Test cache provenance mismatch')
    check(manifest['final_lock_sha256'] == expected_sha and status['final_lock_sha256'] == expected_sha,
          'Test cache belongs to a different final lock')
    check(manifest['cohort_source_sha256'] == COHORT_SHA, 'Test cohort source version mismatch')
    check(set(manifest['files']) == set(_RAW_FILES), 'Unexpected completed test cache file schema')
    for name, expected in manifest['files'].items():
        _checked_file(folder / name, expected)
    identity = _frozen_mask_identity()
    check(manifest['u11'] == {key: value for key, value in identity.items() if key != 'sample_hashes'},
          'Test cache binding to frozen U11 differs')
    return manifest, identity


def _failed(folder, expected_sha, exc):
    previous_path = folder / 'build_status.json'
    if previous_path.exists():
        previous = read(previous_path)
        # A retry must not erase the original scientific failure and traceback.
        if previous.get('status') == 'FAILED_STOP':
            return
    json_write(folder / 'build_status.json', dict(status='FAILED_STOP', final_lock_sha256=expected_sha,
               error=repr(exc), traceback=traceback.format_exc(), time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))


def prepare_test_data(expected_sha):
    """Freshly copy original registered test rows only after the full final-model lock.

    A completed cache may be verified/reused within this formal run. A partial or
    failed folder stops execution; no scientific cache artifact is overwritten.
    """
    expected_sha = _authorize(expected_sha)
    folder = output('03_processed/test')
    try:
        if folder.exists():
            manifest, identity = _raw_manifest(expected_sha)
            cohort = pd.read_parquet(folder / 'cohort.parquet')
            _check_cohort(cohort, identity)
            return manifest
        folder.mkdir(parents=True)
        json_write(folder / 'build_status.json', dict(status='RUNNING', final_lock_sha256=expected_sha,
                   split='test'), exclusive=True)
        identity = _frozen_mask_identity()
        columns = ['sample_id', 'subject_id', 'hadm_id', 'split', 'hospital_expire_flag', 'admittime', 'dischtime',
                   'cxr_time', 'ecg_time', 'labs_first_time', 'labs_completion_time', 'labs_available_time',
                   'analysis_anchor', 'cxr_path', 'ecg_path', 'ecg_study_id']
        # Arrow predicate is supplied BEFORE the label column is materialized.
        cohort = pd.read_parquet(MAIN / COHORT, columns=columns, filters=[('split', '==', 'test')])
        cohort = cohort.sort_values('sample_id', kind='stable').reset_index(drop=True)
        check(cohort[columns].notna().all().all(), 'Missing required test cohort fields')
        for name in ('admittime', 'dischtime', 'cxr_time', 'ecg_time', 'labs_first_time', 'labs_completion_time',
                     'labs_available_time', 'analysis_anchor'):
            cohort[name] = pd.to_datetime(cohort[name])
        cohort['sample_id_hash'] = [hashlib.sha256(('topic1.sample.v1|' + str(value)).encode()).hexdigest()
                                    for value in cohort.sample_id]
        _check_cohort(cohort, identity)
        for modality in ('cxr', 'ecg'):
            keys = ['sample_id', 'subject_id', 'hadm_id', 'split', 'original_path', 'processed_path', 'processed_row']
            extra = ['ecg_study_id', 'ecg_time', 'sampling_rate_hz', 'lead_order', 'filter_mode'] if modality == 'ecg' else []
            index = pd.read_csv(MAIN / INDEX[modality], usecols=keys + extra)
            index = index[index['split'].eq('test') & index.sample_id.isin(cohort.sample_id)]
            check(index.sample_id.is_unique and set(index.sample_id) == set(cohort.sample_id),
                  'Test processed key coverage mismatch: ' + modality)
            index = index.set_index('sample_id').loc[cohort.sample_id].reset_index()
            for name in ('subject_id', 'hadm_id', 'split'):
                check(np.array_equal(index[name].to_numpy(), cohort[name].to_numpy()),
                      'Test processed identity mismatch: ' + modality + '/' + name)
            check(np.array_equal(index.original_path.to_numpy(), cohort[modality + '_path'].to_numpy()),
                  'Test original path mismatch: ' + modality)
            check({(MAIN / path).resolve() for path in index.processed_path} == {(MAIN / ARRAY[modality]).resolve()},
                  'Test preprocessing version mismatch: ' + modality)
            if modality == 'ecg':
                check(np.array_equal(index.ecg_study_id.to_numpy(), cohort.ecg_study_id.to_numpy()), 'Test ECG record mismatch')
                check(pd.to_datetime(index.ecg_time).eq(cohort.ecg_time).all(), 'Test ECG timestamp mismatch')
                check(index.sampling_rate_hz.eq(500).all() and index.filter_mode.eq('none').all(),
                      'Test ECG sampling/filter mismatch')
                leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
                check(all(json.loads(value) == leads for value in index.lead_order), 'Test ECG lead order mismatch')
            positions = index.processed_row.to_numpy(dtype=np.int64)
            check(np.array_equal(positions, index.processed_row.to_numpy()), 'Non-integer processed test row')
            check(len(np.unique(positions)) == len(cohort), 'Duplicate processed test rows')
            original = np.load(MAIN / ARRAY[modality], mmap_mode='r', allow_pickle=False)
            check(original.dtype == np.float32 and original.shape[1:] == SHAPES[modality],
                  'Test original tensor shape/dtype mismatch: ' + modality)
            check(positions.min() >= 0 and positions.max() < len(original), 'Test processed row out of bounds')
            destination = np.lib.format.open_memmap(output(folder / (modality + '.npy')), mode='w+',
                          dtype=np.float32, shape=(len(cohort), *SHAPES[modality]))
            for start in range(0, len(cohort), 64):
                values = np.array(original[positions[start:start + 64]], copy=True)
                check(np.isfinite(values).all(), 'Nonfinite available test tensor: ' + modality)
                destination[start:start + len(values)] = values
            destination.flush()
            del destination, original
            cohort[modality + '_processed_row'] = positions
            event('postlock_test_tensor_materialized', modality=modality, rows=len(cohort),
                  source=ARRAY[modality], final_lock_sha256=expected_sha,
                  processed_rows_sha256=hashlib.sha256(positions.tobytes()).hexdigest())
        dictionary = pd.read_csv(MAIN / LABDIR / 'labs_feature_dictionary.csv')
        feature_columns = dictionary.value_column.tolist() + dictionary.indicator_column.tolist()
        check(len(feature_columns) == 100 and len(set(feature_columns)) == 100, 'Test Labs feature ordering')
        labs = pd.read_parquet(MAIN / LABDIR / 'labs_features_v1.parquet', filters=[('split', '==', 'test')])
        metadata = labs.index.to_frame(index=False)
        check(metadata['split'].eq('test').all() and metadata.sample_id.is_unique, 'Test Labs filtered index mismatch')
        labs = labs.reset_index().set_index('sample_id').loc[cohort.sample_id]
        for name in ('subject_id', 'hadm_id', 'split', 'hospital_expire_flag'):
            check(np.array_equal(labs[name].to_numpy(), cohort[name].to_numpy()), 'Test Labs identity/label mismatch: ' + name)
        values = labs[feature_columns].to_numpy(dtype=np.float32)
        check(values.shape == (len(cohort), 100) and np.isfinite(values).all(), 'Test Labs shape/finite failure')
        check(np.isin(values[:, 50:], [0, 1]).all(), 'Test Labs missing indicators are not binary')
        np.save(output(folder / 'labs.npy'), values, allow_pickle=False)
        cohort.to_parquet(output(folder / 'cohort.parquet'), index=False)
        manifest = dict(status='COMPLETE', suite='mainline_retrain_v2', split='test', rows=len(cohort),
                        final_lock_sha256=expected_sha, cohort_source_sha256=COHORT_SHA,
                        files={name: sha(folder / name) for name in _RAW_FILES},
                        u11={key: value for key, value in identity.items() if key != 'sample_hashes'},
                        source='fresh_registered_original_preprocessed_rows',
                        historically_exposed_internal_test=True, old_test_results_read=False,
                        train_validation_intersection_zero=True, post_anchor_features=0)
        json_write(folder / 'manifest.json', manifest, exclusive=True)
        json_write(folder / 'build_status.json', dict(status='COMPLETE', final_lock_sha256=expected_sha))
        _authorize(expected_sha)
        _raw_manifest(expected_sha)
        event('postlock_test_data_ready', rows=len(cohort), final_lock_sha256=expected_sha,
              cohort_filter=[['split', '==', 'test']], labs_filter=[['split', '==', 'test']],
              historically_exposed_internal_test=True)
        return manifest
    except Exception as exc:
        if folder.exists():
            _failed(folder, expected_sha, exc)
        raise


def test_feature_paths(seed):
    """Path-only helper. Does not unlock or read any data."""
    check(seed in SEEDS, 'Unknown formal test seed')
    label = f'seed{SEEDS.index(seed) + 1:02}'
    return {modality: f'03_processed/test_features/{label}/{role}/features.npy'
            for modality, role in _ROLES.items()}


def _feature_manifest(seed, modality, source, expected_sha, raw_manifest):
    path = output(test_feature_paths(seed)[modality])
    folder = path.parent
    status = read(folder / 'build_status.json')
    check(status['status'] == 'COMPLETE', 'Incomplete/failed test feature cache cannot be used')
    manifest = read(folder / 'manifest.json')
    check(manifest['status'] == 'COMPLETE' and manifest['split'] == 'test'
          and manifest['suite'] == 'mainline_retrain_v2', 'Test feature provenance mismatch')
    check(manifest['final_lock_sha256'] == expected_sha and status['final_lock_sha256'] == expected_sha,
          'Test features belong to a different final lock')
    check(manifest['source'] == source and manifest['seed'] == seed and manifest['modality'] == modality
          and manifest['role'] == _ROLES[modality], 'Test source encoder/seed identity mismatch')
    check(manifest['cohort_sha256'] == raw_manifest['files']['cohort.parquet']
          and manifest['rows'] == raw_manifest['rows'], 'Test feature row/cohort binding mismatch')
    check(manifest['encoder_state_unchanged'] is True and manifest['inference_no_grad'] is True,
          'Test encoder frozen-state evidence missing')
    check(manifest['encoder_state_before'] == manifest['encoder_state_after'], 'Test encoder changed during extraction')
    check(manifest['feature_shape'] == [raw_manifest['rows'], DIMS[modality]]
          and manifest['source_logits_shape'] == [raw_manifest['rows']], 'Test feature interface mismatch')
    check(set(manifest['files']) == {'features.npy', 'source_logits.npy'}, 'Unexpected test feature artifacts')
    for name, expected in manifest['files'].items():
        _checked_file(folder / name, expected)
    check(sha(MAIN / source['checkpoint']) == source['checkpoint_sha256'], 'Test source checkpoint hash changed')
    return manifest


def build_test_features(expected_sha):
    """Extract fresh C2/E0/Labs embeddings and source-head logits for all five seeds.

    Does not compute any metrics or select a model. Existing train/validation
    embedding caches and their frozen manifests are never modified.
    """
    expected_sha = _authorize(expected_sha)
    raw_manifest, identity = _raw_manifest(expected_sha)
    cohort = pd.read_parquet(output('03_processed/test/cohort.parquet'))
    _check_cohort(cohort, identity)
    results = {}
    for seed in SEEDS:
        label = f'seed{SEEDS.index(seed) + 1:02}'
        sources = sources_for('C2', seed)
        results[label] = {}
        for modality, source in sources.items():
            _authorize(expected_sha)
            check(source['seed'] == seed and source['actual_config']['seed'] == seed, 'Test encoder seed mismatch')
            folder = output(test_feature_paths(seed)[modality]).parent
            model = None
            try:
                if folder.exists():
                    results[label][modality] = _feature_manifest(seed, modality, source, expected_sha, raw_manifest)
                    continue
                folder.mkdir(parents=True)
                json_write(folder / 'build_status.json', dict(status='RUNNING', final_lock_sha256=expected_sha,
                           seed=seed, modality=modality), exclusive=True)
                seed_all(seed)
                model = SourceEncoder(source, modality).cuda().eval().requires_grad_(False)
                check(not any(parameter.requires_grad for parameter in model.parameters()), 'Test encoder is not frozen')
                before = model.scoped_digest()
                original = np.load(output(f'03_processed/test/{modality}.npy'), mmap_mode='r', allow_pickle=False)
                check(original.dtype == np.float32 and original.shape == (len(cohort), *SHAPES[modality]),
                      'Materialized test input shape/dtype mismatch')
                features = np.empty((len(cohort), DIMS[modality]), dtype=np.float32)
                logits = np.empty(len(cohort), dtype=np.float32)
                with torch.no_grad():
                    for start in range(0, len(cohort), 16):
                        tensor = torch.from_numpy(np.array(original[start:start + 16], copy=True)).cuda()
                        embedding = model(tensor)
                        prediction = model.output_head(embedding).reshape(len(tensor))
                        check(not embedding.requires_grad and not prediction.requires_grad, 'Test source gradient unexpectedly enabled')
                        check(torch.isfinite(embedding).all().item() and torch.isfinite(prediction).all().item(),
                              'Nonfinite test source embedding/logit')
                        features[start:start + len(tensor)] = embedding.cpu().numpy()
                        logits[start:start + len(tensor)] = prediction.cpu().numpy()
                after = model.scoped_digest()
                check(before == after, 'Test frozen encoder state changed')
                check(np.isfinite(features).all() and np.isfinite(logits).all(), 'Nonfinite completed test source cache')
                np.save(output(folder / 'features.npy'), features, allow_pickle=False)
                np.save(output(folder / 'source_logits.npy'), logits, allow_pickle=False)
                manifest = dict(status='COMPLETE', suite='mainline_retrain_v2', split='test', seed=seed,
                                seed_label=label, modality=modality, role=_ROLES[modality], source=source,
                                final_lock_sha256=expected_sha, cohort_sha256=raw_manifest['files']['cohort.parquet'],
                                cohort_source_sha256=COHORT_SHA, rows=len(cohort), feature_shape=list(features.shape),
                                source_logits_shape=list(logits.shape), dtype='float32',
                                files={name: sha(folder / name) for name in ('features.npy', 'source_logits.npy')},
                                encoder_state_before=before, encoder_state_after=after, encoder_state_unchanged=True,
                                inference_no_grad=True, extraction='fresh_registered_encoder_extraction',
                                no_metrics_computed=True, old_test_results_read=False)
                json_write(folder / 'manifest.json', manifest, exclusive=True)
                json_write(folder / 'build_status.json', dict(status='COMPLETE', final_lock_sha256=expected_sha))
                results[label][modality] = _feature_manifest(seed, modality, source, expected_sha, raw_manifest)
                event('postlock_test_feature_ready', seed=seed, modality=modality, rows=len(cohort),
                      feature_dim=DIMS[modality], final_lock_sha256=expected_sha)
                del original, features, logits
            except Exception as exc:
                if folder.exists():
                    _failed(folder, expected_sha, exc)
                raise
            finally:
                if model is not None:
                    del model
                    torch.cuda.empty_cache()
    _authorize(expected_sha)
    return results


class TestDataset(Dataset):
    """Completed post-lock frozen-feature dataset; never builds caches on demand."""
    def __init__(self, seed, expected_sha):
        self.expected_sha = _authorize(expected_sha)
        check(seed in SEEDS, 'Unknown formal test seed')
        self.seed, self.split = seed, 'test'
        raw_manifest, identity = _raw_manifest(self.expected_sha)
        self.cohort = pd.read_parquet(output('03_processed/test/cohort.parquet'))
        _check_cohort(self.cohort, identity)
        self.arrays, self.source_logits = {}, {}
        for modality, source in sources_for('C2', seed).items():
            _feature_manifest(seed, modality, source, self.expected_sha, raw_manifest)
            path = output(test_feature_paths(seed)[modality])
            features = np.load(path, mmap_mode='r', allow_pickle=False)
            logits = np.load(path.parent / 'source_logits.npy', mmap_mode='r', allow_pickle=False)
            check(features.dtype == np.float32 and features.shape == (len(self.cohort), DIMS[modality])
                  and np.isfinite(features).all(), 'Test feature dtype/shape/finite mismatch')
            check(logits.dtype == np.float32 and logits.shape == (len(self.cohort),)
                  and np.isfinite(logits).all(), 'Test source-head logit dtype/shape/finite mismatch')
            self.arrays[modality], self.source_logits[modality] = features, logits

    def __len__(self):
        return len(self.cohort)

    def __getitem__(self, index):
        result = {modality: torch.from_numpy(np.array(value[index], copy=True))
                  for modality, value in self.arrays.items()}
        result.update(label=torch.tensor(float(self.cohort.hospital_expire_flag.iloc[index]), dtype=torch.float32),
                      row=torch.tensor(index, dtype=torch.int64))
        return result
