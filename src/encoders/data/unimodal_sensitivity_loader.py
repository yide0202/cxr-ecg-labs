"""U09 sensitivity inputs: frozen train/validation CXR or ECG, with no Labs I/O.

The cohort is projected and filtered by split before materialization. A selected
index may contain other admissions, but only current-cohort keys are joined and
only their selected modality's processed NPY rows are accessed. No legacy
TriModalDataset is instantiated. Callers own the new plan's artifact assertions;
this module never reads or changes legacy acceptance manifests.
"""
from __future__ import annotations

import json
import numbers
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler

from src.data.collate import collate
from src.data.tri_modal_dataset import derive_seed, sample_hash
from src.data.features_checks import ROOT, SEED, check, digest, read
from src.utils.seed import make_generator, seed_worker


COHORT_PATH = '02_cohort/g3_storetime/cohort_index_v1.parquet'
INDEX_PATHS = {
    'cxr': '03_processed/cxr/v1/cxr_processed_index.csv',
    'ecg': '03_processed/ecg/v2_g3/ecg_processed_index.csv',
}
TENSOR_PATHS = {
    'cxr': '03_processed/cxr/v1/cxr_224.npy',
    'ecg': '03_processed/ecg/v2_g3/ecg_5000.npy',
}
SHAPES = {'cxr': (3, 224, 224), 'ecg': (12, 5000), 'labs': (100,)}
KEY_COLUMNS = ['sample_id', 'subject_id', 'hadm_id', 'split', 'hospital_expire_flag']
EXPECTED_LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF',
                  'V1', 'V2', 'V3', 'V4', 'V5', 'V6']


def _validate_scope(modality, split):
    # Must run before resolving paths, reading defaults, or any artifact I/O.
    if split not in ('train', 'validation'):
        raise ValueError('Sensitivity loader permits train/validation only; test is forbidden')
    if modality not in ('cxr', 'ecg'):
        raise ValueError('Sensitivity loader permits only cxr or ecg; Labs is forbidden')


class U09SensitivityDataset(Dataset):
    """Single-modality Dataset compatible with the existing set_loader_epoch.

    CXR's processed index contains no acquisition timestamp: its exact path is
    joined to the frozen cohort, whose timestamp/window is checked. ECG also
    checks its index timestamp and study ID directly against that cohort.
    """

    def __init__(self, modality, split, root=ROOT, *, seed=SEED, epoch=0,
                 cohort_sha256=None, index_sha256=None):
        _validate_scope(modality, split)
        self.modality = modality
        self.modalities = (modality,)
        self.split = split
        self.seed = seed
        self.set_epoch(epoch)
        self.augment = False
        self.root = Path(root).resolve()
        self._arrays = {}

        self.cohort_sha256 = digest(self.root / COHORT_PATH)
        if cohort_sha256 is not None:
            check(self.cohort_sha256 == cohort_sha256, 'Frozen cohort hash mismatch')
        if index_sha256 is not None:
            check(digest(self.root / INDEX_PATHS[modality]) == index_sha256,
                  'Selected modality index hash mismatch')

        columns = KEY_COLUMNS + ['admittime', 'dischtime', 'analysis_anchor',
                                 f'{modality}_path', f'{modality}_time',
                                 f'{modality}_hours_from_admit']
        if modality == 'ecg':
            columns.append('ecg_study_id')
        self.cohort = pd.read_parquet(
            self.root / COHORT_PATH, columns=columns,
            filters=[('split', '==', split)], engine='pyarrow',
        ).reset_index(drop=True)
        check(len(self.cohort) > 0, 'Empty frozen split')
        check(self.cohort[KEY_COLUMNS].notna().all().all(), 'Missing cohort key/label')
        check(self.cohort.sample_id.is_unique and self.cohort.hadm_id.is_unique,
              'Frozen cohort keys are not unique')
        check(self.cohort.split.eq(split).all(), 'Filtered cohort contains another split')
        check(self.cohort.hospital_expire_flag.isin([0, 1]).all(), 'Invalid frozen label')
        self._validate_times()

        index_columns = KEY_COLUMNS + ['original_path', 'processed_path', 'processed_row']
        if modality == 'ecg':
            index_columns += ['ecg_time', 'ecg_study_id', 'sampling_rate_hz',
                              'lead_order', 'filter_mode', 'cohort_sha256', 'augmentation']
        else:
            index_columns += ['stored_tensor_augmentation']
        metadata = pd.read_csv(self.root / INDEX_PATHS[modality], usecols=index_columns)
        check(metadata.sample_id.notna().all() and metadata.sample_id.is_unique,
              'Selected modality index sample IDs are not unique')
        # CXR includes the three pre-G3 excluded admissions. Never restore them:
        # select only the frozen filtered cohort's keys, in its original order.
        check(self.cohort.sample_id.isin(metadata.sample_id).all(),
              'Frozen cohort sample missing from selected modality index')
        aligned = metadata.set_index('sample_id').loc[self.cohort.sample_id].reset_index()
        for key in KEY_COLUMNS:
            check(np.array_equal(aligned[key].to_numpy(), self.cohort[key].to_numpy()),
                  f'{modality} {key} alignment mismatch')
        check(aligned.original_path.eq(self.cohort[f'{modality}_path']).all(),
              f'{modality} path alignment mismatch')
        aligned['processed_path'] = aligned.processed_path.str.replace('\\', '/', regex=False)
        check(aligned.processed_path.eq(TENSOR_PATHS[modality]).all(),
              'Selected modality processed tensor path mismatch')
        check(aligned.processed_row.is_unique, 'Duplicate selected processed row')
        if modality == 'ecg':
            check(pd.to_datetime(aligned.ecg_time).eq(
                pd.to_datetime(self.cohort.ecg_time)).all(), 'ECG time alignment mismatch')
            check(aligned.ecg_study_id.eq(self.cohort.ecg_study_id).all(),
                  'ECG study alignment mismatch')
            check(aligned.cohort_sha256.eq(self.cohort_sha256).all(),
                  'ECG row cohort revision mismatch')
            check(aligned.sampling_rate_hz.eq(500).all()
                  and aligned.filter_mode.eq('none').all()
                  and aligned.lead_order.map(json.loads).map(
                      lambda leads: leads == EXPECTED_LEADS).all(),
                  'ECG preprocessing contract mismatch')
            check(aligned.augmentation.eq(False).all(), 'Stored ECG augmentation is forbidden')
        else:
            check(aligned.stored_tensor_augmentation.eq('none_deterministic_base').all(),
                  'Stored CXR augmentation is forbidden')

        self.rows = self.cohort.to_dict('records')
        self.index_rows = aligned.to_dict('records')
        self.hashes = [sample_hash(value) for value in self.cohort.sample_id]
        check(len(set(self.hashes)) == len(self.hashes), 'Sample hash collision')
        # mmap reads the NPY header here; tensor values are copied one approved
        # processed_row at a time exclusively inside __getitem__.
        array = self._array(TENSOR_PATHS[modality])
        for row in self.index_rows:
            value = row['processed_row']
            check(isinstance(value, numbers.Integral) and not isinstance(value, bool)
                  and 0 <= value < len(array), 'Selected processed row out of range')

    def _validate_times(self):
        cohort = self.cohort
        admit = pd.to_datetime(cohort.admittime)
        discharge = pd.to_datetime(cohort.dischtime)
        anchor = pd.to_datetime(cohort.analysis_anchor)
        time = pd.to_datetime(cohort[f'{self.modality}_time'])
        check(all(values.notna().all() for values in (admit, discharge, anchor, time)),
              'Missing frozen modality time')
        hours = (time - admit).dt.total_seconds() / 3600
        valid = hours.gt(24) & hours.le(72) if self.modality == 'cxr' else hours.between(0, 24)
        check(valid.all() and time.le(anchor).all() and anchor.lt(discharge).all(),
              'Frozen modality time window mismatch')
        check(np.allclose(hours, cohort[f'{self.modality}_hours_from_admit'], rtol=0, atol=1e-9),
              'Frozen modality hours/time mismatch')

    def _array(self, relative_path):
        check(relative_path == TENSOR_PATHS[self.modality], 'Unselected tensor access forbidden')
        if relative_path not in self._arrays:
            path = (self.root / relative_path).resolve()
            check(path.is_relative_to(self.root), 'Artifact path escapes project root')
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            check(array.dtype == np.float32 and array.ndim == len(SHAPES[self.modality]) + 1
                  and array.shape[1:] == SHAPES[self.modality],
                  'Selected modality tensor shape/dtype mismatch')
            self._arrays[relative_path] = array
        return self._arrays[relative_path]

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_arrays'] = {}
        return state

    def set_epoch(self, epoch):
        derive_seed(self.seed, epoch, 'validation')
        self.epoch = epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if not isinstance(index, numbers.Integral) or isinstance(index, bool):
            raise TypeError('index must be an integer')
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = self.index_rows[int(index)]
        values = np.array(self._array(row['processed_path'])[int(row['processed_row'])], copy=True)
        check(values.shape == SHAPES[self.modality] and values.dtype == np.float32
              and np.isfinite(values).all(), 'Invalid selected modality output')
        result = {name: torch.zeros(shape, dtype=torch.float32) for name, shape in SHAPES.items()}
        result[self.modality] = torch.from_numpy(values)
        result.update({
            'label': torch.tensor(float(self.rows[int(index)]['hospital_expire_flag']), dtype=torch.float32),
            'availability_mask': torch.tensor([name == self.modality for name in SHAPES], dtype=torch.bool),
            'sample_id_hash': self.hashes[int(index)],
            'split': self.split,
        })
        return result


def make_loader(modality, config, split, root=ROOT):
    """Use official samplers and the exact U08 shuffle/worker seed namespaces.

    The caller seeds model/global RNGs with the existing seed_everything. This
    factory uses independent generators exactly as dataloader_factory_g3 does.
    Optional sensitivity_loader_hashes may assert only cohort/index hashes; it
    cannot cause full NPY reads. Full artifact assertions belong to the plan.
    """
    _validate_scope(modality, split)
    if config.get('test_access', False) is not False:
        raise ValueError('Sensitivity loader requires test_access=False')
    if config.get('augmentation', False) is not False:
        raise ValueError('Sensitivity loader requires augmentation=False')
    if modality == 'cxr' and config.get('resolution', 224) != 224:
        raise ValueError('Sensitivity CXR resolution must remain 224')
    if modality == 'ecg' and config.get('filter_mode', 'none') != 'none':
        raise ValueError('Sensitivity ECG filter_mode must remain none')
    for name, minimum in [('batch_size', 1), ('num_workers', 0)]:
        value = config[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f'Invalid {name}')
    epoch = config.get('epoch', 0)
    derive_seed(config['seed'], epoch, 'validation')
    hashes = config.get('sensitivity_loader_hashes', {})
    if not isinstance(hashes, dict) or not set(hashes) <= {COHORT_PATH, *INDEX_PATHS.values()}:
        raise ValueError('sensitivity_loader_hashes permits only frozen cohort and modality indices')
    expected_cohort = config.get('cohort_sha256', hashes.get(COHORT_PATH))
    if COHORT_PATH in hashes and expected_cohort != hashes[COHORT_PATH]:
        raise ValueError('Conflicting frozen cohort hash assertions')
    defaults = read(Path(root) / '05_configs/dataloader_config.json')
    dataset = U09SensitivityDataset(
        modality, split, root, seed=config['seed'], epoch=epoch,
        cohort_sha256=expected_cohort, index_sha256=hashes.get(INDEX_PATHS[modality]),
    )
    sampler = (RandomSampler(dataset, replacement=False,
               generator=make_generator(derive_seed(dataset.seed, epoch, 'shuffle', split)))
               if split == 'train' else SequentialSampler(dataset))
    options = dict(
        dataset=dataset, batch_size=config['batch_size'], sampler=sampler, shuffle=False,
        num_workers=config['num_workers'], drop_last=False, collate_fn=collate,
        worker_init_fn=seed_worker,
        generator=make_generator(derive_seed(dataset.seed, epoch, 'workers', split)),
        pin_memory=defaults['pin_memory'], persistent_workers=False, in_order=True,
    )
    if config['num_workers']:
        options.update(multiprocessing_context='spawn', prefetch_factor=defaults['prefetch_factor'], timeout=120)
    return DataLoader(**options)
