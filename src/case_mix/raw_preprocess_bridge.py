"""Read-only, frozen preprocessing bridge for the mounted-raw recheck.

No cohort construction, labels, inference, training, fitting, or automatic file writes.
Official/registered pure preprocessing functions are AST-extracted without importing
source entrypoints. Caller owns candidate selection and archive-member extraction.
"""
from __future__ import annotations
import ast
import hashlib
import io
import json
import pickle
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

BASE = Path(r'E:\new topic1')
LAB_DIR = BASE / '03_processed/labs/v2_storetime'
ECG_CONFIG = BASE / '03_processed/ecg/v2_g3/ecg_normalization.json'
ORDER = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
ALIASES = {x.upper(): x for x in ORDER}
RELEASE = next((BASE/'00_raw_readonly').glob('symile-mimic-*/code/constants.py')).parent
SOURCES = {
    'supplementary_prepare': BASE/'supplementary_validation_cxr_early_v1/prepare.py',
    'official_cxr': RELEASE/'process_and_save_tensors.py',
    'official_constants': RELEASE/'constants.py',
    'cxr_val_transform': BASE/'src/data/cxr_val_transform.py',
    'ecg_preprocessing': BASE/'src/data/ecg_preprocessing.py',
    'ecg_pipeline': BASE/'src/data/ecg_pipeline.py',
    'ecg_reader': BASE/'src/data/ecg_reader.py',
    'ecg_normalization': ECG_CONFIG,
    'labs_selection': BASE/'src/data/repair_g3_labs.py',
    'labs_dictionary': LAB_DIR/'labs_feature_dictionary.csv',
    'labs_units': LAB_DIR/'labs_unit_conversion.csv',
    'labs_clipping': LAB_DIR/'labs_clipping.json',
    'labs_scaler': LAB_DIR/'labs_scaler.pkl',
}

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def source_manifest():
    return {k: {'path': str(p), 'sha256': sha256(p)} for k, p in SOURCES.items()}

def _extract(path, names, namespace):
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ValueError('Missing requested pure definition')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace

def _imagenet_constants():
    tree = ast.parse(SOURCES['official_constants'].read_text(encoding='utf-8-sig'))
    vals = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in ('IMAGENET_MEAN', 'IMAGENET_STD')}
    return vals['IMAGENET_MEAN'], vals['IMAGENET_STD']

class CXRPreprocessor:
    """read_jpg(path|bytes|binary stream) -> (float32[3,224,224], audit).
    Always evaluation CenterCrop320, followed by registered deterministic224.
    """
    def __init__(self):
        import torch
        from PIL import Image
        import torchvision.transforms as T
        mean, std = _imagenet_constants()
        ns = _extract(SOURCES['official_cxr'], ['get_cxr'],
                      dict(Image=Image, t=T, IMAGENET_MEAN=mean, IMAGENET_STD=std))
        self._get_cxr = ns['get_cxr']
        ns = _extract(SOURCES['cxr_val_transform'], ['CXRValTransform'],
                      dict(torch=torch, T=T, np=np, imagenet_constants=_imagenet_constants))
        self._transform = ns['CXRValTransform']()
        self._mean, self._std = [np.asarray(v, dtype=np.float32)[:, None, None] for v in (mean, std)]

    def read_jpg(self, source):
        value = io.BytesIO(source) if isinstance(source, bytes) else source
        class DirectSource:
            def __truediv__(self, ignored):
                return value
        args = SimpleNamespace(cxr_data_dir=DirectSource(), cxr_scale=320, cxr_crop=320)
        # 'validation' chooses exactly the old official non-train CenterCrop
        # branch. This argument is a transform selector, never a dataset loader.
        normalized = self._get_cxr(args, '', 'validation').numpy()
        pixels = np.clip(normalized*self._std + self._mean, 0, 1)
        output = self._transform(pixels).numpy()
        if output.shape != (3,224,224) or output.dtype != np.float32 or not np.isfinite(output).all():
            raise ValueError('Invalid processed CXR')
        return output, {'shape': list(output.shape), 'dtype': str(output.dtype),
                        'minimum': float(output.min()), 'maximum': float(output.max()),
                        'random_operations': False, 'pipeline': 'official320 -> inverse_ImageNet -> registered224'}

class ECGPreprocessor:
    """read(record_path, optional identity fields) -> (array|None, audit).
    None means the original supplementary hard-quality condition failed;
    caller can try the next chronologically eligible ECG. Structural errors raise.
    """
    def __init__(self):
        from sklearn.preprocessing import StandardScaler
        self.config = json.loads(ECG_CONFIG.read_text(encoding='utf-8'))
        if self.config['lead_order'] != ORDER or self.config['fit_split'] != 'train':
            raise ValueError('ECG frozen normalization identity mismatch')
        s = StandardScaler()
        s.mean_ = np.asarray(self.config['mean_mV'])
        s.var_ = np.asarray(self.config['variance_mV2'])
        s.scale_ = np.asarray(self.config['std_mV'])
        s.n_features_in_ = 12
        s.n_samples_seen_ = np.int64(self.config['timepoints_per_lead'])
        self.scaler = s
        self.ns = _extract(SOURCES['ecg_preprocessing'], ['mapping','reorder','fixed_length'],
                           dict(np=np, Counter=Counter, ORDER=ORDER, ALIASES=ALIASES))
        self.normalize = _extract(SOURCES['ecg_pipeline'], ['normalize'], dict(np=np))['normalize']

    def transform_record(self, record):
        if record.units != ['mV']*12:
            raise ValueError('Unexpected ECG units; no invented conversion')
        x, cropped, padded = self.ns['fixed_length'](self.ns['reorder'](record), record.fs)
        finite = bool(np.isfinite(x).all())
        zero_leads = np.flatnonzero(np.all(x==0, axis=1)).tolist()
        audit = {'fs': record.fs, 'lead_order': ORDER, 'shape': [12,5000],
                 'original_length': int(record.sig_len), 'cropped_points_per_lead': int(cropped),
                 'padded_points_per_lead': int(padded), 'finite': finite, 'all_zero_leads': zero_leads,
                 'quality_pass': finite and not zero_leads, 'filter': 'none', 'fit_performed': False}
        if not audit['quality_pass']:
            audit['reason'] = 'nonfinite_or_any_zero_lead'
            return None, audit
        out = self.normalize(x, self.scaler)
        if not np.isfinite(out).all():
            raise ValueError('Nonfinite ECG after frozen normalization')
        return out, audit

    def read(self, record_path, *, study_id=None, subject_id=None, ecg_time=None):
        import re
        import wfdb
        r = wfdb.rdrecord(str(record_path), physical=True, return_res=32)
        if study_id is not None and r.record_name != str(int(study_id)):
            raise ValueError('ECG record identity differs')
        if subject_id is not None:
            found = [int(m.group(1)) for text in r.comments
                     if (m:=re.fullmatch(r'<subject_id>:\s*(\d+)', text.strip()))]
            if found != [int(subject_id)]:
                raise ValueError('ECG patient identity differs')
        if ecg_time is not None and pd.Timestamp(r.base_datetime) != pd.Timestamp(ecg_time):
            raise ValueError('ECG acquisition time differs')
        return self.transform_record(r)

class LabsPreprocessor:
    """Frozen units/select/transform. Never fits parameters or defines an anchor.

    harmonize: itemid, valuenum, valueuom -> harmonized_value + unknown-unit rows.
    select: window columns hadm_id,itemid,harmonized_value,hours_from_admit,
            charttime,storetime,labevent_id; cohort hadm_id,analysis_anchor.
    transform: unique hadm_id,itemid,harmonized_value plus ordered hadm list;
               only Labs-present admissions (at least one finite selected value).
    """
    def __init__(self):
        self.units = pd.read_csv(SOURCES['labs_units'])
        self.clip = json.loads(SOURCES['labs_clipping'].read_text(encoding='utf-8'))
        with SOURCES['labs_scaler'].open('rb') as f:
            self.scaler = pickle.load(f)
        self.ids = self.clip['feature_itemids']
        if self.scaler['feature_itemids'] != self.ids or self.scaler['clipping_sha256'] != sha256(SOURCES['labs_clipping']):
            raise ValueError('Labs frozen artifact identity mismatch')
        if self.clip['fit_split'] != 'train' or self.scaler['fit_split'] != 'train':
            raise ValueError('Labs statistics were not training-only')
        self.lower = np.asarray([v['lower_bound'] for v in self.clip['features']])
        self.upper = np.asarray([v['upper_bound'] for v in self.clip['features']])
        self._select = _extract(SOURCES['labs_selection'], ['select_available'], dict(np=np,pd=pd))['select_available']

    def harmonize(self, events):
        x = events.copy()
        if 'source_unit' in x or 'harmonized_value' in x:
            raise ValueError('Pass raw-unit events, not already harmonized events')
        x['source_unit'] = x.valueuom.fillna('<NOT_RECORDED>').astype(str).str.strip()
        x.loc[x.source_unit.eq(''), 'source_unit'] = '<NOT_RECORDED>'
        x = x.merge(self.units[['itemid','source_unit','target_unit','multiplier','offset']],
                    on=['itemid','source_unit'], how='left', validate='many_to_one')
        x['harmonized_value'] = x.valuenum*x.multiplier + x.offset
        return x, x[x.multiplier.isna()].copy()

    def select(self, window, cohort):
        return self._select(window, cohort)

    def transform(self, selected_events, hadm_order):
        order = list(hadm_order)
        if len(set(order)) != len(order) or selected_events.duplicated(['hadm_id','itemid']).any():
            raise ValueError('Duplicate admission order or selected feature keys')
        raw = selected_events.pivot(index='hadm_id',columns='itemid',values='harmonized_value').reindex(index=order,columns=self.ids).to_numpy(float)
        observed = np.isfinite(raw)
        if len(order) == 0:
            return np.empty((0,100),dtype=np.float32), {'rows':0,'fit_performed':False}
        if not observed.any(axis=1).all():
            raise ValueError('Entirely absent Labs must be masked by caller; do not treat imputation as observed modality')
        if np.isinf(raw).any():
            raise ValueError('Selected Labs contains infinity')
        features = np.concatenate([self.scaler['pipeline'].transform(np.clip(raw,self.lower,self.upper)).astype('float32'),observed.astype('float32')],axis=1)
        if features.shape != (len(order),100) or not np.isfinite(features).all():
            raise ValueError('Invalid Labs features')
        return features, {'rows':len(order),'shape':list(features.shape),'observed_per_admission':observed.sum(1).tolist(),
                          'indicator_definition':'0=missing before imputation;1=observed','fit_performed':False}
