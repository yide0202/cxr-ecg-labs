"""Step 33: read official Symile-MIMIC CXR NPY by frozen admission + path.

NPY substitution explicitly authorized by the user. No reconstruction of JPG.
Official source: rajesh-lab/symile; local release code/process_and_save_tensors.py.
"""
from pathlib import Path
import ast
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
SEED = 20260904
VERSION = 'v1'
OUT = ROOT / '03_processed/cxr' / VERSION

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def release_root(root=ROOT):
    matches = list((Path(root)/'00_raw_readonly').glob('symile-mimic-*/code/constants.py'))
    if len(matches) != 1: raise RuntimeError('Expected one official release')
    return matches[0].parent.parent

def imagenet_constants(root=ROOT):
    tree = ast.parse((release_root(root)/'code/constants.py').read_text())
    vals = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in ('IMAGENET_MEAN','IMAGENET_STD')}
    return vals['IMAGENET_MEAN'], vals['IMAGENET_STD']

class CXRReader:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.release = release_root(root)
        path = self.root/'02_cohort/cohort_index_v1.parquet'
        expected = path.with_suffix('.sha256').read_text().split()[0]
        if digest(path) != expected: raise RuntimeError('Frozen cohort hash mismatch')
        self.cohort = pd.read_parquet(path)
        if self.cohort.hadm_id.duplicated().any(): raise RuntimeError('Duplicate admission')
        self.arrays = {}
        self.rows = []
        for split, official in [('train','train'),('validation','val'),('test','test')]:
            meta = pd.read_csv(self.release/f'{official}.csv', low_memory=False)
            data = self.release/'data_npy'/official
            ids = np.load(data/f'hadm_id_{official}.npy', mmap_mode='r', allow_pickle=False)
            a = np.load(data/f'cxr_{official}.npy', mmap_mode='r', allow_pickle=False)
            if not np.array_equal(ids.reshape(-1), meta.hadm_id.to_numpy()):
                raise RuntimeError(f'{official}: CSV/NPY hadm alignment error')
            if a.shape != (len(meta),3,320,320): raise RuntimeError(f'Unexpected shape {a.shape}')
            self.arrays[split] = a
            candidates = meta.copy()
            candidates['npy_row'] = np.arange(len(meta))
            if official == 'test':
                labels = np.load(data/'label_test.npy', mmap_mode='r', allow_pickle=False).reshape(-1)
                targets = np.load(data/'label_hadm_id_test.npy', mmap_mode='r', allow_pickle=False).reshape(-1)
                if not np.array_equal(labels,meta.label): raise RuntimeError('Retrieval labels misaligned')
                if not np.array_equal(targets,meta.label_hadm_id): raise RuntimeError('Retrieval targets misaligned')
                candidates = candidates[candidates.label == 1]
                if not (candidates.hadm_id == candidates.label_hadm_id).all():
                    raise RuntimeError('Positive retrieval pair is not self-match')
            if candidates.duplicated(['hadm_id','cxr_path']).any(): raise RuntimeError('Ambiguous CXR lookup')
            lookup = candidates.set_index(['hadm_id','cxr_path'])
            for row in self.cohort[self.cohort.split==split].itertuples():
                match = lookup.loc[(row.hadm_id,row.cxr_path)]
                if int(match.subject_id) != int(row.subject_id): raise RuntimeError('Patient mismatch')
                self.rows.append(dict(sample_id=row.sample_id,subject_id=int(row.subject_id),
                    hadm_id=int(row.hadm_id),split=split,view_position=row.view_position,
                    original_path=row.cxr_path,npy_path=str((data/f'cxr_{official}.npy').relative_to(self.root)),
                    npy_row=int(match.npy_row),source_preprocessing='resize320;train_randomcrop320_else_centercrop320;ImageNet',
                    source_format='official_normalized_npy'))
        self.mapping = pd.DataFrame(self.rows).set_index('sample_id').loc[self.cohort.sample_id].reset_index()
        self.rows = self.mapping.to_dict('records')
        self.mean,self.std = [np.asarray(x,dtype=np.float32)[:,None,None] for x in imagenet_constants(root)]

    def __len__(self): return len(self.rows)
    def read(self,index, pixels=False):
        r = self.rows[int(index)]
        a = np.array(self.arrays[r['split']][r['npy_row']],dtype=np.float32,copy=True)
        if a.shape != (3,320,320) or not np.isfinite(a).all():
            raise ValueError(f"Invalid image: {r['sample_id']}")
        if pixels:
            a = a*self.std+self.mean
            if a.min() < -2e-6 or a.max() > 1+2e-6: raise ValueError('Inverse normalization outside [0,1]')
            a = a.clip(0,1)
        return a

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    reader = CXRReader()
    reader.mapping.to_csv(OUT/'cxr_source_mapping.csv',index=False)
    indices = np.random.default_rng(SEED).choice(len(reader),100,replace=False)
    records=[]
    for i in indices:
        a=reader.read(i); p=reader.read(i,pixels=True)
        records.append(dict(sample_id=reader.rows[i]['sample_id'],split=reader.rows[i]['split'],
            shape=str(a.shape),channels=3,stored_min=float(a.min()),stored_max=float(a.max()),
            pixel_min=float(p.min()),pixel_max=float(p.max()),success=True))
    pd.DataFrame(records).to_csv(OUT/'cxr_reader_test.csv',index=False)
    report=dict(step=33,status='PASS',seed=SEED,random_count=100,successful=100,
        mapped_count=len(reader),cohort_sha256=digest(ROOT/'02_cohort/cohort_index_v1.parquet'),
        authorized_exception='Read official NPY, not JPG; source crop is irreversible',
        official_code_sha256=digest(reader.release/'code/process_and_save_tensors.py'))
    (OUT/'step33_acceptance.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)

if __name__=='__main__': main()
