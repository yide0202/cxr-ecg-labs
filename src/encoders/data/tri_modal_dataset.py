"""Step 58: admission-keyed PyTorch Dataset over the locked U05/U06/U07 artifacts."""
from __future__ import annotations
from pathlib import Path
import hashlib,numbers
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from src.data.features_checks import ROOT,SEED,MODALITIES,FIELDS,verify_lineage,read,digest,check
from src.data.labs_revision import active_labs

def sample_hash(sample_id):
    return hashlib.sha256(('topic1.sample.v1|'+str(sample_id)).encode('utf-8')).hexdigest()

def derive_seed(base_seed,epoch,namespace,identifier=''):
    if not isinstance(base_seed,int) or isinstance(base_seed,bool) or not 0<=base_seed<2**32:
        raise ValueError('base_seed must be an integer in [0,2**32)')
    if not isinstance(epoch,int) or isinstance(epoch,bool) or epoch<0: raise ValueError('epoch must be a nonnegative integer')
    value=f'topic1.u08.v1|{base_seed}|{epoch}|{namespace}|{identifier}'
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8],'big') % (2**63-1)

class TriModalDataset(Dataset):
    """Default train uses approved online CXR augmentation; val/test never augment.
    set_epoch must be called before constructing a new iterator. Worker persistence
    is disabled by the factory so epoch state is copied afresh under Windows spawn.
    """
    def __init__(self,root=ROOT,split='train',modalities=MODALITIES,seed=SEED,epoch=0,augment=None):
        self.root=Path(root).resolve()
        if split not in ('train','validation','test'): raise ValueError('Invalid split')
        if isinstance(modalities,str): raise TypeError('modalities must be a sequence of modality names')
        modalities=tuple(modalities)
        if not modalities or len(set(modalities))!=len(modalities) or not set(modalities)<=set(MODALITIES):
            raise ValueError('Expected a nonempty unique subset of cxr/ecg/labs')
        if augment is not None and not isinstance(augment,bool): raise TypeError('augment must be bool or None')
        self.split=split;self.modalities=tuple(m for m in MODALITIES if m in modalities)
        self.seed=seed;self.set_epoch(epoch);self.augment=(split=='train') if augment is None else augment
        if self.augment and split!='train': raise ValueError('Validation/test augmentation is forbidden')
        c,h=verify_lineage(self.root);self.cohort_sha256=h
        self.labs_dir,self.labs_revision=active_labs(self.root)
        self.base_cohort_sha256=self.labs_revision['base_cohort_sha256'] if self.labs_revision else h
        schema=read(self.root/'05_configs/sample_schema.json')
        check(schema['cohort_sha256']==self.base_cohort_sha256 and schema['field_order']==list(FIELDS),'Schema/lineage mismatch')
        self.schema={**schema,'cohort_sha256':h,'base_cohort_sha256':self.base_cohort_sha256,'labs_revision':self.labs_revision}
        self.cohort=c[c.split.eq(split)].copy().reset_index(drop=True)
        self.rows=self.cohort.to_dict('records')
        cxcols=['sample_id','subject_id','hadm_id','split','original_path','npy_path','npy_row',
            'processed_path','processed_row','hospital_expire_flag','cohort_sha256','train_transform_sha256','val_transform_sha256']
        eccols=['sample_id','subject_id','hadm_id','split','original_path','source_path','processed_path','processed_row',
            'ecg_time','ecg_study_id','sampling_rate_hz','lead_order','hospital_expire_flag','cohort_sha256','filter_mode']
        self.cxr=self._align(pd.read_csv(self.root/'03_processed/cxr/v1/cxr_processed_index.csv',usecols=cxcols),c,'CXR')
        self.ecg=self._align(pd.read_csv(self.root/'03_processed/ecg/v1/ecg_processed_index.csv',usecols=eccols),c,'ECG')
        for modality,items,expectedshape in [('CXR',self.cxr,(3,224,224)),('ECG',self.ecg,(12,5000))]:
            for r in items:
                check(r['cohort_sha256']==self.base_cohort_sha256,f'{modality} row version mismatch')
                check(self._resolve(r['processed_path']).is_file(),f'{modality} tensor missing')
            paths={r['processed_path'] for r in items}
            check(len(paths)==1,f'Mixed {modality} tensor versions')
            a=np.load(self._resolve(next(iter(paths))),mmap_mode='r',allow_pickle=False)
            check(a.dtype==np.float32 and a.shape[1:]==expectedshape,f'{modality} tensor shape/dtype mismatch')
            check(all(isinstance(r['processed_row'],numbers.Integral) and 0<=r['processed_row']<len(a) for r in items),f'{modality} processed row out of range')
        expected_leads=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
        import json
        for r,e,k in zip(self.rows,self.ecg,self.cxr):
            check(e['original_path']==r['ecg_path'] and k['original_path']==r['cxr_path'],'Modality path disagrees with cohort')
            check(e['ecg_study_id']==r['ecg_study_id'] and pd.Timestamp(e['ecg_time'])==pd.Timestamp(r['ecg_time']),'ECG replacement time/identity mismatch')
            check(e['sampling_rate_hz']==500 and json.loads(e['lead_order'])==expected_leads and e['filter_mode']=='none','ECG preprocessing contract mismatch')
        for kind in ['train','val']:
            expected=digest(self.root/f'src/data/cxr_{kind}_transform.py')
            check(all(r[f'{kind}_transform_sha256']==expected for r in self.cxr),'Approved CXR transform code changed')
        self.labs_dir,self.labs_revision=active_labs(self.root)
        lab=pd.read_parquet(self.labs_dir/'labs_features_v1.parquet')
        meta=lab.index.to_frame(index=False)
        check(len(meta)==len(c) and meta.sample_id.is_unique and set(meta.sample_id)==set(c.sample_id),'Labs key set mismatch')
        m=meta.set_index('sample_id').loc[c.sample_id]
        for k in ['subject_id','hadm_id','split','hospital_expire_flag']:
            check(np.array_equal(m[k].to_numpy(),c[k].to_numpy()),f'Labs {k} mismatch')
        d=pd.read_csv(self.labs_dir/'labs_feature_dictionary.csv')
        self.lab_columns=d.value_column.tolist()+d.indicator_column.tolist()
        check(lab.columns.tolist()==self.lab_columns,'Labs 100-column order mismatch')
        lab.index=meta.sample_id.to_numpy()
        self.labs=lab.loc[self.cohort.sample_id,self.lab_columns].to_numpy(dtype=np.float32,copy=True)
        self.hashes=[sample_hash(s) for s in self.cohort.sample_id]
        check(len(set(self.hashes))==len(self.hashes),'Sample hash collision')
        cfg=read(self.root/'05_configs/cxr_val_transform.json')
        self.mean=np.array(cfg['mean'],dtype=np.float32)[:,None,None]
        self.std=np.array(cfg['std'],dtype=np.float32)[:,None,None]
        self._arrays={};self._train_transform=None

    def _resolve(self,path):
        p=(self.root/str(path)).resolve()
        if not p.is_relative_to(self.root): raise ValueError('Artifact path escapes project root')
        return p
    def _align(self,index,cohort,kind):
        if self.labs_revision:
            excluded=set(self.labs_revision['excluded_sample_ids'])
            check(set(index.sample_id)-set(cohort.sample_id)==excluded,f'{kind} exclusion mismatch')
            index=index[~index.sample_id.isin(excluded)]
        check(index.sample_id.is_unique and len(index)==len(cohort) and set(index.sample_id)==set(cohort.sample_id),f'{kind} index key set mismatch')
        aligned=index.set_index('sample_id').loc[cohort.sample_id]
        for k in ['subject_id','hadm_id','split','hospital_expire_flag']:
            check(np.array_equal(aligned[k].to_numpy(),cohort[k].to_numpy()),f'{kind} {k} mismatch')
        return index.set_index('sample_id').loc[self.cohort.sample_id].reset_index().to_dict('records')
    def __getstate__(self):
        state=self.__dict__.copy();state['_arrays']={};state['_train_transform']=None
        return state
    def _array(self,path):
        path=str(path)
        if path not in self._arrays: self._arrays[path]=np.load(self._resolve(path),mmap_mode='r',allow_pickle=False)
        return self._arrays[path]
    def __len__(self): return len(self.rows)
    def _index(self,index):
        if not isinstance(index,numbers.Integral) or isinstance(index,bool): raise TypeError('index must be an integer')
        if not 0<=int(index)<len(self): raise IndexError(index)
        return int(index)
    def set_epoch(self,epoch):
        derive_seed(self.seed,epoch,'validation');self.epoch=epoch
    def augmentation_seed(self,index):
        return derive_seed(self.seed,self.epoch,'cxr_augmentation',self.hashes[self._index(index)])
    def provenance(self,index):
        i=self._index(index);r=self.rows[i];cx=self.cxr[i];ec=self.ecg[i]
        result={k:r[k] for k in ['sample_id','subject_id','hadm_id','split','hospital_expire_flag','admittime','dischtime','cxr_time','ecg_time','labs_first_time','labs_completion_time','analysis_anchor']}
        result.update({'sample_id_hash':self.hashes[i],'cxr_original_path':r['cxr_path'],
            'cxr_source_npy_path':cx['npy_path'],'cxr_source_npy_row':cx['npy_row'],
            'cxr_processed_path':cx['processed_path'],'cxr_processed_row':cx['processed_row'],
            'ecg_original_path':r['ecg_path'],'ecg_source_path':ec['source_path'],
            'ecg_processed_path':ec['processed_path'],'ecg_processed_row':ec['processed_row'],
            'labs_raw_path':r['labs_path'],'labs_time_index_path':r['labs_index_path'],
            'labs_processed_path':str((self.labs_dir/'labs_features_v1.parquet').relative_to(self.root)).replace('\\','/'),
            'labs_revision':self.labs_revision,
            'cohort_sha256':self.cohort_sha256,'cxr_augmentation_seed':self.augmentation_seed(i),
            'epoch':self.epoch,'modalities':self.modalities})
        return result
    def __getitem__(self,index):
        i=self._index(index);cx=self.cxr[i];ec=self.ecg[i]
        result={}
        mask=[m in self.modalities for m in MODALITIES]
        if mask[0]:
            if self.augment:
                a=np.array(self._array(cx['npy_path'])[int(cx['npy_row'])],dtype=np.float32,copy=True)
                check(a.shape==(3,320,320) and np.isfinite(a).all(),'Invalid source CXR NPY')
                pixels=a*self.std+self.mean
                check(pixels.min()>=-2e-6 and pixels.max()<=1+2e-6,'CXR inverse normalization outside [0,1]')
                if self._train_transform is None:
                    from src.data.cxr_train_transform import CXRTrainTransform
                    self._train_transform=CXRTrainTransform()
                # Official torchvision random operations consume the CPU torch RNG.
                # Save/restore it so augmentations cannot change the caller's model RNG.
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(self.augmentation_seed(i))
                    result['cxr']=self._train_transform(pixels.clip(0,1))
            else:
                result['cxr']=torch.from_numpy(np.array(self._array(cx['processed_path'])[int(cx['processed_row'])],copy=True))
        else: result['cxr']=torch.zeros((3,224,224),dtype=torch.float32)
        result['ecg']=(torch.from_numpy(np.array(self._array(ec['processed_path'])[int(ec['processed_row'])],copy=True))
            if mask[1] else torch.zeros((12,5000),dtype=torch.float32))
        result['labs']=torch.from_numpy(self.labs[i].copy()) if mask[2] else torch.zeros(100,dtype=torch.float32)
        for key,shape in [('cxr',(3,224,224)),('ecg',(12,5000)),('labs',(100,))]:
            check(result[key].shape==shape and result[key].dtype==torch.float32 and torch.isfinite(result[key]).all(),f'Invalid {key} output at sample hash {self.hashes[i]}')
        result.update({'label':torch.tensor(float(self.rows[i]['hospital_expire_flag']),dtype=torch.float32),
            'availability_mask':torch.tensor(mask,dtype=torch.bool),'sample_id_hash':self.hashes[i],'split':self.split})
        return result
