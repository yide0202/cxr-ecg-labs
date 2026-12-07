"""Train/validation-only cohort materialization and independent raw-input cache."""
from runtime import *
import numpy as np, pandas as pd
import torch
from torch.utils.data import Dataset

LABDIR='03_processed/labs/v2_storetime'
INDEX={'cxr':'03_processed/cxr/v1/cxr_processed_index.csv',
       'ecg':'03_processed/ecg/v2_g3/ecg_processed_index.csv'}
ARRAY={'cxr':'03_processed/cxr/v1/cxr_224.npy','ecg':'03_processed/ecg/v2_g3/ecg_5000.npy'}
SHAPES={'cxr':(3,224,224),'ecg':(12,5000),'labs':(100,)}

def materialize_split(split):
    split_check(split)
    folder=output('03_processed/'+split); folder.mkdir(parents=True,exist_ok=True)
    check(not (folder/'manifest.json').exists(),'Independent split cache already completed')
    cols=['sample_id','subject_id','hadm_id','split','hospital_expire_flag','admittime','dischtime',
          'cxr_time','ecg_time','labs_first_time','labs_completion_time','labs_available_time',
          'analysis_anchor','cxr_path','ecg_path','ecg_study_id']
    # Predicate is passed to Arrow before any label column is materialized.
    c=pd.read_parquet(MAIN/COHORT,columns=cols,filters=[('split','==',split)])
    c=c.sort_values('sample_id',kind='stable').reset_index(drop=True)
    check(c['split'].eq(split).all() and c.sample_id.is_unique,'Cohort split/key mismatch')
    check(c[cols].notna().all().all(),'Missing required cohort values')
    check(c.hospital_expire_flag.isin([0,1]).all(),'Nonbinary ground truth')
    expected={'train':(5416,514),'validation':(418,53)}[split]
    check((len(c),int(c.hospital_expire_flag.sum()))==expected,'Train/validation cohort size mismatch')
    for k in ['admittime','dischtime','cxr_time','ecg_time','labs_first_time','labs_completion_time','labs_available_time','analysis_anchor']:
        c[k]=pd.to_datetime(c[k])
    check(((c.cxr_time-c.admittime).dt.total_seconds()/3600).between(24,72,inclusive='right').all(),'CXR window mismatch')
    for k in ['ecg_time','labs_first_time','labs_completion_time']:
        check(((c[k]-c.admittime).dt.total_seconds()/3600).between(0,24).all(),k+' window mismatch')
    for k in ['cxr_time','ecg_time','labs_completion_time','labs_available_time']:
        check(c[k].le(c.analysis_anchor).all(),k+' after anchor')
    check(c.analysis_anchor.lt(c.dischtime).all(),'Post-outcome anchor')
    c['sample_id_hash']=[hashlib.sha256(('topic1.sample.v1|'+str(s)).encode()).hexdigest() for s in c.sample_id]
    # CSV uses only identity/position metadata. The label column is NEVER requested.
    for m in ['cxr','ecg']:
        keys=['sample_id','subject_id','hadm_id','split','original_path','processed_path','processed_row']
        extra=['ecg_study_id','ecg_time','sampling_rate_hz','lead_order','filter_mode'] if m=='ecg' else []
        idx=pd.read_csv(MAIN/INDEX[m],usecols=keys+extra)
        idx=idx[idx['split'].eq(split) & idx.sample_id.isin(c.sample_id)]
        check(idx.sample_id.is_unique and set(idx.sample_id)==set(c.sample_id),m+' key coverage mismatch')
        idx=idx.set_index('sample_id').loc[c.sample_id].reset_index()
        for k in ['subject_id','hadm_id','split']:
            check(np.array_equal(idx[k].to_numpy(),c[k].to_numpy()),m+' '+k+' mismatch')
        check(np.array_equal(idx.original_path.to_numpy(),c[m+'_path'].to_numpy()),m+' original path mismatch')
        check({(MAIN/p).resolve() for p in idx.processed_path}=={(MAIN/ARRAY[m]).resolve()},m+' unexpected processed version')
        if m=='ecg':
            check(np.array_equal(idx.ecg_study_id.to_numpy(),c.ecg_study_id.to_numpy()),'ECG record mismatch')
            check((pd.to_datetime(idx.ecg_time)==c.ecg_time).all(),'ECG time mismatch')
            check(idx.sampling_rate_hz.eq(500).all() and idx.filter_mode.eq('none').all(),'ECG preprocessing mismatch')
            leads=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
            check(all(json.loads(x)==leads for x in idx.lead_order),'ECG lead order mismatch')
        positions=idx.processed_row.to_numpy(dtype=np.int64)
        check(len(np.unique(positions))==len(c),'Duplicate processed rows')
        raw=np.load(MAIN/ARRAY[m],mmap_mode='r',allow_pickle=False)
        check(raw.dtype==np.float32 and raw.shape[1:]==SHAPES[m],m+' shape/dtype mismatch')
        check(positions.min()>=0 and positions.max()<len(raw),'Processed row out of bounds')
        dest=np.lib.format.open_memmap(output(folder/(m+'.npy')),mode='w+',dtype=np.float32,shape=(len(c),*SHAPES[m]))
        for start in range(0,len(c),64):
            x=np.array(raw[positions[start:start+64]],copy=True)
            check(np.isfinite(x).all(),'Nonfinite approved '+m+' input')
            dest[start:start+len(x)]=x
        dest.flush(); del dest,raw
        c[m+'_processed_row']=positions
        event('approved_tensor_rows',split=split,modality=m,rows=len(c),label_columns_read_from_csv=[],
              positions_sha256=hashlib.sha256(positions.tobytes()).hexdigest(),source=ARRAY[m])
    dictionary=pd.read_csv(MAIN/LABDIR/'labs_feature_dictionary.csv')
    feature_cols=dictionary.value_column.tolist()+dictionary.indicator_column.tolist()
    check(len(feature_cols)==100 and len(set(feature_cols))==100,'Labs feature ordering')
    lab=pd.read_parquet(MAIN/LABDIR/'labs_features_v1.parquet',filters=[('split','==',split)])
    meta=lab.index.to_frame(index=False)
    check(meta['split'].eq(split).all() and meta.sample_id.is_unique,'Labs filtered index mismatch')
    lab=lab.reset_index().set_index('sample_id').loc[c.sample_id]
    for k in ['subject_id','hadm_id','split','hospital_expire_flag']:
        check(np.array_equal(lab[k].to_numpy(),c[k].to_numpy()),'Labs '+k+' mismatch')
    values=lab[feature_cols].to_numpy(dtype=np.float32)
    check(values.shape==(len(c),100) and np.isfinite(values).all(),'Labs shape/finite')
    check(np.isin(values[:,50:],[0,1]).all(),'Labs indicator not binary')
    np.save(output(folder/'labs.npy'),values,allow_pickle=False)
    c.to_parquet(output(folder/'cohort.parquet'),index=False)
    event('filtered_label_access',split=split,rows=len(c),positives=int(c.hospital_expire_flag.sum()),
          cohort_filter=[['split','==',split]],labs_filter=[['split','==',split]],test_rows_materialized=0)
    files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}
    json_write(folder/'manifest.json',dict(split=split,rows=len(c),positives=int(c.hospital_expire_flag.sum()),
        files=files,cohort_source_sha256=COHORT_SHA,test_access=False),exclusive=True)

def prepare_data():
    for s in ['train','validation']:
        if not output('03_processed/'+s+'/manifest.json').exists(): materialize_split(s)
    frames=[pd.read_parquet(output('03_processed/'+s+'/cohort.parquet')) for s in ['train','validation']]
    for k in ['subject_id','hadm_id','sample_id','sample_id_hash']:
        check(not set(frames[0][k]) & set(frames[1][k]),'Train/validation leakage in '+k)
    json_write('01_inventory/data_acceptance.json',dict(status='PASS',train_rows=len(frames[0]),validation_rows=len(frames[1]),
        patient_intersection=0,admission_intersection=0,post_anchor_features=0,test_access=False),exclusive=True)

class LocalDataset(Dataset):
    def __init__(self,split,features=None,teacher=None):
        split_check(split); self.split=split; self.folder=output('03_processed/'+split)
        from cache_integrity import raw_cache,feature_file,teacher_file
        raw_cache(split)
        if features:
            for m,p in features.items():feature_file(p,split,m)
        if teacher is not None:
            check(split=='train','Teacher cache only allowed in training');teacher_file(teacher)
        self.cohort=pd.read_parquet(self.folder/'cohort.parquet')
        check(self.cohort.split.eq(split).all(),'Local cache split mismatch')
        self.arrays={m:np.load(output(features[m]) if features else self.folder/(m+'.npy'),mmap_mode='r',allow_pickle=False) for m in MODALITIES}
        for m,a in self.arrays.items(): check(len(a)==len(self.cohort),'Feature/input row mismatch: '+m)
        self.teacher=None if teacher is None else np.load(output(teacher),allow_pickle=False)
        if self.teacher is not None: check(self.teacher.shape==(len(self.cohort),),'Teacher alignment')
    def __len__(self): return len(self.cohort)
    def __getitem__(self,i):
        r={m:torch.from_numpy(np.array(a[i],copy=True)) for m,a in self.arrays.items()}
        r.update(label=torch.tensor(float(self.cohort.hospital_expire_flag.iloc[i])),row=torch.tensor(i))
        if self.teacher is not None:r['teacher']=torch.tensor(float(self.teacher[i]))
        return r
