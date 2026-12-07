"""Versioned U08 adapter: unchanged CXR/Labs plus current-cohort ECG scaler."""
import numpy as np,pandas as pd
from src.data.tri_modal_dataset import TriModalDataset
from src.data.features_checks import read,digest,check

class TriModalDatasetG3(TriModalDataset):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        folder=self.root/'03_processed/ecg/v2_g3'
        manifest=read(folder/'u06_manifest.json')
        check(manifest['status']=='PASS' and manifest['cohort_sha256']==self.cohort_sha256,'ECG revision mismatch')
        check(digest(folder/'ecg_processed_index.csv')==manifest['required_outputs']['ecg_processed_index.csv'],'ECG index changed')
        check(digest(folder/'ecg_normalization.json')==manifest['required_outputs']['ecg_normalization.json'],'ECG scaler changed')
        index=pd.read_csv(folder/'ecg_processed_index.csv')
        check(index.sample_id.is_unique and len(index)==6085,'ECG revision coverage')
        rows=index.set_index('sample_id').loc[self.cohort.sample_id].reset_index()
        for k in ['subject_id','hadm_id','split','hospital_expire_flag']:
            check(np.array_equal(rows[k].to_numpy(),self.cohort[k].to_numpy()),'ECG revised '+k+' mismatch')
        for old,new,c in zip(self.ecg,rows.to_dict('records'),self.rows):
            for k in ['original_path','source_path','sampling_rate_hz','lead_order','filter_mode','ecg_study_id']:
                check(old[k]==new[k],'ECG source/lead/filter changed: '+k)
            check(pd.Timestamp(new['ecg_time'])==pd.Timestamp(c['ecg_time']),'ECG time changed')
            check(new['cohort_sha256']==self.cohort_sha256,'ECG row revision')
        paths=set(rows.processed_path)
        check(paths=={'03_processed/ecg/v2_g3/ecg_5000.npy'},'ECG tensor path mismatch')
        a=np.load(self.root/next(iter(paths)),mmap_mode='r',allow_pickle=False)
        check(a.shape==(6085,12,5000) and a.dtype==np.float32,'ECG tensor shape/dtype')
        self.ecg=rows.to_dict('records')
        self.ecg_revision=manifest['revision']
        self.schema={**self.schema,'ecg_revision':self.ecg_revision}
    def provenance(self,index):
        value=super().provenance(index)
        value['ecg_revision']=self.ecg_revision
        return value
