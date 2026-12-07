"""Step38: versioned deterministic CXR tensor cache and one-to-one index."""
import json,shutil
import numpy as np
import pandas as pd
import torch
from src.data.cxr_reader import ROOT,OUT,VERSION,CXRReader,digest
from src.data.cxr_val_transform import CXRValTransform

def main():
    assert json.loads((OUT/'step37_acceptance.json').read_text())['status']=='PASS'
    torch.set_num_threads(4);r=CXRReader();tf=CXRValTransform()
    needed=len(r)*3*224*224*4
    if shutil.disk_usage(ROOT).free-needed<30*1024**3:raise RuntimeError('Insufficient disk headroom')
    final=OUT/'cxr_224.npy';tmp=OUT/'cxr_224.partial.npy'
    if final.exists() or tmp.exists(): raise RuntimeError('Existing cache must be investigated, not overwritten')
    cache=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(len(r),3,224,224))
    for i in range(len(r)):
        cache[i]=tf(r.read(i,True)).numpy()
        if (i+1)%1000==0:print(f'CACHE {i+1}/{len(r)}',flush=True)
    cache.flush();del cache
    tmp.rename(final)
    q=pd.read_csv(OUT/'cxr_quality_flags.csv')
    index=r.mapping.merge(q[['sample_id','flags','quality_pass','decision','orientation_status']],on='sample_id',validate='one_to_one')
    index=index.set_index('sample_id').loc[r.cohort.sample_id].reset_index()
    assert index.hadm_id.tolist()==r.cohort.hadm_id.tolist()
    index['processed_path']=str(final.relative_to(ROOT));index['processed_row']=np.arange(len(index))
    index['processing_version']=VERSION;index['shape']='3x224x224';index['dtype']='float32'
    index['channels']=3;index['height']=224;index['width']=224
    index['stored_tensor_augmentation']='none_deterministic_base'
    index['online_transform']=np.where(index.split=='train','cxr_train_transform_v1','cxr_val_transform_v1')
    index['online_input']=np.where(index.split=='train','official_npy_320_inverse_normalized','processed_npy_224')
    index['val_transform_sha256']=digest(ROOT/'src/data/cxr_val_transform.py')
    index['train_transform_sha256']=digest(ROOT/'src/data/cxr_train_transform.py')
    index['hospital_expire_flag']=r.cohort.hospital_expire_flag.to_numpy()
    assert index.quality_pass.all() and index.sample_id.is_unique
    index.to_csv(OUT/'cxr_processed_index.csv',index=False)
    file_hash=digest(final)
    (OUT/'cxr_224.sha256').write_text(file_hash+'  cxr_224.npy\n',encoding='utf-8')
    result=dict(step=38,status='PASS',rows=len(index),one_to_one=True,shape=[len(index),3,224,224],
        bytes=final.stat().st_size,tensor_sha256=file_hash,cohort_sha256=digest(ROOT/'02_cohort/cohort_index_v1.parquet'),
        counts=index.groupby('split').size().to_dict(),validation_test_random_augmentation=False)
    (OUT/'step38_acceptance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
