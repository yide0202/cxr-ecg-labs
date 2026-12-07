"""Reapply the unchanged U06 train-only scaler rule to the approved G3 cohort."""
import json,inspect,shutil,time
from pathlib import Path
import numpy as np,pandas as pd,sklearn
from sklearn.preprocessing import StandardScaler
from src.data.features_checks import ROOT,verify_lineage,digest
from src.data.ecg_pipeline import ECGReader,raw_values,normalize,ids_hash,ORDER
from src.data.ecg_batch_read import ordered_prefetch
from src.training.trainer import write_json

OUT=ROOT/'03_processed/ecg/v2_g3'
def main():
    c,h=verify_lineage();assert len(c)==6085
    if OUT.exists():raise FileExistsError('Never overwrite an existing ECG revision')
    if shutil.disk_usage(ROOT).free-6085*12*5000*4<30*1024**3:raise RuntimeError('Disk headroom below 30 GiB')
    OUT.mkdir()
    reader=ECGReader();old=reader.cohort
    keys=old.reset_index().set_index('sample_id')['index']
    positions=keys.loc[c.sample_id].to_numpy()
    assert set(old.sample_id)-set(c.sample_id)==set(json.loads((ROOT/'05_configs/labs_data_revision.json').read_text())['excluded_sample_ids'])
    for field in ['subject_id','hadm_id','split','hospital_expire_flag','ecg_path','ecg_time']:
        assert old.set_index('sample_id').loc[c.sample_id,field].reset_index(drop=True).equals(c[field].reset_index(drop=True))
    protected={str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in
        [ROOT/'03_processed/ecg/v1/ecg_5000.npy',ROOT/'03_processed/ecg/v1/ecg_normalization.json',
         ROOT/'03_processed/ecg/v1/ecg_processed_index.csv',ROOT/'02_cohort/cohort_index_v1.parquet']}
    train=positions[c.split.eq('train')];assert len(train)==5416
    s=StandardScaler();used=[];sums=np.zeros(12);squares=np.zeros(12);count=0
    started=time.perf_counter()
    for j,(i,raw) in enumerate(ordered_prefetch(lambda i:raw_values(reader,i),train)):
        x=raw.astype(np.float64);s.partial_fit(x.T);sums+=x.sum(1);squares+=(x*x).sum(1);count+=5000
        used.append(reader.rows[int(i)]['sample_id'])
        if (j+1)%1000==0:print(json.dumps({'phase':'train_scaler','rows':j+1,'total':len(train)}),flush=True)
    assert used==c.loc[c.split.eq('train'),'sample_id'].tolist()
    assert not set(used)&set(c.loc[c.split.ne('train'),'sample_id'])
    np.testing.assert_allclose(s.mean_,sums/count,atol=1e-12,rtol=1e-9)
    np.testing.assert_allclose(s.var_,squares/count-(sums/count)**2,atol=1e-12,rtol=1e-9)
    assert np.isfinite(s.scale_).all() and (s.var_>0).all()
    cfg=json.loads((ROOT/'03_processed/ecg/v1/ecg_normalization.json').read_text())
    cfg.update(version='ecg_wfdb_v2_g3_train_zscore',cohort_sha256=h,fit_admissions=len(train),
        fit_sample_ids=used,fit_sample_ids_sha256=ids_hash(used),timepoints_per_lead=count,
        mean_mV=s.mean_.tolist(),variance_mV2=s.var_.tolist(),std_mV=s.scale_.tolist(),
        implementation_sha256=digest(inspect.getfile(StandardScaler)),
        revision_reason='Same U06 algorithm, refitted only on 5416 G3-retained train admissions; no new filter, clipping or imputation.')
    write_json(OUT/'ecg_normalization.json',cfg)
    shutil.copy2(ROOT/'03_processed/ecg/v1/ecg_filter_config.yaml',OUT/'ecg_filter_config.yaml')
    index=pd.read_csv(ROOT/'03_processed/ecg/v1/ecg_processed_index.csv').set_index('sample_id').loc[c.sample_id].reset_index()
    norm_sha=digest(OUT/'ecg_normalization.json')
    target=OUT/'ecg_5000.npy';partial=OUT/'ecg_5000.partial.npy'
    a=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=(len(c),12,5000))
    lo=float('inf');hi=-float('inf')
    for j,(i,raw) in enumerate(ordered_prefetch(lambda i:raw_values(reader,i),positions)):
        x=normalize(raw,s);assert x.shape==(12,5000) and np.isfinite(x).all()
        a[j]=x;lo=min(lo,float(x.min()));hi=max(hi,float(x.max()))
        if (j+1)%1000==0:print(json.dumps({'phase':'apply_scaler','rows':j+1,'total':len(c)}),flush=True)
    a.flush();del a;partial.rename(target)
    index['processed_row']=np.arange(len(c));index['processed_path']=str(target.relative_to(ROOT)).replace('\\','/')
    index['normalization_path']='03_processed/ecg/v2_g3/ecg_normalization.json'
    index['normalization_sha256']=norm_sha;index['cohort_sha256']=h;index['processing_version']=cfg['version']
    assert index.sample_id.tolist()==c.sample_id.tolist() and index.sample_id.is_unique
    index.to_csv(OUT/'ecg_processed_index.csv',index=False)
    for path,sha in protected.items():assert digest(ROOT/path)==sha
    manifest={'status':'PASS','revision':'v2_g3','cohort_sha256':h,'rows':len(c),
        'split_counts':c.split.value_counts().to_dict(),'train_fit_rows':len(train),'heldout_fit_rows':0,
        'shape':[len(c),12,5000],'dtype':'float32','minimum':lo,'maximum':hi,
        'original_files_preserved':True,'protected_hashes':protected,'source':str(Path(__file__).relative_to(ROOT)),
        'source_sha256':digest(Path(__file__)),'elapsed_seconds':time.perf_counter()-started,
        'required_outputs':{n:digest(OUT/n) for n in ['ecg_normalization.json','ecg_filter_config.yaml','ecg_processed_index.csv','ecg_5000.npy']}}
    write_json(OUT/'u06_manifest.json',manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['protected_hashes','required_outputs']}),flush=True)
if __name__=='__main__':main()
