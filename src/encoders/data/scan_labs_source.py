"""Step 49 source inventory: one readonly pass reused by steps 50-51."""
from pathlib import Path
import sys, time, json, hashlib
import pandas as pd
from isal import igzip
ROOT=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
sys.path.insert(0,str(ROOT/'src/data'))
from check_labs_missingness import read_labs_dictionary, RELEASE_DIR
out=ROOT/'03_processed/labs/v1/audit'; out.mkdir(parents=True,exist_ok=True)
c=pd.read_parquet(ROOT/'02_cohort/cohort_index_v1.parquet')
ids=set(map(int,read_labs_dictionary(ROOT/'00_raw_readonly'/RELEASE_DIR/'code/constants.py')))
intervals=c[['subject_id','hadm_id','admittime']].copy(); intervals['admittime']=pd.to_datetime(intervals.admittime)
subjects=set(c.subject_id); parts=[]; total=0; window_nonnumeric=0; start=time.perf_counter()
cols=['labevent_id','subject_id','hadm_id','specimen_id','itemid','charttime','value','valuenum','valueuom','ref_range_lower','ref_range_upper']
with igzip.open(ROOT/'00_raw_readonly/labevents.csv.gz','rt',encoding='utf-8') as f:
    for n,x in enumerate(pd.read_csv(f,usecols=cols,chunksize=1000000,low_memory=False),1):
        total+=len(x)
        x=x[x.subject_id.isin(subjects)&x.itemid.isin(ids)].copy()
        if not x.empty:
            x=x.rename(columns={'hadm_id':'source_hadm_id'}).merge(intervals,on='subject_id',how='inner',validate='many_to_many')
            x['charttime']=pd.to_datetime(x.charttime,errors='raise')
            x['hours_from_admit']=(x.charttime-x.admittime).dt.total_seconds()/3600
            x=x[x.hours_from_admit.between(0,24)].copy()
            window_nonnumeric+=int(x.valuenum.isna().sum())
            x=x[x.valuenum.notna()]
            if not x.empty: parts.append(x.drop(columns='admittime'))
        if n%10==0: print(f'SOURCE_INVENTORY rows={total:,} numeric_window={sum(map(len,parts)):,} seconds={time.perf_counter()-start:.1f}',flush=True)
x=pd.concat(parts,ignore_index=True); x.to_parquet(out/'labs_window_numeric.parquet',index=False)
meta={'source_rows_scanned':total,'numeric_window_rows':len(x),'nonnumeric_window_rows':window_nonnumeric,'seconds':time.perf_counter()-start,'cohort_sha256':hashlib.sha256((ROOT/'02_cohort/cohort_index_v1.parquet').read_bytes()).hexdigest(),'scope':'50 official itemids; current cohort subject/admission 0-24h; same subject/time linkage as U04; numeric valuenum only'}
(out/'labs_source_scan.json').write_text(json.dumps(meta,indent=2),encoding='utf-8'); print(json.dumps(meta),flush=True)
