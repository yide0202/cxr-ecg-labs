"""Admission-first frozen Labs extraction; no fit and no model access."""
from pathlib import Path
import hashlib,json,time,os,sys
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from isal import igzip
from raw_preprocess_bridge import LabsPreprocessor,source_manifest
R=Path(__file__).resolve().parents[1];B=Path(r'E:\new topic1');OUT=R/'data'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def dump(p,x):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,default=str,allow_nan=False)
def main():
 t=time.perf_counter();assert not (OUT/'labs_window_expanded.parquet').exists()
 c=pd.read_parquet(OUT/'admission_base.parquet',columns=['subject_id','hadm_id','admittime','t0','row_id'])
 a=pd.read_parquet(OUT/'admission_screening.parquet',columns=['subject_id','hadm_id','admittime','dischtime','deathtime'])
 a=a[a.subject_id.isin(c.subject_id)].copy();a['observation_end']=a[['dischtime','deathtime']].min(axis=1)
 keys=a[['subject_id','hadm_id','admittime','observation_end']];wanted=set(c.hadm_id);subjects=set(c.subject_id)
 b=LabsPreprocessor();ids=set(b.ids);raw=B/'00_raw_readonly/labevents.csv.gz';state=(raw.stat().st_size,raw.stat().st_mtime_ns)
 lock={'status':'FROZEN_BEFORE_EXTRACTION','code_sha256':sha(__file__),'base_lock_sha256':sha(R/'inventory/ADMISSION_BASE_LOCK.json'),'protocol_sha256':sha(R/'config/EXPANSION_PROTOCOL_LOCK.json'),'sources':source_manifest(),'Labs_source':str(raw),'null_hadm_rule':'unique temporal assignment against ALL admissions of target subjects; recorded nonnullhadm never reassigned','new_fits':0}
 dump(R/'config/LABS_EXTRACTION_LOCK.json',lock)
 cols=['labevent_id','subject_id','hadm_id','itemid','charttime','storetime','valuenum','valueuom'];tot=0;amb=0;parts=[];stats=[];writer=None;units=[];winrows=0
 # The source archive is read-only; excluded subjects are filtered before value analysis.
 with igzip.open(raw,'rt',encoding='utf-8') as f:
  for chunk in pd.read_csv(f,usecols=cols,chunksize=1_000_000,low_memory=False):
   tot+=len(chunk);x=chunk[chunk.subject_id.isin(subjects)&chunk.itemid.isin(ids)].copy()
   if x.empty:continue
   x=x.rename(columns={'hadm_id':'source_hadm_id'})
   for col in ['charttime','storetime']:x[col]=pd.to_datetime(x[col],errors='raise')
   direct=x[x.source_hadm_id.isin(wanted)].merge(keys,left_on=['subject_id','source_hadm_id'],right_on=['subject_id','hadm_id'],how='left',validate='many_to_one')
   if direct.hadm_id.isna().any():raise RuntimeError('Explicit labhadm/subject mismatch')
   null=x[x.source_hadm_id.isna()].merge(keys,on='subject_id',how='inner')
   null=null[null.charttime.ge(null.admittime)&null.charttime.lt(null.observation_end)]
   dup=null.labevent_id.duplicated(keep=False);amb+=int(null.loc[dup,'labevent_id'].nunique());null=null[~dup&null.hadm_id.isin(wanted)]
   z=pd.concat([direct,null],ignore_index=True)
   z=z[z.charttime.ge(z.admittime)&z.charttime.lt(z.observation_end)].copy()
   if z.empty:continue
   z['hadm_id']=z.hadm_id.astype('int64');z['hours_from_admit']=(z.charttime-z.admittime).dt.total_seconds()/3600
   z['in_window']=z.hours_from_admit.between(0,24)
   s=z.groupby('hadm_id').agg(raw_records_in_admission=('labevent_id','size'),raw_records_0_24=('in_window','sum'),earliest_raw_charttime=('charttime','min')).reset_index()
   stats.append(s)
   z=z[z.in_window].drop(columns='in_window')
   if z.empty:continue
   if z.duplicated(['hadm_id','labevent_id']).any():raise RuntimeError('Duplicate event assignment')
   z,u=b.harmonize(z)
   if len(u):units.append(u.groupby(['itemid','source_unit']).size().rename('events').reset_index())
   z['analysis_anchor']=z.admittime+pd.Timedelta(hours=24)
   z['finite_value']=np.isfinite(z.harmonized_value)
   z['unit_known']=z.multiplier.notna()&z.offset.notna()
   z['eligible']=z.finite_value&z.unit_known&z.storetime.notna()&z.storetime.le(z.analysis_anchor)
   z['reason']=np.select([~np.isfinite(z.valuenum),~z.unit_known,~z.finite_value,z.storetime.isna(),z.storetime.gt(z.analysis_anchor)],['raw_value_nonfinite','unknown_unit','harmonized_nonfinite','storetime_missing','storetime_after_t0'],default='eligible')
   tb=pa.Table.from_pandas(z,preserve_index=False)
   if writer is None:writer=pq.ParquetWriter(OUT/'labs_window_expanded.parquet',tb.schema,compression='zstd')
   else:tb=tb.cast(writer.schema)
   writer.write_table(tb);winrows+=len(z)
   first=z[z.eligible].sort_values(['hadm_id','itemid','charttime','labevent_id'],kind='stable').drop_duplicates(['hadm_id','itemid'])
   parts.append(first)
   if tot%10_000_000==0:print(json.dumps({'scanned':tot,'window_events':winrows,'seconds':time.perf_counter()-t}),flush=True)
 if writer is not None:writer.close()
 assert writer is not None,'No window lab events'
 selected=pd.concat(parts,ignore_index=True).sort_values(['hadm_id','itemid','charttime','labevent_id'],kind='stable').drop_duplicates(['hadm_id','itemid'])
 selected.to_parquet(OUT/'labs_selected.parquet',index=False,compression='zstd')
 agg=pd.concat(stats).groupby('hadm_id',as_index=False).agg(raw_records_in_admission=('raw_records_in_admission','sum'),raw_records_0_24=('raw_records_0_24','sum'),earliest_raw_charttime=('earliest_raw_charttime','min'))
 agg= c[['hadm_id','row_id']].merge(agg,on='hadm_id',how='left',validate='one_to_one')
 for col in ['raw_records_in_admission','raw_records_0_24']:agg[col]=agg[col].fillna(0).astype(int)
 agg['observed_labs']=agg.hadm_id.map(selected.groupby('hadm_id').itemid.nunique()).fillna(0).astype(int)
 agg['first_selected_charttime']=agg.hadm_id.map(selected.groupby('hadm_id').charttime.min())
 agg['last_selected_charttime']=agg.hadm_id.map(selected.groupby('hadm_id').charttime.max())
 agg['first_selected_storetime']=agg.hadm_id.map(selected.groupby('hadm_id').storetime.min())
 reasons=pd.read_parquet(OUT/'labs_window_expanded.parquet',columns=['hadm_id','reason']).groupby(['hadm_id','reason']).size().unstack(fill_value=0)
 agg=agg.merge(reasons.add_prefix('reason_'),left_on='hadm_id',right_index=True,how='left',validate='one_to_one')
 agg['availability_reason']=np.select([agg.observed_labs.gt(0),agg.raw_records_0_24.eq(0)],['available','no_selected_feature_record_before_t0'],default='all_window_records_failed_frozen_rules')
 agg.to_parquet(OUT/'labs_availability.parquet',index=False)
 if units:pd.concat(units).groupby(['itemid','source_unit'],as_index=False).events.sum().to_csv(OUT/'unknown_lab_units.csv',index=False)
 else:pd.DataFrame(columns=['itemid','source_unit','events']).to_csv(OUT/'unknown_lab_units.csv',index=False)
 present=c[c.hadm_id.isin(selected.hadm_id)].sort_values('row_id')
 values,details=b.transform(selected,present.hadm_id.tolist());inputs=np.zeros((len(c),100),np.float32);inputs[present.row_id.to_numpy()]=values
 np.save(OUT/'labs_features.npy',inputs,allow_pickle=False)
 assert inputs.shape==(len(c),100) and np.isfinite(inputs).all()
 assert (raw.stat().st_size,raw.stat().st_mtime_ns)==state
 result={'status':'COMPLETE','source_rows_scanned':tot,'window_events':winrows,'selected_events':len(selected),'admissions_with_labs':len(present),'base_admissions':len(c),'ambiguous_null_hadm_excluded':amb,'source_unchanged':True,'fitting_performed':False,'internal251_artifact_access':False,'seconds':time.perf_counter()-t,'files':{n:sha(OUT/n) for n in ['labs_window_expanded.parquet','labs_selected.parquet','labs_availability.parquet','unknown_lab_units.csv','labs_features.npy']},'preprocessing_source_hashes':lock['sources']}
 dump(R/'inventory/LABS_EXTRACTION_COMPLETE.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
