from pathlib import Path
import argparse,hashlib,json,sys,time,zipfile
import numpy as np,pandas as pd
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1]
E=Path(r'E:\new topic1')
CXR=Path(r'E:\new topic1\00_raw_readonly\mimic-cxr-2.0.0-metadata.csv.gz')
ECG=E/'03_processed/ecg/v1/quality_resolution/record_list.csv'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def dump(path,obj):
 with Path(path).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False,default=str)
def log(stage,**v):
 x=dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),stage=stage,**v)
 print(json.dumps(x,ensure_ascii=False),flush=True)
 with (R/'logs/cxr_ecg_link_select.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n')
def admit():
 lock=json.loads((R/'inventory/ADMISSION_BASE_LOCK.json').read_text(encoding='utf8'))
 assert sha(R/'data/admission_base.parquet')==lock['files']['admission_base.parquet']
 a=pd.read_parquet(R/'data/admission_base.parquet',columns=['subject_id','hadm_id','admittime','dischtime','t0','row_id','sample_id_hash','role'])
 assert a.hadm_id.is_unique and a.row_id.is_unique and len(a)==9605
 assert (a.t0==a.admittime+pd.Timedelta(hours=24)).all() and (a.dischtime>a.t0).all()
 return a

def records(kind):
 if kind=='cxr':
  x=pd.read_csv(CXR,dtype={'StudyDate':str,'StudyTime':str},low_memory=False)
  st=x.StudyTime.str.split('.',n=1,expand=True)
  seconds=st[0].str.zfill(6)+'.'+st[1].fillna('0').str[:9].str.pad(9,side='right',fillchar='0')
  x['cxr_time']=pd.to_datetime(x.StudyDate+seconds,format='%Y%m%d%H%M%S.%f',errors='raise')
  x=x.rename(columns={'study_id':'cxr_study_id','dicom_id':'cxr_dicom_id','ViewPosition':'cxr_view'})
  x['cxr_path']='files/p'+x.subject_id.astype(str).str[:2]+'/p'+x.subject_id.astype(str)+'/s'+x.cxr_study_id.astype(str)+'/'+x.cxr_dicom_id+'.jpg'
  x['cxr_view_qualified']=x.cxr_view.isin(['AP','PA'])
  cols=['subject_id','cxr_study_id','cxr_dicom_id','cxr_time','cxr_path','cxr_view','cxr_view_qualified','Rows','Columns']
  x=x[cols]
 else:
  x=pd.read_csv(ECG,usecols=['subject_id','study_id','ecg_time','path']).rename(columns={'study_id':'ecg_study_id','path':'ecg_path'})
  x['ecg_time']=pd.to_datetime(x.ecg_time,errors='raise')
 key='cxr_dicom_id' if kind=='cxr' else 'ecg_study_id'
 assert x[key].is_unique and x[kind+'_time'].notna().all()
 return x,key

def link():
 a=admit()
 raw=pd.read_csv(R/'data/admissions.csv.gz',usecols=['subject_id','hadm_id','admittime','dischtime'])
 raw=raw[raw.subject_id.isin(set(a.subject_id))].copy()
 for c in ['admittime','dischtime']:raw[c]=pd.to_datetime(raw[c],errors='raise')
 assert raw.hadm_id.is_unique
 plan=dict(status='FROZEN_BEFORE_RECORD_LINKING',code_sha256=sha(__file__),base_sha256=sha(R/'data/admission_base.parquet'),protocol_sha256=sha(R/'config/S03_ASSET_SCOPE_LOCK.json'),source_sha256={str(p):sha(p) for p in [CXR,ECG,R/'data/admissions.csv.gz',R/'code/raw_preprocess_bridge.py']},label_columns_loaded=False,timestamp_parsing='Retain fractional acquisition time to nanosecond precision; truncate only beyond9 textual decimal digits (CSV floating-point representation tail); no whole-second rounding',selection='same subject,admittime<=acquisition<=t0;CXR AP/PA earliest time,dicom;ECG earliest time,study after independent original quality check',ambiguity='same source record is within more than one original admission interval [admittime,dischtime),checking all original admissions of new-base patients,not only new eligible subset',coverage_counts='per admission: all records of subject before admission,within inclusive0-24 window,aftert0;after-window count is a descriptive source inventory and never an input',cxr_payload='try chronological qualified AP/PA via pure registered bridge;bad JPEG flagged and try next;discard pixel arrays after check',new_cohort_filter='none;all9605base rows retained in coverage',internal251_access=False)
 dump(R/'config/CXR_ECG_LINK_SELECTION_LOCK_v3.json',plan)
 coverage=a[['row_id','sample_id_hash','role','subject_id','hadm_id']].copy()
 audits={}
 for kind in ['ecg','cxr']:
  x,key=records(kind);tc=kind+'_time'
  x=x[x.subject_id.isin(set(a.subject_id))].copy()
  assigned=raw.merge(x,on='subject_id',how='inner',validate='many_to_many')
  assigned=assigned[(assigned[tc]>=assigned.admittime)&(assigned[tc]<assigned.dischtime)].copy()
  mult=assigned.groupby(key).hadm_id.nunique()
  ambiguous=set(mult[mult>1].index)
  amb=assigned[assigned[key].isin(ambiguous)].copy()
  ambtarget=R/f'data/{kind}_ambiguous_admission_links.parquet'
  if ambtarget.exists():assert amb.reset_index(drop=True).equals(pd.read_parquet(ambtarget)),'Existing ambiguity records differ'
  else:amb.to_parquet(ambtarget,index=False)
  linked=a.merge(x,on='subject_id',how='left',validate='many_to_many')
  present=linked[key].notna()
  before=present&(linked[tc]<linked.admittime)
  inside=present&(linked[tc]>=linked.admittime)&(linked[tc]<=linked.t0)
  after=present&(linked[tc]>linked.t0)
  sourcecounts=x.groupby('subject_id').size()
  coverage[kind+'_subject_records_total']=coverage.subject_id.map(sourcecounts).fillna(0).astype('int64')
  coverage[kind+'_subject_in_release']=coverage[kind+'_subject_records_total'].gt(0)
  for name,mask in [('before_admit',before),('within0_24_all_records',inside),('after_t0',after)]:
   values=linked.loc[mask].groupby('hadm_id').size()
   coverage[kind+'_'+name]=coverage.hadm_id.map(values).fillna(0).astype('int64')
  w=linked.loc[inside].copy();w[kind+'_hours']=(w[tc]-w.admittime).dt.total_seconds()/3600
  w['ambiguous_admission_link']=w[key].isin(ambiguous)
  av=w[w.ambiguous_admission_link].groupby('hadm_id').size()
  coverage[kind+'_window_ambiguous']=coverage.hadm_id.map(av).fillna(0).astype('int64')
  if kind=='cxr':
   w['cxr_view_qualified']=w.cxr_view_qualified.astype(bool)
   w['candidate_eligible']=w.cxr_view_qualified&~w.ambiguous_admission_link
   w['record_reason']=np.select([w.ambiguous_admission_link,~w.cxr_view_qualified],['ambiguous_admission_link','view_not_AP_PA'],default='eligible_AP_PA_pending_decode')
   for title,mask in [('window_AP_PA',w.cxr_view_qualified),('window_other_or_missing_view',~w.cxr_view_qualified)]:
    counts=w.loc[mask].groupby('hadm_id').size();coverage['cxr_'+title]=coverage.hadm_id.map(counts).fillna(0).astype('int64')
  else:
   w=w[~w.ambiguous_admission_link].copy();w['candidate_eligible']=True;w['record_reason']='pending_original_waveform_quality'
   w['ecg_study_id']=w.ecg_study_id.astype('int64')
  if kind=='cxr':w['cxr_study_id']=w.cxr_study_id.astype('int64')
  w=w.sort_values(['hadm_id',tc,key],kind='stable').reset_index(drop=True)
  target=R/f'data/{kind}_records_0_24.parquet'
  if target.exists():assert w.equals(pd.read_parquet(target)),'Existing candidate records differ'
  else:w.to_parquet(target,index=False)
  qualified=w[w.candidate_eligible]
  counts=qualified.groupby('hadm_id').size();coverage[kind+'_qualified_metadata_candidates']=coverage.hadm_id.map(counts).fillna(0).astype('int64')
  audits[kind]=dict(source_records_for_base_patients=len(x),subject_release_coverage=int(coverage[coverage[kind+'_subject_in_release']].subject_id.nunique()),base_admissions_with_release_subject=int(coverage[kind+'_subject_in_release'].sum()),window_records=len(w),candidate_records=len(qualified),candidate_admissions=int(qualified.hadm_id.nunique()),ambiguous_source_records_all_admissions=len(ambiguous),ambiguous_source_record_links_all_admissions=len(amb),source_file=str(CXR if kind=='cxr' else ECG),records_sha256=sha(R/f'data/{kind}_records_0_24.parquet'))
  log('records_linked',modality=kind,**audits[kind])
  if kind=='ecg' and not (R/'inventory/ECG_CANDIDATES_READY.json').exists():dump(R/'inventory/ECG_CANDIDATES_READY.json',dict(status='READY_FOR_TARGET_EXTRACTION',**audits[kind],source_code_sha256=sha(__file__),candidate_path=str(R/'data/ecg_records_0_24.parquet'),no_labels_loaded=True))
 coverage['cxr_coverage_caveat']='MIMIC-CXR ED-selected source;no subject record does not prove no clinical examination'
 coverage['ecg_coverage_caveat']='MIMIC-IV-ECG release;no matched record means unavailable in linked release,not verified no clinical examination'
 assert len(coverage)==len(a) and coverage.hadm_id.is_unique
 coverage.to_csv(R/'data/modality_record_coverage.csv',index=False)
 dump(R/'inventory/CXR_ECG_LINK_COMPLETE.json',dict(status='PASS',base_admissions=len(a),base_patients=int(a.subject_id.nunique()),audits=audits,all_base_admissions_retained=True,no_labels_loaded=True,coverage_sha256=sha(R/'data/modality_record_coverage.csv'),source_code_sha256=sha(__file__)))

def select_cxr():
 import torch
 from raw_preprocess_bridge import CXRPreprocessor
 torch.set_num_threads(2)
 plan=json.loads((R/'config/CXR_ECG_LINK_SELECTION_LOCK_v3.json').read_text(encoding='utf8'))
 assert sha(__file__)==plan['code_sha256']
 assert sha(R/'code/raw_preprocess_bridge.py')==plan['source_sha256'][str(R/'code/raw_preprocess_bridge.py')]
 w=pd.read_parquet(R/'data/cxr_records_0_24.parquet');w=w[w.candidate_eligible].copy()
 w['archive_prefix']=w.cxr_path.str.split('/').str[1]
 pre=CXRPreprocessor();selected=[];attempts=[];failed=[];done=set();started=time.time()
 for prefix,g in w.groupby('archive_prefix',sort=True):
  folder=Path(r'F:\mimic-cxr-jpg_2.0.0\files_P10-P12') if prefix in ('p10','p11') else Path(r'G:\files_P13-P19')
  archive=folder/(prefix+'.zip');before=archive.stat()
  with zipfile.ZipFile(archive) as z:
   for row in g.sort_values(['hadm_id','cxr_time','cxr_dicom_id'],kind='stable').itertuples(index=False):
    if int(row.hadm_id) in done:continue
    common=dict(row_id=int(row.row_id),subject_id=int(row.subject_id),hadm_id=int(row.hadm_id),cxr_path=row.cxr_path,cxr_time=row.cxr_time,cxr_dicom_id=row.cxr_dicom_id,archive=str(archive))
    try:
     info=z.getinfo(row.cxr_path.removeprefix('files/'))
     if info.file_size<=0:raise RuntimeError('Previously verified nonempty source member is empty')
     payload=z.read(info)
     arr,audit=pre.read_jpg(payload)
     assert arr.shape==(3,224,224) and np.isfinite(arr).all()
     chosen=row._asdict();chosen.update(archive_path=str(archive),archive_member=info.filename,jpg_bytes=info.file_size,jpg_crc32=f'{info.CRC:08x}',jpg_sha256=hashlib.sha256(payload).hexdigest(),preprocess_shape='3x224x224',preprocess_dtype='float32',preprocess_min=float(arr.min()),preprocess_max=float(arr.max()),cxr_quality_pass=True)
     selected.append(chosen);done.add(int(row.hadm_id));attempts.append(dict(**common,passed=True,reason='PASS',error=''));del arr,payload
    except (OSError,ValueError) as exc:
     problem=dict(**common,passed=False,reason='decode_or_preprocessing_rejected',error=repr(exc));attempts.append(problem);failed.append(problem)
    if len(attempts)%500==0:log('cxr_selection_progress',attempted=len(attempts),selected=len(selected),failed=len(failed),seconds=round(time.time()-started,1))
  assert (archive.stat().st_size,archive.stat().st_mtime_ns)==(before.st_size,before.st_mtime_ns)
  log('cxr_prefix_complete',prefix=prefix,selected_total=len(selected),attempted_total=len(attempts),failed_total=len(failed))
 out=pd.DataFrame(selected).sort_values('row_id').reset_index(drop=True)
 assert out.hadm_id.is_unique and out.cxr_dicom_id.is_unique and (out.cxr_time<=out.t0).all() and (out.cxr_time>=out.admittime).all()
 out.to_parquet(R/'data/cxr_selected.parquet',index=False)
 pd.DataFrame(attempts).to_parquet(R/'data/cxr_decode_attempts.parquet',index=False)
 pd.DataFrame(failed,columns=list(attempts[0]) if attempts else []).to_csv(R/'data/cxr_decode_rejections.csv',index=False)
 counts=w.groupby('hadm_id').size();a=admit();coverage=a[['row_id','sample_id_hash','subject_id','hadm_id']].copy()
 coverage['candidate_count']=coverage.hadm_id.map(counts).fillna(0).astype('int64');coverage['cxr_available']=coverage.hadm_id.isin(done)
 coverage['selection_reason']=np.where(coverage.cxr_available,'earliest_AP_PA_decode_pass',np.where(coverage.candidate_count.eq(0),'no_unambiguous_AP_PA_candidate_0_24','all_candidates_decode_rejected'))
 coverage.to_csv(R/'data/cxr_selection_coverage.csv',index=False)
 dump(R/'inventory/CXR_SELECTION_COMPLETE.json',dict(status='PASS',candidate_records=len(w),candidate_admissions=int(w.hadm_id.nunique()),selected_admissions=len(out),decoded_attempts=len(attempts),decode_rejections=len(failed),all_base_admissions=len(a),source_code_sha256=sha(__file__),selected_sha256=sha(R/'data/cxr_selected.parquet'),no_pixel_tensor_cache_written=True,no_labels_loaded=True,no_model_inference=True,elapsed_seconds=time.time()-started))
 log('cxr_selection_complete',selected_admissions=len(out),rejected_attempts=len(failed),elapsed_seconds=round(time.time()-started,1))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['link','select_cxr'],required=True);args=p.parse_args()
 if args.phase=='link':link()
 else:select_cxr()