"""Integrate all otherwise-eligible admissions, without changing any prior cohort or model."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
N=Path(__file__).resolve().parents[1];R=N.parent/'mounted_raw_recheck_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,o):
 with p.open('x',encoding='utf8') as f:json.dump(o,f,indent=2,ensure_ascii=False,default=str)
def main():
 assert not (N/'data/cohort_s03.parquet').exists()
 for name,status in [('CXR_SELECTION_COMPLETE.json','PASS'),('ECG_SELECTION_COMPLETE.json','PASS'),('LABS_EXTRACTION_COMPLETE.json','COMPLETE')]:
  assert read(N/'inventory'/name)['status']==status
 oldlock=read(R/'inventory/INPUT_COHORT_LOCK.json')
 assert sha(R/'data/cohort_expanded.parquet')==oldlock['files'][str(Path('data')/'cohort_expanded.parquet')]
 oldlink=read(R/'config/CXR_ECG_LINK_SELECTION_LOCK_v3.json')['source_sha256'];newlink=read(N/'config/CXR_ECG_LINK_SELECTION_LOCK_v3.json')['source_sha256'];source_same={}
 for suffix in ['mimic-cxr-2.0.0-metadata.csv.gz','record_list.csv','admissions.csv.gz','raw_preprocess_bridge.py']:
  x=next(v for k,v in oldlink.items() if k.endswith(suffix));y=next(v for k,v in newlink.items() if k.endswith(suffix));assert x==y;source_same[suffix]=x
 assert read(R/'config/LABS_EXTRACTION_LOCK.json')['sources']==read(N/'config/LABS_EXTRACTION_LOCK.json')['sources']
 a=pd.read_parquet(N/'data/admission_screening.parquet');b=a[a.base_eligible].set_index('hadm_id');h=pd.read_parquet(N/'data/admission_base.parquet').sort_values('row_id').reset_index(drop=True)
 assert len(h)==9605 and h.old4345_patient.all()
 cx=pd.read_parquet(N/'data/cxr_selected.parquet');ec=pd.read_parquet(N/'data/ecg_selected.parquet');la=pd.read_parquet(N/'data/labs_availability.parquet');ls=pd.read_parquet(N/'data/labs_selected.parquet')
 for kind,g,cols in [('cxr',cx,['cxr_path','archive_path','archive_member','cxr_time','cxr_view','cxr_dicom_id']),('ecg',ec,['ecg_path','local_record_path','ecg_time','ecg_study_id'])]:
  assert g.hadm_id.is_unique and set(g.hadm_id)<=set(h.hadm_id)
  lookup=h.set_index('hadm_id').loc[g.hadm_id]
  assert np.array_equal(lookup.subject_id.to_numpy(),g.subject_id.to_numpy())
  assert np.array_equal(lookup.row_id.to_numpy(),g.row_id.to_numpy())
  tm=pd.to_datetime(g[kind+'_time']);assert (tm.to_numpy()>=lookup.admittime.to_numpy()).all() and (tm.to_numpy()<=lookup.t0.to_numpy()).all()
  for col in cols:h[col]=h.hadm_id.map(g.set_index('hadm_id')[col])
  h[kind+'_available']=h.hadm_id.isin(g.hadm_id);h[kind+'_hours']=(pd.to_datetime(h[kind+'_time'])-h.admittime).dt.total_seconds()/3600
 assert not ls.duplicated(['hadm_id','itemid']).any()
 lk=h.set_index('hadm_id').loc[ls.hadm_id]
 assert np.array_equal(lk.subject_id.to_numpy(),ls.subject_id.to_numpy())
 assert (ls.charttime.to_numpy()>=lk.admittime.to_numpy()).all() and (ls.charttime.to_numpy()<=lk.t0.to_numpy()).all()
 assert ls.storetime.notna().all() and (ls.storetime.to_numpy()<=lk.t0.to_numpy()).all() and np.isfinite(ls.harmonized_value).all()
 # Verify selected earliest-per-feature against all already-qualified window events.
 win=pd.read_parquet(N/'data/labs_window_expanded.parquet')
 first=win[win.eligible].sort_values(['hadm_id','itemid','charttime','labevent_id'],kind='stable').drop_duplicates(['hadm_id','itemid'])
 cols=['hadm_id','itemid','labevent_id'];assert first[cols].reset_index(drop=True).equals(ls.sort_values(['hadm_id','itemid','charttime','labevent_id'],kind='stable')[cols].reset_index(drop=True))
 for col in ['observed_labs','first_selected_charttime','last_selected_charttime','first_selected_storetime','availability_reason']:h['labs_'+col]=h.hadm_id.map(la.set_index('hadm_id')[col])
 h['labs_count']=h.labs_observed_labs.astype(int);h['labs_available']=h.labs_count.gt(0)
 assert h.labs_count.equals(h.hadm_id.map(ls.groupby('hadm_id').itemid.nunique()).fillna(0).astype(int).rename('labs_count'))
 for dest,col,agg in [('lab_first_chart_hours','charttime','min'),('lab_last_chart_hours','charttime','max'),('lab_first_store_hours','storetime','min'),('lab_last_store_hours','storetime','max')]:
  tm=h.hadm_id.map(ls.groupby('hadm_id')[col].agg(agg));h[dest]=(pd.to_datetime(tm)-h.admittime).dt.total_seconds()/3600
 h['mask']=h[['cxr_available','ecg_available','labs_available']].astype(int).astype(str).agg(''.join,axis=1);h['eligible_inference']=h['mask'].ne('000')
 cov=pd.read_csv(N/'data/modality_record_coverage.csv')
 for col in cov:
  if col not in h:h[col]=h.hadm_id.map(cov.set_index('hadm_id')[col])
 h.to_parquet(N/'data/cohort_history.parquet',index=False)
 old=pd.read_parquet(R/'data/cohort_expanded.parquet')
 assert len(old)==98293 and set(h.hadm_id).isdisjoint(set(old.hadm_id)) and set(h.subject_id).isdisjoint(set(old.subject_id))
 for frame,origin in [(old,'reused_mounted_raw_recheck_v1_all98293'),(h,'newly_qualified_all9605_historical_patient_admissions')]:
  frame['s03_input_source']=origin;frame['source_row_id']=frame.row_id;frame['source_sample_id_hash']=frame.sample_id_hash
  frame['source_s02_role']=frame.hadm_id.map(a.set_index('hadm_id').role)
  frame['role']='s03_descriptive';frame['inference_performed']=False
 out=pd.concat([old,h],ignore_index=True).sort_values(['subject_id','hadm_id'],kind='stable').reset_index(drop=True)
 out['row_id']=np.arange(len(out));out['sample_id_hash']=[hashlib.sha256(('S03-24H-'+str(int(x))).encode()).hexdigest() for x in out.hadm_id]
 assert len(out)==107898 and out.hadm_id.is_unique and set(out.hadm_id)==set(b.index)
 chk=b.loc[out.hadm_id]
 identity=['subject_id','label','admittime','dischtime','deathtime','t0','age','gender','admission_type','old4345_patient','old4345_admission','base_eligible']
 for col in identity:pd.testing.assert_series_equal(out[col].reset_index(drop=True),chk[col].reset_index(drop=True),check_names=False)
 assert (out.t0==out.admittime+pd.Timedelta(hours=24)).all() and (out.dischtime>out.t0).all() and (out.deathtime.isna()|out.deathtime.gt(out.t0)).all()
 assert out.label.isin([0,1]).all() and out.calendar_coverage_known.all() and out.age.ge(18).all()
 assert out['mask'].equals(out[['cxr_available','ecg_available','labs_available']].astype(int).astype(str).agg(''.join,axis=1).rename('mask'))
 # Original 98,293 input attributes unchanged in copied rows (role/ID kept separately).
 o=pd.read_parquet(R/'data/cohort_expanded.parquet').sort_values('hadm_id').reset_index(drop=True)
 n=out[out.s03_input_source.eq('reused_mounted_raw_recheck_v1_all98293')].sort_values('hadm_id').reset_index(drop=True)
 fields=['mask','cxr_available','ecg_available','labs_available','labs_count','cxr_hours','ecg_hours','lab_first_chart_hours','lab_last_chart_hours','lab_first_store_hours','lab_last_store_hours','label','subject_id','hadm_id','t0','age','gender','cxr_view','admission_type']
 for col in fields:pd.testing.assert_series_equal(o[col],n[col],check_dtype=False)
 assert n.source_s02_role.equals(o.role.rename('source_s02_role'))
 # Descriptive flow uses only the existing protected-pool-filtered screening table.
 rawmeta=read(R/'inventory/MIMIC22_SOURCE_VERIFICATION.json')['identity_only_coverage']
 flow=[{'stage':'original_admission_source_identity_only_no_protected_outcomes_read','admissions':rawmeta['admissions_rows'],'patients':rawmeta['admissions_unique_subjects'],'deaths':np.nan}];part=a
 flow.append({'stage':'after_original_Symile_development_patient_exclusion','admissions':len(part),'patients':int(part.subject_id.nunique()),'deaths':int(part.label.sum())})
 for stage,cond in [('conservative_calendar_2011_2016',a.calendar_coverage_known),('adult_age_at_least18',a.age.ge(18)),('outcome_and_death_timestamp_known',a.label_known&a.death_timestamp_known),('alive_and_still_hospital_at24h',a.alive_at_t0&a.still_admitted_t0),('keep_all_otherwise_eligible_historical_patients',a.base_eligible)]:
  part=part[cond.loc[part.index]];flow.append({'stage':stage,'admissions':len(part),'patients':int(part.subject_id.nunique()),'deaths':int(part.label.sum())})
 assert set(part.hadm_id)==set(out.hadm_id)
 pd.DataFrame(flow).to_csv(N/'data/admission_flow.csv',index=False)
 reasons=a.base_reason.where(~a.base_eligible,'eligible_S03_including_historical_patients')
 q=a.assign(s03_first_reason=reasons).groupby('s03_first_reason').agg(admissions=('hadm_id','size'),patients=('subject_id','nunique'),deaths=('label','sum')).reset_index()
 q.to_csv(N/'data/admission_first_exclusions.csv',index=False)
 out.to_parquet(N/'data/cohort_s03.parquet',index=False)
 out.to_csv(N/'data/cohort_s03.csv',index=False,encoding='utf-8-sig')
 counts=[]
 for scope,f in [('all_s03',out),('reused98293',out[~out.old4345_patient]),('history9605',out[out.old4345_patient])]:
  for mask in ['000','001','010','100','011','101','110','111']:
   g=f[f['mask'].eq(mask)];counts.append({'scope':scope,'mask':mask,'admissions':len(g),'patients':int(g.subject_id.nunique()),'deaths':int(g.label.sum())})
 pd.DataFrame(counts).to_csv(N/'data/actual_mask_counts.csv',index=False)
 result={'status':'PASS','cohort':str(N/'data/cohort_s03.parquet'),'cohort_sha256':sha(N/'data/cohort_s03.parquet'),'admissions':len(out),'patients':int(out.subject_id.nunique()),'deaths':int(out.label.sum()),'allzero':int(out['mask'].eq('000').sum()),'nonempty':int(out['mask'].ne('000').sum()),'historical_admissions_reassessed':len(h),'reused_admissions':len(old),'historical_flags_and_demographic_identity_match_source':True,'original98293_inputs_and_roles_unchanged':True,'all107898_no_modality_presence_inclusion':True,'no_model_fits_or_inference':True,'internal251_access':False,'source_metadata_hash_equivalence':source_same,'sha_files':{x:sha(N/x) for x in ['data/cohort_history.parquet','data/cohort_s03.parquet','data/actual_mask_counts.csv','inventory/CXR_SELECTION_COMPLETE.json','inventory/ECG_SELECTION_COMPLETE.json','inventory/LABS_EXTRACTION_COMPLETE.json','config/S03_ASSET_SCOPE_LOCK.json']},'code_sha256':sha(__file__),'mask_counts':counts}
 dump(N/'inventory/S03_INPUT_COMPLETE.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
