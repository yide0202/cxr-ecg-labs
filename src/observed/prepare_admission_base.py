"""Pre-registered admission-first source cohort; no model/metric access."""
from pathlib import Path
import csv,gzip,hashlib,json,sys
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];OLD=R.parent;B=Path(r'E:\new topic1')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()
def dump(p,x):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,default=str,allow_nan=False)
def counts(d):return {'admissions':len(d),'patients':int(d.subject_id.nunique()),'deaths':int(d.label.sum())}
def main():
 plan=json.loads((R/'config/EXPANSION_PROTOCOL_LOCK.json').read_text(encoding='utf-8-sig'))
 assert plan['code_sha256']==sha(__file__)
 sympath=B/'00_raw_readonly/symile-mimic-a-multimodal-clinical-dataset-of-chest-x-rays-electrocardiograms-and-blood-labs-from-mimic-iv-1.0.0/symile_mimic_data.csv'
 sym=pd.read_csv(sympath,usecols=['subject_id','hadm_id'])
 protected=set(sym.subject_id.astype(int));assert len(protected)==9573
 old=pd.read_parquet(OLD/'s04_s02_s03/data/cohort_4345.parquet',columns=['subject_id','hadm_id'])
 historical=set(old.subject_id.astype(int));assert len(old)==4345 and len(historical)==4055
 # Interpret outcome only AFTER subject-level protected-pool exclusion.
 rows=[];nraw=0;nprotected=0
 cols=['subject_id','hadm_id','admittime','dischtime','deathtime','hospital_expire_flag','admission_type','admission_location']
 with gzip.open(R/'data/admissions.csv.gz','rt',encoding='utf-8',newline='') as f:
  for row in csv.DictReader(f):
   nraw+=1
   if int(row['subject_id']) in protected:nprotected+=1;continue
   rows.append({k:row[k] for k in cols})
 a=pd.DataFrame(rows);del rows
 for k in ['subject_id','hadm_id','hospital_expire_flag']:a[k]=pd.to_numeric(a[k],errors='coerce')
 assert a.hadm_id.is_unique and a.subject_id.notna().all()
 a['label']=a.hospital_expire_flag
 for k in ['admittime','dischtime','deathtime']:a[k]=pd.to_datetime(a[k],errors='coerce')
 pat=pd.read_csv(R/'data/patients.csv.gz',usecols=['subject_id','gender','anchor_age','anchor_year','anchor_year_group'])
 a=a.merge(pat,on='subject_id',how='left',validate='many_to_one')
 a['t0']=a.admittime+pd.Timedelta(hours=24)
 yearbounds=a.anchor_year_group.str.extract(r'(\d{4})\s*-\s*(\d{4})').astype(float)
 delta=a.admittime.dt.year-a.anchor_year
 a['calendar_year_lo']=yearbounds[0]+delta;a['calendar_year_hi']=yearbounds[1]+delta
 a['calendar_coverage_known']=a.calendar_year_lo.ge(2011)&a.calendar_year_hi.le(2016)
 a['age']=a.anchor_age+delta;a['age_topcoded']=a.anchor_age.eq(91)
 a['old4345_patient']=a.subject_id.isin(historical);a['old4345_admission']=a.hadm_id.isin(set(old.hadm_id))
 a['label_known']=a.label.isin([0,1])
 a['death_timestamp_known']=a.label.ne(1)|a.deathtime.notna()
 a['alive_at_t0']=a.deathtime.isna()|a.deathtime.gt(a.t0)
 a['still_admitted_t0']=a.dischtime.gt(a.t0)
 a['base_eligible']=a.calendar_coverage_known&a.age.ge(18)&a.label_known&a.death_timestamp_known&a.alive_at_t0&a.still_admitted_t0&a.admittime.notna()
 a['base_reason']=np.select([~a.calendar_coverage_known,~a.age.ge(18),~a.label_known,~a.death_timestamp_known,~a.alive_at_t0,~a.still_admitted_t0,a.old4345_patient],['calendar_coverage_outside_or_uncertain','age_below18_or_unknown','outcome_unknown','death_timestamp_missing','death_at_or_before_t0','discharge_at_or_before_t0','previous_evaluation_patient'],default='new_eligible')
 a['new_eligible']=a.base_eligible&~a.old4345_patient
 eligible=a[a.new_eligible].copy().sort_values(['subject_id','hadm_id'],kind='stable').reset_index(drop=True)
 subjects=sorted(eligible.subject_id.astype(int).unique(),key=lambda s:hashlib.sha256((plan['patient_partition_salt']+':'+str(s)).encode()).hexdigest())
 nc=int(np.floor(len(subjects)*.2));cal=set(subjects[:nc])
 eligible['role']=np.where(eligible.subject_id.isin(cal),'reserved_calibration','evaluation')
 eligible['row_id']=np.arange(len(eligible));eligible['sample_id_hash']=[hashlib.sha256(('S02-24H-'+str(int(h))).encode()).hexdigest() for h in eligible.hadm_id]
 assert not set(eligible.subject_id)&protected and not set(eligible.subject_id)&historical
 assert not set(eligible[eligible.role.eq('evaluation')].subject_id)&set(eligible[eligible.role.eq('reserved_calibration')].subject_id)
 a['role']=a.hadm_id.map(eligible.set_index('hadm_id').role).fillna('not_in_new_cohort')
 a.to_parquet(R/'data/admission_screening.parquet',index=False)
 eligible.to_parquet(R/'data/admission_base.parquet',index=False)
 eligible[['subject_id','hadm_id','role','row_id','sample_id_hash']].to_csv(R/'data/patient_partition.csv',index=False)
 flow=[];part=a
 flow.append(dict(stage='after_all_Symile_patient_exclusion',**counts(part)))
 for stage,condition in [('documented_conservative_calendar_2011_2016',a.calendar_coverage_known),('adult',a.age.ge(18)),('outcome_and_death_time_known',a.label_known&a.death_timestamp_known),('alive_and_still_admitted_at24h',a.alive_at_t0&a.still_admitted_t0),('prior_evaluation_patients_excluded',~a.old4345_patient)]:
  part=part[condition.loc[part.index]];flow.append(dict(stage=stage,**counts(part)))
 pd.DataFrame(flow).to_csv(R/'data/admission_flow.csv',index=False)
 audit={'status':'ADMISSION_BASE_LOCKED','original_admissions':nraw,'protected_patient_admissions_excluded_before_outcome_interpretation':nprotected,'protected_unique_patients':len(protected),'previous_evaluation_unique_patients':len(historical),'base_eligible_including_history':counts(a[a.base_eligible]),'historical_overlap':counts(a[a.base_eligible&a.old4345_patient]),'new_base':counts(eligible),'roles':{r:counts(g) for r,g in eligible.groupby('role')},'source_patients_metadata_semantics':'age uses anchor_age + shifted admission year - anchor_year; age>89 topcoded; calendar range must lie entirely2011-2016','CXR_collection_scope':'ED-selected patient source; absent records do not prove hospital did not perform examination','no_modality_presence_filter':True,'no_model_inference_or_metric_access':True,'internal251_artifacts_read':False,'files':{n:sha(R/'data'/n) for n in ['admission_screening.parquet','admission_base.parquet','patient_partition.csv','admission_flow.csv']},'source_identity_files':{str(sympath):sha(sympath)},'protocol_sha256':sha(R/'config/EXPANSION_PROTOCOL_LOCK.json')}
 dump(R/'inventory/ADMISSION_BASE_LOCK.json',audit)
 print(json.dumps(audit,ensure_ascii=False,default=str),flush=True)
if __name__=='__main__':main()
