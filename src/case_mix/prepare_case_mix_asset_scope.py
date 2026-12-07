"""Locked descriptive S03 extension: reuse existing 98,293; qualify all 9,605 historical-patient admissions."""
from pathlib import Path
import json,hashlib,shutil
import pandas as pd,numpy as np
N=Path(__file__).resolve().parents[1];R=N.parent/'mounted_raw_recheck_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,o):
 with p.open('x',encoding='utf8') as f:json.dump(o,f,indent=2,ensure_ascii=False,default=str)
lock=json.loads((R/'inventory/ADMISSION_BASE_LOCK.json').read_text(encoding='utf8'))
for name in ['admission_screening.parquet','admission_base.parquet']:
 assert sha(R/'data'/name)==lock['files'][name]
cohort_lock=json.loads((R/'inventory/INPUT_COHORT_LOCK.json').read_text(encoding='utf8'))
assert sha(R/'data/cohort_expanded.parquet')==cohort_lock['files'][str(Path('data')/'cohort_expanded.parquet')]
a=pd.read_parquet(R/'data/admission_screening.parquet')
b=a[a.base_eligible].copy().sort_values(['subject_id','hadm_id'],kind='stable').reset_index(drop=True)
h=b[b.old4345_patient].copy().reset_index(drop=True)
assert len(b)==107898 and len(h)==9605 and len(b)-len(h)==98293
old=pd.read_parquet(R/'data/cohort_expanded.parquet')
assert set(old.hadm_id)==set(b[~b.old4345_patient].hadm_id)
assert set(old.subject_id).isdisjoint(set(h.subject_id))
assert (h.t0==h.admittime+pd.Timedelta(hours=24)).all()
assert (h.dischtime>h.t0).all() and (h.deathtime.isna()|h.deathtime.gt(h.t0)).all()
h['role']='s03_descriptive_history';h['row_id']=np.arange(len(h))
h['sample_id_hash']=[hashlib.sha256(('S03-24H-'+str(int(x))).encode()).hexdigest() for x in h.hadm_id]
for name,frame in [('admission_base.parquet',h),('admission_screening.parquet',a)]:
 assert not (N/'data'/name).exists();frame.to_parquet(N/'data'/name,index=False)
# Source aliases are byte copies for existing scripts, not a changed database.
for name in ['admissions.csv.gz','patients.csv.gz']:
 assert not (N/'data'/name).exists();shutil.copyfile(R/'data'/name,N/'data'/name);assert sha(R/'data'/name)==sha(N/'data'/name)
source_names=['raw_preprocess_bridge.py','link_qualified_inputs.py','prepare_labs_expanded.py','prepare_raw_ecg_candidates.py','prepare_ecg_prefetch.py']
snapshot=N/'code/source_snapshot';snapshot.mkdir(exist_ok=True)
for name in source_names:
 assert not (snapshot/name).exists();shutil.copyfile(R/'code'/name,snapshot/name)
shutil.copyfile(R/'code/raw_preprocess_bridge.py',N/'code/raw_preprocess_bridge.py')
s=(R/'code/link_qualified_inputs.py').read_text(encoding='utf8')
s=s.replace("CXR=Path(r'F:\\mimic-cxr-jpg_2.0.0/mimic-cxr-2.0.0-metadata.csv.gz')", "CXR=Path(r'E:\\new topic1\\00_raw_readonly\\mimic-cxr-2.0.0-metadata.csv.gz')")
s=s.replace('98293','9605').replace('config/EXPANSION_PROTOCOL_LOCK.json','config/S03_ASSET_SCOPE_LOCK.json')
(N/'code/link_s03_history.py').write_text(s,encoding='utf8')
s=(R/'code/prepare_labs_expanded.py').read_text(encoding='utf8').replace('config/EXPANSION_PROTOCOL_LOCK.json','config/S03_ASSET_SCOPE_LOCK.json')
(N/'code/prepare_labs_s03_history.py').write_text(s,encoding='utf8')
plan={'status':'LOCKED_BEFORE_HISTORICAL_MODALITY_ASSESSMENT','scope':'S03 descriptive only; original S02/S07/S05 are read only','only_changed_inclusion':'keep prior evaluation patients; every otherwise base_eligible admission retained','expected_total_admissions':len(b),'historical_admissions':len(h),'historical_patients':int(h.subject_id.nunique()),'history_exact_original4345_admissions':int(h.old4345_admission.sum()),'history_other_admissions':int((~h.old4345_admission).sum()),'reuse_new_base_rows':len(old),'no_modality_selection_at_inclusion':True,'time_rules':'original fixed24, still hospital and alive, same 2011-2016 conservative years, adult, knownoutcome','modality_rules':'unchanged original source functions; all admission ambiguity; CXR earliest qualified AP/PA decode; ECG earliest finite/nozero lead;Labs unit+finite+storetime<=t0 first eligible value','new_fitting_or_model_inference':False,'internal251_files_accessed':False,'source_files':{str(R/'code'/x):sha(R/'code'/x) for x in source_names},'original_input_lock':{'path':str(R/'inventory/INPUT_COHORT_LOCK.json'),'sha256':sha(R/'inventory/INPUT_COHORT_LOCK.json')},'adapted_code':{str(N/'code'/x):sha(N/'code'/x) for x in ['prepare_s03_asset_scope.py','raw_preprocess_bridge.py','link_s03_history.py','prepare_labs_s03_history.py']},'metadata_source':str(Path(r'E:\new topic1\00_raw_readonly\mimic-cxr-2.0.0-metadata.csv.gz')),'source_drive_access_at_setup':{x:Path(x).exists() for x in [r'F:\mimic-cxr-jpg_2.0.0',r'G:\files_P13-P19',r'F:\mimic-iv-ecg-1.0.tar.gz',r'E:\new topic1\00_raw_readonly\mimic-iv-ecg-1.0.tar.gz']}}
dump(N/'config/S03_ASSET_SCOPE_LOCK.json',plan)
dump(N/'inventory/ADMISSION_BASE_LOCK.json',{'status':'ADMISSION_BASE_LOCKED','files':{x:sha(N/'data'/x) for x in ['admission_base.parquet','admission_screening.parquet']},'original_base_source':str(R/'data/admission_screening.parquet'),'original_sha256':sha(R/'data/admission_screening.parquet'),'plan_sha256':sha(N/'config/S03_ASSET_SCOPE_LOCK.json')})
print(json.dumps(plan,ensure_ascii=False),flush=True)
