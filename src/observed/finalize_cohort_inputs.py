"""Join completed modality qualification without dropping no-input admissions."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def main():
 out=R/'data/cohort_expanded.parquet';assert not out.exists()
 gates=['CXR_SELECTION_COMPLETE.json','ECG_SELECTION_COMPLETE.json','LABS_INDEPENDENT_ACCEPTANCE.json','ADMISSION_BASE_INDEPENDENT_REVIEW.json']
 for name in gates:
  receipt=json.loads((R/'inventory'/name).read_text(encoding='utf-8-sig'));assert receipt['status']=='PASS',(name,receipt['status'])
 c=pd.read_parquet(R/'data/admission_base.parquet').sort_values('row_id').reset_index(drop=True)
 assert np.array_equal(c.row_id,np.arange(len(c)))
 cx=pd.read_parquet(R/'data/cxr_selected.parquet');ec=pd.read_parquet(R/'data/ecg_selected.parquet');la=pd.read_parquet(R/'data/labs_availability.parquet')
 for name,g in [('cxr',cx),('ecg',ec)]:
  assert g.hadm_id.is_unique and set(g.hadm_id)<=set(c.hadm_id)
  assert np.array_equal(c.set_index('hadm_id').loc[g.hadm_id,'subject_id'].to_numpy(),g.subject_id.to_numpy())
  assert np.array_equal(c.set_index('hadm_id').loc[g.hadm_id,'row_id'].to_numpy(),g.row_id.to_numpy())
  tm=pd.to_datetime(g[name+'_time']);lookup=c.set_index('hadm_id').loc[g.hadm_id]
  assert (tm.to_numpy()>=lookup.admittime.to_numpy()).all() and (tm.to_numpy()<=lookup.t0.to_numpy()).all()
 for name,g,cols in [('cxr',cx,['cxr_path','archive_path','archive_member','cxr_time','cxr_view','cxr_dicom_id']),('ecg',ec,['ecg_path','local_record_path','ecg_time','ecg_study_id'])]:
  for col in cols:c[col]=c.hadm_id.map(g.set_index('hadm_id')[col])
  c[name+'_available']=c.hadm_id.isin(g.hadm_id)
  c[name+'_hours']=(pd.to_datetime(c[name+'_time'])-c.admittime).dt.total_seconds()/3600
  if name=='ecg' and 'normalized_row' in g:c['normalized_ecg_row']=c.hadm_id.map(g.set_index('hadm_id').normalized_row)
 for col in ['observed_labs','first_selected_charttime','last_selected_charttime','first_selected_storetime','availability_reason']:
  c['labs_'+col]=c.hadm_id.map(la.set_index('hadm_id')[col])
 c['labs_count']=c.labs_observed_labs.astype(int);c['labs_available']=c.labs_count.gt(0)
 labs=pd.read_parquet(R/'data/labs_selected.parquet',columns=['hadm_id','itemid','charttime','storetime'])
 for dest,col,agg in [('lab_first_chart_hours','charttime','min'),('lab_last_chart_hours','charttime','max'),('lab_first_store_hours','storetime','min'),('lab_last_store_hours','storetime','max')]:
  tm=c.hadm_id.map(labs.groupby('hadm_id')[col].agg(agg));c[dest]=(pd.to_datetime(tm)-c.admittime).dt.total_seconds()/3600
 c['mask']=c[['cxr_available','ecg_available','labs_available']].astype(int).astype(str).agg(''.join,axis=1)
 c['eligible_inference']=c['mask'].ne('000');c['label']=c.label.astype(int)
 coverage=pd.read_csv(R/'data/modality_record_coverage.csv')
 for col in coverage:
  if col not in c and col not in ['subject_id','row_id','role','sample_id_hash']:c[col]=c.hadm_id.map(coverage.set_index('hadm_id')[col])
 np.save(R/'data/availability_mask.npy',c[['cxr_available','ecg_available','labs_available']].to_numpy(bool),allow_pickle=False)
 c.to_parquet(out,index=False);c.to_csv(R/'data/cohort_expanded.csv',index=False,encoding='utf-8-sig')
 rows=[]
 for scope,part in [('all_new_eligible',c),('evaluation',c[c.role.eq('evaluation')]),('reserved_calibration',c[c.role.eq('reserved_calibration')])]:
  for mask in ['000','001','010','100','011','101','110','111']:
   g=part[part['mask'].eq(mask)];rows.append(dict(scope=scope,mask=mask,admissions=len(g),patients=g.subject_id.nunique(),deaths=int(g.label.sum())))
 pd.DataFrame(rows).to_csv(R/'data/actual_mask_counts.csv',index=False)
 files={str(p.relative_to(R)):sha(p) for p in [out,R/'data/cohort_expanded.csv',R/'data/actual_mask_counts.csv',R/'data/availability_mask.npy',R/'data/labs_features.npy',R/'data/cxr_selected.parquet',R/'data/ecg_selected.parquet',R/'data/labs_selected.parquet']}
 ecg_receipt=json.loads((R/'inventory/ECG_SELECTION_COMPLETE.json').read_text(encoding='utf-8-sig'));cache=Path(ecg_receipt['cache']['path']);cache_sha=sha(cache);assert cache_sha==ecg_receipt['cache']['sha256'];files[str(cache.relative_to(R))]=cache_sha
 for name in gates:files['inventory/'+name]=sha(R/'inventory'/name)
 lock=dict(status='FROZEN_BEFORE_FEATURE_ENCODING_AND_INFERENCE',files=files,code_sha256=sha(__file__),protocol_sha256=sha(R/'config/EXPANSION_PROTOCOL_LOCK.json'),base_lock_sha256=sha(R/'inventory/ADMISSION_BASE_LOCK.json'),rows=len(c),nonempty=int(c.eligible_inference.sum()),allzero=int((~c.eligible_inference).sum()),refits=0,internal251_access=False,mask_order=['cxr','ecg','labs'],summary=rows)
 with (R/'inventory/INPUT_COHORT_LOCK.json').open('x',encoding='utf-8') as f:json.dump(lock,f,ensure_ascii=False,indent=2)
 print(json.dumps(lock,ensure_ascii=False),flush=True)
if __name__=='__main__':main()

