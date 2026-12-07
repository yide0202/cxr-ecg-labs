from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np
E=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT']);B=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT']);W=Path(__file__).resolve().parent;OLD=B/'_work/time_alignment_20261026'
old=json.loads((OLD/'temporal_audit_summary.json').read_text(encoding='utf8'))
files={}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def record(p):
 p=Path(p);v={'path':str(p),'bytes':p.stat().st_size,'sha256_before':sha(p)}
 if p.is_relative_to(E):
  rel=str(p.relative_to(E))
  if rel in old['inputs']:
   v['same_as_20261026_audit']=v['sha256_before']==old['inputs'][rel]['sha256'];assert v['same_as_20261026_audit'],rel
 files[str(p)]=v;return p

a=pd.read_csv(record(OLD/'audit_time_rows.csv'));assert len(a)==9588
for c in ['admittime','dischtime','deathtime','original_prediction_anchor','comparison_anchor','candidate_labs_completion_time','cxr_recorded_time','ecg_recorded_time','labs_used_latest_storetime','labs_used_latest_charttime']:
 a[c]=pd.to_datetime(a[c])
main=pd.read_parquet(record(E/'02_cohort/g3_storetime/cohort_index_v1.parquet'));supp=pd.read_parquet(record(E/'supplementary_validation_cxr_early_v1/data/cohort.parquet'))
raw=next((E/'00_raw_readonly').glob('symile*/symile_mimic_data.csv'));m=pd.read_csv(record(raw),usecols=['hadm_id','subject_id','deathtime']);assert m.hadm_id.is_unique
main=main.merge(m[['hadm_id','deathtime']],on='hadm_id',validate='one_to_one');main['sample_id_hash']=[hashlib.sha256(('topic1.sample.v1|'+s).encode()).hexdigest() for s in main.sample_id]
frozen=pd.concat([main,supp],ignore_index=True);assert frozen.sample_id_hash.is_unique
z=a.merge(frozen[['sample_id_hash','subject_id','hadm_id','analysis_anchor','admittime','dischtime','deathtime','hospital_expire_flag','cxr_time','ecg_time']],on='sample_id_hash',validate='one_to_one',suffixes=('','_source'));assert len(z)==9588
for x,y in [('original_prediction_anchor','analysis_anchor'),('admittime','admittime_source'),('dischtime','dischtime_source'),('deathtime','deathtime_source'),('cxr_recorded_time','cxr_time'),('ecg_recorded_time','ecg_time')]:
 assert pd.to_datetime(z[x]).astype('datetime64[ns]').equals(pd.to_datetime(z[y]).astype('datetime64[ns]')),(x,y)
assert z.hospital_expire_flag.equals(z.hospital_expire_flag_source)
# Candidate chart times before storetime filtering, recovered from the original pre-G3 temporal list.
base=pd.read_parquet(record(E/'02_cohort/cohort_index_v1.parquet')).set_index('hadm_id')
raw_labs=pd.read_parquet(record(E/'02_cohort/labs_time_index.parquet'))
rawmax=raw_labs.groupby('hadm_id').charttime.max();assert pd.to_datetime(base.labs_completion_time).astype('datetime64[ns]').equals(pd.to_datetime(rawmax.reindex(base.index)).astype('datetime64[ns]').rename('labs_completion_time'))
base=base.loc[main.hadm_id].copy()
assert pd.to_datetime(base.analysis_anchor).astype('datetime64[ns]').reset_index(drop=True).equals(pd.to_datetime(main.analysis_anchor).astype('datetime64[ns]').reset_index(drop=True))
assert base[['cxr_time','ecg_time','labs_completion_time']].apply(pd.to_datetime).max(axis=1).equals(pd.to_datetime(base.analysis_anchor))
# Supplementary chart-based candidate time is computed before numeric/unit/storetime eligibility filtering.
x=pd.read_parquet(record(E/'supplementary_validation_cxr_early_v1/prepared/labs_window.parquet'))
first=x.sort_values(['hadm_id','itemid','charttime','labevent_id'],kind='stable').drop_duplicates(['hadm_id','itemid'])
cm=first.groupby('hadm_id').charttime.max()
assert pd.to_datetime(supp.hadm_id.map(cm)).astype('datetime64[ns]').equals(pd.to_datetime(supp.labs_completion_time).astype('datetime64[ns]'))
assert supp[['cxr_time','ecg_time','labs_completion_time']].apply(pd.to_datetime).max(axis=1).equals(pd.to_datetime(supp.analysis_anchor))
z['latest_candidate_lab_chart_time']=pd.to_datetime(z.hadm_id.map(pd.concat([base.labs_completion_time,cm]))) if False else pd.NaT
ix=z.cohort.eq('mainline');z.loc[ix,'latest_candidate_lab_chart_time']=pd.to_datetime(z.loc[ix,'hadm_id'].map(base.labs_completion_time));z.loc[~ix,'latest_candidate_lab_chart_time']=pd.to_datetime(z.loc[~ix,'hadm_id'].map(cm))
# Check all selected lab times and final selected identities against frozen records; do not reselect.
checks=[]
for rel,cohort in [('02_cohort/g3_storetime/labs_time_index.parquet','mainline'),('supplementary_validation_cxr_early_v1/data/labs_selected.parquet','supplementary')]:
 l=pd.read_parquet(record(E/rel));c=z[z.cohort.eq(cohort)];j=l.merge(c[['hadm_id','original_prediction_anchor']],on='hadm_id',validate='many_to_one')
 bad=(pd.to_datetime(j.charttime)>j.original_prediction_anchor)|(pd.to_datetime(j.storetime)>j.original_prediction_anchor)|j.storetime.isna()|~np.isfinite(j.harmonized_value)
 assert not bad.any();assert l.hadm_id.nunique()==len(c)
 checks.append({'cohort':cohort,'selected_values':len(l),'invalid_times_or_values':int(bad.sum()),'charttime_equals_anchor_values':int(pd.to_datetime(j.charttime).eq(j.original_prediction_anchor).sum()),'storetime_equals_anchor_values':int(pd.to_datetime(j.storetime).eq(j.original_prediction_anchor).sum())})
# Source definition and masks are unchanged relative to prior audit.
for rel in ['src/data/build_temporal_cohort.py','src/data/build_selection_log.py','src/data/repair_g3_labs.py','supplementary_validation_cxr_early_v1/prepare.py','supplementary_validation_cxr_early_v1/infer.py','src/data/mask_generator.py','supplementary_validation_cxr_early_v1/data/masks.npz','04_masks/mask_manifest_v1.json','04_masks/test_masks_7comb.npz']:
 record(E/rel)
for split in ['train','validation','test']:
 cache=pd.read_parquet(record(E/f'mainline_retrain_v2/03_processed/{split}/cohort.parquet'))
 q=frozen.set_index('sample_id_hash').loc[cache.sample_id_hash]
 for c in ['hadm_id','subject_id','analysis_anchor','hospital_expire_flag']:
  assert q[c].reset_index(drop=True).equals(cache[c].reset_index(drop=True))
z['anchor_after_admission_h']=(z.original_prediction_anchor-z.admittime).dt.total_seconds()/3600
z['anchor_to_discharge_h']=(z.dischtime-z.original_prediction_anchor).dt.total_seconds()/3600
z['anchor_to_recorded_death_h']=(z.deathtime-z.original_prediction_anchor).dt.total_seconds()/3600
z['anchor_to_outcome_h']=z.anchor_to_discharge_h.where(z.hospital_expire_flag.eq(0),z.anchor_to_recorded_death_h)
z['anchor_window']=np.select([z.anchor_after_admission_h.between(0,24,inclusive='both'),z.anchor_after_admission_h.gt(24)&z.anchor_after_admission_h.le(72)],['[0,24]','(24,72]'],default='outside')
summary=[]
def stats(s):
 v=s.dropna();q=v.quantile([.25,.5,.75],interpolation='linear');return {'n':len(v),'missing':int(s.isna().sum()),'q1':float(q.loc[.25]),'median':float(q.loc[.5]),'q3':float(q.loc[.75]),'min':float(v.min()),'max':float(v.max())}
for split in ['train','validation','test','supplementary_validation']:
 g=z[z.split.eq(split)];death=g[g.hospital_expire_flag.eq(1)];surv=g[g.hospital_expire_flag.eq(0)]
 summary.append({'split':split,'admissions':len(g),'patients':g.subject_id.nunique(),'death_labels':int(g.hospital_expire_flag.sum()),'survivors':len(surv),'anchor_h':stats(g.anchor_after_admission_h),'anchor_0_24_inclusive_n':int(g.anchor_window.eq('[0,24]').sum()),'anchor_gt24_le72_n':int(g.anchor_window.eq('(24,72]').sum()),'anchor_exact24_n':int(g.anchor_after_admission_h.eq(24).sum()),'out_of_window_n':int(g.anchor_window.eq('outside').sum()),'death_remaining_h':stats(death.anchor_to_recorded_death_h),'survivor_discharge_remaining_h':stats(surv.anchor_to_discharge_h),'all_outcome_remaining_h':stats(g.anchor_to_outcome_h),'all_discharge_remaining_h':stats(g.anchor_to_discharge_h)})
assert sum(v['death_remaining_h']['missing'] for v in summary)==1
assert z[z.hospital_expire_flag.eq(1)&z.deathtime.isna()].split.eq('train').all()
assert z.anchor_to_discharge_h.gt(0).all();assert z.anchor_to_recorded_death_h.dropna().gt(0).all()
cols=['audit_admission_id','sample_id_hash','subject_id','hadm_id','cohort','split','admittime','cxr_recorded_time','ecg_recorded_time','latest_candidate_lab_chart_time','labs_used_latest_charttime','labs_used_latest_storetime','original_prediction_anchor','comparison_anchor','anchor_after_artificial_mask','anchor_changed_by_artificial_mask','dischtime','deathtime','hospital_expire_flag','anchor_after_admission_h','anchor_window','anchor_to_discharge_h','anchor_to_recorded_death_h','anchor_to_outcome_h','death_order_unverified']
z[cols].to_csv(W/'temporal_rows_9588.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d %H:%M:%S')
z[z.death_order_unverified][cols].to_csv(W/'recorded_death_time_missing.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d %H:%M:%S')
rows=[]
for v in summary:
 row={'cohort':v['split'],'admissions':v['admissions'],'patients':int(v['patients']),'deaths':v['death_labels'],'survivors':v['survivors'],'anchor_0_24_n':v['anchor_0_24_inclusive_n'],'anchor_gt24_le72_n':v['anchor_gt24_le72_n'],'anchor_exact24_n':v['anchor_exact24_n']}
 for name in ['anchor_h','death_remaining_h','survivor_discharge_remaining_h','all_outcome_remaining_h','all_discharge_remaining_h']:
  for k,val in v[name].items():row[name+'_'+k]=val
 rows.append(row)
pd.DataFrame(rows).to_csv(W/'cohort_time_summary.csv',index=False,encoding='utf-8-sig')
for v in files.values():v['sha256_after']=sha(Path(v['path']));assert v['sha256_after']==v['sha256_before']
res={'scope':'Read-only reuse of fixed final cohorts and Table A13 audit; no training, cohort reconstruction or anchor changes. New descriptive summaries of existing rows only.','units':'admission-level; unique patient counts separately; all intervals in hours, pandas linear quartiles; [0,24] and (24,72] are disjoint.','cohorts':summary,'checks':checks,'sources':list(files.values()),'limitations':['CXR/ECG acquisition timestamps are proxies; separate clinical release times unrecorded.','Storetime is recorded storage time, not independently verified clinical report release.','One death-labelled training admission lacks deathtime; excluded only from recorded-death interval summary, not from cohort.','No matched-window validation added.','Stored whole-second convention retained; subsecond differences not pursued per user instruction.'],'candidate_anchor_code':'prepare.py 156–167 and build_temporal_cohort.py 288–314; mainline repair_g3_labs.py 130–143 retains original anchor, final labs_completion_time field is overwritten to retained charttime; recovered original candidate field from pre-G3 frozen cohort.'}
(W/'temporal_recheck.json').write_text(json.dumps(res,ensure_ascii=False,indent=2,default=lambda o:int(o)if isinstance(o,np.integer)else str(o)),encoding='utf8')
print(pd.DataFrame(rows)[['cohort','admissions','anchor_h_median','anchor_h_q1','anchor_h_q3','anchor_0_24_n','anchor_gt24_le72_n','anchor_exact24_n','death_remaining_h_n','death_remaining_h_missing','death_remaining_h_median','death_remaining_h_q1','death_remaining_h_q3','survivor_discharge_remaining_h_n','survivor_discharge_remaining_h_median','survivor_discharge_remaining_h_q1','survivor_discharge_remaining_h_q3']].to_string(index=False))

