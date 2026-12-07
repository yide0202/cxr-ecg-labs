from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
B=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT']); S=B/'supplementary_validation_cxr_early_v1'; I=B/'01_inventory/external_validation'; W=Path(__file__).resolve().parent
paths={
 'final_cohort':S/'data/cohort.parquet',
 'candidate_list':I/'all_admission_inventory_20260916/candidates_all_0_24.csv',
 'demographics':I/'protocol_shift_early_0_24/metadata_complete_upper_bound.csv',
 'demographics_script':I/'external_validation_feasibility.py',
 'exclusions':S/'prepared/cohort_exclusions.csv',
 'ecg_selected':S/'prepared/ecg_selected.csv',
 'labs_window':S/'prepared/labs_window.parquet',
 'labs_selected':S/'data/labs_selected.parquet',
 'labs_raw':S/'data/labs_raw.npy',
 'labs_model':S/'data/labs.npy',
 'labs_feature_summary':S/'data/labs_feature_summary.csv',
 'lab_dictionary':B/'03_processed/labs/v2_storetime/labs_feature_dictionary.csv',
 'lab_clipping':B/'03_processed/labs/v2_storetime/labs_clipping.json',
 'prepare_script':S/'prepare.py',
 'availability_script':B/'src/data/repair_g3_labs.py',
 'data_lock':S/'DATA_LOCK.json'
}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
source_before={k:{'path':str(p),'sha256':sha(p),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}for k,p in paths.items()}
c=pd.read_csv(paths['candidate_list']);f=pd.read_parquet(paths['final_cohort']);demo=pd.read_csv(paths['demographics']);excluded=pd.read_csv(paths['exclusions'])
assert len(c)==4345 and c.hadm_id.is_unique and len(f)==3503 and f.hadm_id.is_unique
assert set(c.hadm_id)-set(f.hadm_id)==set(excluded.hadm_id) and excluded.hadm_id.nunique()==842
assert demo.hadm_id.is_unique
# Match original saved demographic records on both admission and patient, with admission-time witness.
demo=demo[['subject_id','hadm_id','admittime','gender','anchor_age','anchor_year']].rename(columns={'admittime':'demographic_admittime'})
c=c.merge(demo,on=['subject_id','hadm_id'],how='left',validate='one_to_one')
assert c[['gender','anchor_age','anchor_year']].notna().all().all()
assert pd.to_datetime(c.admittime).equals(pd.to_datetime(c.demographic_admittime))
assert set(c.gender)=={'F','M'}
c['age_deidentified_years']=c.anchor_age+pd.to_datetime(c.admittime).dt.year-c.anchor_year
# Existing admission assignment remains fixed: this derivation never reassigns inclusion.
c['included']=c.hadm_id.isin(f.hadm_id)
x=pd.read_parquet(paths['labs_window']);e=pd.read_csv(paths['ecg_selected']);selected=pd.read_parquet(paths['labs_selected'])
assert e.hadm_id.is_unique and not x.duplicated(['hadm_id','labevent_id']).any()
# Pure expression from original prepare.freeze: saved selected ECG; earliest charttime per lab item; max with saved CXR.
first=x.sort_values(['hadm_id','itemid','charttime','labevent_id'],kind='stable').drop_duplicates(['hadm_id','itemid'])
completion=first.groupby('hadm_id').charttime.max()
c['selected_ecg_time']=pd.to_datetime(c.hadm_id.map(e.set_index('hadm_id').ecg_time))
c['labs_completion_for_anchor']=pd.to_datetime(c.hadm_id.map(completion))
c['cxr_time_for_anchor']=pd.to_datetime(c.cxr_time)
c['derived_eligibility_anchor']=c[['selected_ecg_time','labs_completion_for_anchor','cxr_time_for_anchor']].max(axis=1)
c['eligibility_anchor_hours']=(c.derived_eligibility_anchor-pd.to_datetime(c.admittime)).dt.total_seconds()/3600
aligned=c.set_index('hadm_id').loc[f.hadm_id]
assert np.array_equal(aligned.derived_eligibility_anchor.to_numpy(),f.analysis_anchor.to_numpy())
assert np.array_equal(aligned.eligibility_anchor_hours.to_numpy(),f.anchor_hours.to_numpy())
# G3 availability at this original screening anchor, not imputed features; one observed value per fixed itemid.
l=x.merge(c[['hadm_id','derived_eligibility_anchor']],on='hadm_id',validate='many_to_one')
valid=np.isfinite(l.harmonized_value)&l.hours_from_admit.between(0,24)&l.charttime.le(l.derived_eligibility_anchor)&l.storetime.notna()&l.storetime.le(l.derived_eligibility_anchor)
observed=l.loc[valid].sort_values(['hadm_id','itemid','charttime','labevent_id'],kind='stable').drop_duplicates(['hadm_id','itemid'])
c['observed_labs_count']=c.hadm_id.map(observed.groupby('hadm_id').itemid.nunique()).fillna(0).astype(int)
ids=json.loads(paths['lab_clipping'].read_text(encoding='utf-8'))['feature_itemids'];assert len(ids)==50 and set(observed.itemid)<=set(ids)
raw=np.load(paths['labs_raw']);model=np.load(paths['labs_model'])
rawcount=np.isfinite(raw).sum(1)
assert raw.shape==(3503,50) and model.shape==(3503,100)
assert np.array_equal(rawcount,c.set_index('hadm_id').loc[f.hadm_id].observed_labs_count.to_numpy())
assert np.array_equal(np.isfinite(raw),model[:,50:].astype(bool)) and set(np.unique(model[:,50:]))<=set([0,1])
obs_f=observed[observed.hadm_id.isin(f.hadm_id)]
assert set(obs_f.labevent_id)==set(selected.labevent_id) and len(obs_f)==len(selected)==80546
assert set(c.loc[c.observed_labs_count.eq(0),'hadm_id'])==set(excluded.loc[excluded.reason.eq('no_lab_available_at_fixed_anchor'),'hadm_id'])
assert set(c.loc[c.selected_ecg_time.isna(),'hadm_id'])==set(excluded.loc[excluded.reason.eq('no_usable_ecg'),'hadm_id'])
assert c.derived_eligibility_anchor.notna().all()
# Readable admission-level descriptive summaries. Percentages include the entire fixed group denominator.
def continuous(v):
 v=pd.to_numeric(v,errors='coerce');q=v.dropna().quantile([.25,.5,.75],interpolation='linear')
 return {'n_total':len(v),'n_observed':int(v.notna().sum()),'missing':int(v.isna().sum()),'q1':float(q.loc[.25]),'median':float(q.loc[.5]),'q3':float(q.loc[.75]),'min':float(v.min()),'max':float(v.max())}
def categorical(v):
 return {'n_total':len(v),'missing':int(v.isna().sum()),'categories':{str(k):{'n':int(n),'percent_total_admissions':float(n/len(v)*100)}for k,n in v.value_counts().sort_index().items()}}
summary={}
for name,g in [('candidate',c),('supplementary',c[c.included]),('excluded',c[~c.included])]:
 summary[name]={'admissions':len(g),'patients':int(g.subject_id.nunique()),'deaths':int(g.hospital_expire_flag.sum()),'mortality_percent':float(g.hospital_expire_flag.mean()*100),
  'age_deidentified_years':continuous(g.age_deidentified_years),'gender':categorical(g.gender),'admission_type':{'n_total':len(g),'missing':len(g),'status':'not present in available supplementary manifests'},'cxr_view':categorical(g.cxr_view),
  'observed_labs_count_of_50':continuous(g.observed_labs_count),'eligibility_anchor_hours':continuous(g.eligibility_anchor_hours),'cxr_hours':continuous(g.cxr_time_hours)}
# Counts per analyte provided as audit detail, all fixed 50 dictionary items including zero observed.
dictionary=pd.read_csv(paths['lab_dictionary']);per_item=[]
for name,g in [('candidate',c),('supplementary',c[c.included]),('excluded',c[~c.included])]:
 counts=observed[observed.hadm_id.isin(g.hadm_id)].groupby('itemid').size()
 for item in ids:
  n=int(counts.get(item,0));per_item.append({'cohort':name,'itemid':item,'observed_admissions':n,'missing_admissions':len(g)-n,'denominator_admissions':len(g),'observed_percent':100*n/len(g)})
per_item=pd.DataFrame(per_item).merge(dictionary,on='itemid',how='left',validate='many_to_one')
fs=pd.read_csv(paths['labs_feature_summary']);suppcounts=per_item[per_item.cohort.eq('supplementary')].set_index('itemid').observed_admissions
assert np.array_equal(fs.observed.to_numpy(),fs.itemid.map(suppcounts).to_numpy())
overlap=len(set(c.loc[c.included,'subject_id'])&set(c.loc[~c.included,'subject_id']))
reasons=excluded.groupby('reason').hadm_id.nunique().to_dict();both=len(set(excluded.loc[excluded.reason.eq('no_lab_available_at_fixed_anchor'),'hadm_id'])&set(excluded.loc[excluded.reason.eq('no_usable_ecg'),'hadm_id']))
assert overlap==73 and both==4
source_after={k:sha(p)for k,p in paths.items()};assert all(source_after[k]==v['sha256']for k,v in source_before.items())
result={'status':'PASS','unit':'Admission except explicitly labelled unique-patient counts','summary_method':'Continuous median [Q1,Q3], pandas linear quantiles; categorical n and percent of all admissions; explicit missing counts','sources':source_before,'sources_unchanged_after':True,'summary':summary,
 'exclusion_reasons_may_overlap':reasons,'reason_overlap_admissions':both,'included_excluded_shared_patients':overlap,
 'checks':{'fixed_candidate_minus_final_equals_original_exclusion_ids':True,'demographic_join_both_hadm_subject_and_admittime':True,'final_3503_derived_anchor_exact':True,'final_3503_lab_count_matches_raw_indicators_and_selected':True,'all_50_final_analyte_counts_match_existing_summary':True,'zero_labs_matches_838_saved_exclusions':True,'no_ecg_matches_8_saved_exclusions':True,'no_new_cohort_or_predictions':True},
 'definitions':{'age':'anchor_age + admission calendar year - anchor_year; deidentified MIMIC age, same formula checked in development source','labs':'Count of 50 fixed analytes with finite harmonized value, charttime 0–24h and charttime/storetime <= original screening anchor; zero is observed lack of eligible labs, not missing count field','anchor':'For included, exact original frozen prediction anchor; for excluded, reconstructed original screening eligibility anchor from saved selected ECG, CXR and per-analyte first-charttime completion; no prediction made for excluded','sex':'gender field in original demographic extract; F/M recorded values','admission_type':'Not saved for supplementary/excluded; all unavailable, not estimated'},
 'limitations':['Excluded and included share 73 patients across different admissions; groups are not patient-independent.','Excluded eligibility anchor is a screening timestamp, not a generated model prediction.','No admission_type recorded in authorized supplementary manifests.','Deidentified MIMIC age reflects original age deidentification, not exact age above 89.']}
(W/'supplementary_stats.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');per_item.to_csv(W/'supplementary_per_analyte_counts.csv',index=False,encoding='utf-8-sig')
print(json.dumps({'status':result['status'],'summary':summary,'overlap_patients':overlap,'exclusion_reasons':reasons,'reason_overlap':both},ensure_ascii=False,indent=2))
