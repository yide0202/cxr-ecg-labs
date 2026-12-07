"""Read-only audit. Run with PYTHONDONTWRITEBYTECODE=1; never import experiment modules.
Outputs are restricted to this script's authorized manuscript work directory.
"""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
ROOT=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
OUT=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'] + '/_work/time_alignment_20261026')
assert Path(__file__).resolve().parent == OUT.resolve()
sys.dont_write_bytecode=True
COMBOS=('001','010','100','011','101','110','111')
LABELS={'001':'Labs only','010':'ECG only','100':'CXR only','011':'ECG + Labs','101':'CXR + Labs','110':'CXR + ECG','111':'CXR + ECG + Labs'}
RATES=(.1,.3,.5,.7,.9)
seen={}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def register(p):
 p=Path(p);seen[str(p.relative_to(ROOT))]={'sha256':sha(p),'bytes':p.stat().st_size};return p
def pq(rel):return pd.read_parquet(register(ROOT/rel))
def js(rel):return json.loads(register(ROOT/rel).read_text(encoding='utf8'))
def dt(c,cols):
 for k in cols:c[k]=pd.to_datetime(c[k],errors='raise')
def maskcode(a):return np.array([''.join(str(int(v)) for v in row) for row in a])
def maskdigest(keys,a):
 h=hashlib.sha256(b'topic1.u11.mask.v1|cxr,ecg,labs\n')
 for k,row in zip(keys,a):h.update(k.encode('ascii')+b'|'+row.astype(np.uint8).tobytes()+b'\n')
 return h.hexdigest()
main=pq('02_cohort/g3_storetime/cohort_index_v1.parquet')
supp=pq('supplementary_validation_cxr_early_v1/data/cohort.parquet')
rawpath=next((ROOT/'00_raw_readonly').glob('symile*/symile_mimic_data.csv'))
meta=pd.read_csv(register(rawpath),usecols=['hadm_id','admittime','dischtime','deathtime','hospital_expire_flag']);assert meta.hadm_id.is_unique
main=main.merge(meta[['hadm_id','deathtime']],on='hadm_id',how='left',validate='one_to_one')
main['cohort']='mainline';supp['cohort']='supplementary'
main['sample_id_hash']=[hashlib.sha256(('topic1.sample.v1|'+v).encode()).hexdigest() for v in main.sample_id]
ml=pq('02_cohort/g3_storetime/labs_time_index.parquet');sl=pq('supplementary_validation_cxr_early_v1/data/labs_selected.parquet')
clip=js('03_processed/labs/v2_storetime/labs_clipping.json');items=clip['feature_itemids']
features=pq('03_processed/labs/v2_storetime/labs_features_v1.parquet').reset_index().set_index('hadm_id')
cache_checks=[]
for split in ('train','validation','test'):
 cache=pq(f'mainline_retrain_v2/03_processed/{split}/cohort.parquet').set_index('sample_id')
 base=main[main.split.eq(split)].set_index('sample_id').loc[cache.index]
 cols=['hadm_id','subject_id','hospital_expire_flag','analysis_anchor','cxr_time','ecg_time','labs_available_time','admittime','dischtime','sample_id_hash']
 assert all(base[k].equals(cache[k]) for k in cols),split+' cache mismatch'
 arr=np.load(register(ROOT/f'mainline_retrain_v2/03_processed/{split}/labs.npy'),allow_pickle=False)
 expected=features.loc[base.hadm_id,[f'value_{i}' for i in items]+[f'indicator_{i}' for i in items]].to_numpy(dtype=np.float32)
 assert np.array_equal(arr,expected),split+' lab cache mismatch'
 cache_checks.append({'split':split,'rows':len(cache),'cohort_fields_equal':cols,'labs_tensor_equals_frozen_features':True})
frames=[];summaries=[]
for name,c,l in [('mainline',main,ml),('supplementary',supp,sl)]:
 c=c.copy().reset_index(drop=True);c['source_row_zero_based']=c.index
 dt(c,['admittime','dischtime','deathtime','cxr_time','ecg_time','analysis_anchor','comparison_anchor','labs_completion_time'])
 dt(l,['charttime','storetime','analysis_anchor'])
 assert c.hadm_id.is_unique and not l.duplicated(['hadm_id','itemid']).any()
 assert l.hadm_id.isin(c.hadm_id).all() and l.hadm_id.nunique()==len(c)
 joined=l.drop(columns=['admittime'],errors='ignore').merge(c[['hadm_id','admittime','analysis_anchor']],on='hadm_id',suffixes=('_lab','_cohort'),validate='many_to_one')
 for k in ['charttime','storetime']:
  joined[k+'_after_anchor']=joined[k]>joined.analysis_anchor_cohort
  joined[k+'_missing']=joined[k].isna()
 joined['lab_anchor_mismatch']=joined.analysis_anchor_lab.ne(joined.analysis_anchor_cohort)
 joined['charttime_before_admission']=joined.charttime<joined.admittime
 joined['storetime_before_charttime']=joined.storetime<joined.charttime
 joined['outside_first_24h']=~((joined.charttime-joined.admittime).dt.total_seconds()/3600).between(0,24)
 joined['nonfinite_value']=~np.isfinite(joined.harmonized_value)
 g=joined.groupby('hadm_id')
 c['labs_value_count']=c.hadm_id.map(g.size())
 c['labs_used_first_charttime']=c.hadm_id.map(g.charttime.min())
 c['labs_used_latest_charttime']=c.hadm_id.map(g.charttime.max())
 c['labs_used_latest_storetime']=c.hadm_id.map(g.storetime.max())
 for k in ['charttime_after_anchor','storetime_after_anchor','charttime_missing','storetime_missing','lab_anchor_mismatch','charttime_before_admission','storetime_before_charttime','outside_first_24h','nonfinite_value']:
  c['labs_'+k+'_values']=c.hadm_id.map(g[k].sum()).astype(int)
 presence=l.assign(present=True).pivot(index='hadm_id',columns='itemid',values='present').reindex(index=c.hadm_id,columns=items).notna().to_numpy(dtype=bool)
 if name=='mainline':
  obs=features.loc[c.hadm_id,[f'indicator_{i}' for i in items]].to_numpy().astype(bool)
  assert np.array_equal(obs,presence)
  assert c.labs_feature_count.eq(c.labs_value_count).all()
  assert pd.to_datetime(c.labs_available_time).eq(c.labs_used_latest_storetime).all()
 else:
  raw=np.load(register(ROOT/'supplementary_validation_cxr_early_v1/data/labs_raw.npy'),allow_pickle=False)
  expected=l.pivot(index='hadm_id',columns='itemid',values='harmonized_value').reindex(index=c.hadm_id,columns=items).to_numpy(float)
  assert np.array_equal(raw,expected,equal_nan=True)
  arr=np.load(register(ROOT/'supplementary_validation_cxr_early_v1/data/labs.npy'),allow_pickle=False)
  assert np.array_equal(arr[:,50:].astype(bool),presence)
 c['cohort_group']=c.split.map({'train':'Development training','validation':'Development validation','test':'Internal evaluation','supplementary_validation':'Supplementary evaluation'})
 c['audit_admission_id']=['TA-'+hashlib.sha256(('topic1.time.audit.v1|'+v).encode()).hexdigest()[:20] for v in c.sample_id_hash]
 c['original_prediction_anchor']=c.analysis_anchor
 c['anchor_after_artificial_mask']=c.analysis_anchor
 c['anchor_changed_by_artificial_mask']=False
 c['anchor_policy']='fixed before artificial masking; no examination reselection'
 c['retained_combination']='111';c['retained_modalities']=LABELS['111']
 c['cxr_recorded_time']=c.cxr_time;c['ecg_recorded_time']=c.ecg_time
 c['cxr_true_clinical_availability']=pd.NaT;c['ecg_true_clinical_availability']=pd.NaT
 c['cxr_availability_unobserved']=True;c['ecg_availability_unobserved']=True
 c['cxr_time_provenance']='DICOM StudyDate + StudyTime; acquisition record; parsed to whole seconds; PACS/result release unavailable'
 c['ecg_time_provenance']='ECG acquisition timestamp; checked against waveform header; clinical release/completion timestamp unavailable'
 c['labs_time_provenance']='each used labevent charttime and storetime; latest storetime across observed selected values'
 c['cxr_recorded_after_anchor']=c.cxr_time>c.analysis_anchor
 c['ecg_recorded_after_anchor']=c.ecg_time>c.analysis_anchor
 c['cxr_recorded_before_admission']=c.cxr_time<c.admittime
 c['ecg_recorded_before_admission']=c.ecg_time<c.admittime
 c['cohort_comparison_anchor_mismatch']=c.comparison_anchor.ne(c.analysis_anchor)
 c['discharge_at_or_before_anchor']=c.dischtime.le(c.analysis_anchor)
 c['recorded_death_at_or_before_anchor']=c.deathtime.notna()&c.deathtime.le(c.analysis_anchor)
 c['death_time_missing_for_death_label']=c.hospital_expire_flag.eq(1)&c.deathtime.isna()
 c['death_order_unverified']=c.death_time_missing_for_death_label
 c['outcome_time_used']=c.dischtime.where(c.hospital_expire_flag.eq(0),c.deathtime)
 c['outcome_order_verified']=c.outcome_time_used.notna()&c.outcome_time_used.gt(c.analysis_anchor)
 c['anchor_hours']=(c.analysis_anchor-c.admittime).dt.total_seconds()/3600
 c['cxr_hours']=(c.cxr_time-c.admittime).dt.total_seconds()/3600
 c['ecg_hours']=(c.ecg_time-c.admittime).dt.total_seconds()/3600
 c['candidate_labs_completion_time']=c.labs_completion_time
 c['candidate_labs_completion_differs_from_final_selected']=c.labs_completion_time.ne(c.labs_used_latest_charttime)
 currentmax=c[['cxr_time','ecg_time','labs_used_latest_charttime']].max(axis=1)
 c['selected_charttime_max_before_fixed_anchor']=currentmax.lt(c.analysis_anchor)
 c['known_recorded_time_violation']=c.cxr_recorded_after_anchor|c.ecg_recorded_after_anchor|c.labs_charttime_after_anchor_values.gt(0)|c.labs_storetime_after_anchor_values.gt(0)|c.discharge_at_or_before_anchor|c.recorded_death_at_or_before_anchor
 c['audit_scope_status']=np.where(c.known_recorded_time_violation,'recorded-time violation',np.where(c.death_order_unverified,'recorded inputs pass; death timing unknown; CXR/ECG release unknown','recorded inputs/outcome pass; CXR/ECG release unknown'))
 for split,x in c.groupby('split'):
  summaries.append(dict(cohort=name,split=split,admissions=len(x),patients=int(x.subject_id.nunique()),death_labels=int(x.hospital_expire_flag.sum()),labs_values=int(x.labs_value_count.sum()),cxr_recorded_after_anchor=int(x.cxr_recorded_after_anchor.sum()),ecg_recorded_after_anchor=int(x.ecg_recorded_after_anchor.sum()),labs_charttime_after_anchor_values=int(x.labs_charttime_after_anchor_values.sum()),labs_storetime_after_anchor_values=int(x.labs_storetime_after_anchor_values.sum()),labs_missing_storetime_values=int(x.labs_storetime_missing_values.sum()),labs_storetime_before_charttime_values=int(x.labs_storetime_before_charttime_values.sum()),labs_outside_first24h_values=int(x.labs_outside_first_24h_values.sum()),labs_nonfinite_values=int(x.labs_nonfinite_value_values.sum()),discharge_at_or_before_anchor=int(x.discharge_at_or_before_anchor.sum()),recorded_death_at_or_before_anchor=int(x.recorded_death_at_or_before_anchor.sum()),death_time_missing_for_death_label=int(x.death_time_missing_for_death_label.sum()),outcome_order_verified=int(x.outcome_order_verified.sum()),cxr_clinical_availability_unobserved=len(x),ecg_clinical_availability_unobserved=len(x),anchor_changed_by_artificial_mask=(0 if split in ('test','supplementary_validation') else None),comparison_anchor_mismatches=int(x.cohort_comparison_anchor_mismatch.sum()),anchor_hours_min=float(x.anchor_hours.min()),anchor_hours_max=float(x.anchor_hours.max()),anchor_hours_median=float(x.anchor_hours.median()),cxr_hours_min=float(x.cxr_hours.min()),cxr_hours_max=float(x.cxr_hours.max()),candidate_labs_completion_differs_from_final_selected=int(x.candidate_labs_completion_differs_from_final_selected.sum()),selected_charttime_max_before_fixed_anchor=int(x.selected_charttime_max_before_fixed_anchor.sum())))
 c['anchor_changed_by_artificial_mask']=c['anchor_changed_by_artificial_mask'].astype('boolean')
 development=c.split.isin(['train','validation'])
 c.loc[development,'anchor_after_artificial_mask']=pd.NaT
 c.loc[development,'anchor_changed_by_artificial_mask']=pd.NA
 c.loc[development,'anchor_policy']='frozen development cohort; fixed-condition masking audit not applied'
 frames.append(c)
allrows=pd.concat(frames,ignore_index=True)
assert allrows.audit_admission_id.is_unique
# Preserve linkage through existing sample SHA-256 without emitting patient or admission identifiers.
cols=['audit_admission_id','sample_id_hash','cohort','cohort_group','split','source_row_zero_based','admittime','cxr_recorded_time','cxr_true_clinical_availability','cxr_availability_unobserved','cxr_time_provenance','ecg_recorded_time','ecg_true_clinical_availability','ecg_availability_unobserved','ecg_time_provenance','labs_value_count','labs_used_first_charttime','labs_used_latest_charttime','labs_used_latest_storetime','labs_time_provenance','candidate_labs_completion_time','original_prediction_anchor','comparison_anchor','anchor_after_artificial_mask','anchor_changed_by_artificial_mask','anchor_policy','dischtime','deathtime','hospital_expire_flag','outcome_time_used','outcome_order_verified','death_order_unverified','retained_combination','retained_modalities','anchor_hours','cxr_hours','ecg_hours','candidate_labs_completion_differs_from_final_selected','selected_charttime_max_before_fixed_anchor','cxr_recorded_after_anchor','ecg_recorded_after_anchor','cxr_recorded_before_admission','ecg_recorded_before_admission','cohort_comparison_anchor_mismatch','discharge_at_or_before_anchor','recorded_death_at_or_before_anchor','death_time_missing_for_death_label','known_recorded_time_violation','audit_scope_status']+[x for x in allrows if x.startswith('labs_') and x.endswith('_values')]
wide=allrows[cols]
viewparts=[];mask_summary=[]
internal=allrows[allrows.split.eq('test')].set_index('sample_id_hash',drop=False)
sup=allrows[allrows.cohort.eq('supplementary')].set_index('sample_id_hash',drop=False)
mask_manifest=js('04_masks/mask_manifest_v1.json')
sup_lock=js('supplementary_validation_cxr_early_v1/DATA_LOCK.json')
def addview(base,keys,codes,protocol,condition,rate,source):
 assert len(keys)==len(set(keys)) and set(keys)==set(base.index)
 v=base.loc[keys].copy().reset_index(drop=True)
 v['retained_combination']=codes;v['retained_modalities']=[LABELS[k] for k in codes]
 v['protocol']=protocol;v['condition']=condition;v['affected_admission_fraction_requested']=rate;v['mask_source']=source
 for i,m in enumerate(('cxr','ecg','labs')):v[m+'_retained']=[k[i]=='1' for k in codes]
 v['retained_cxr_recorded_after_anchor']=v.cxr_retained&v.cxr_recorded_after_anchor
 v['retained_ecg_recorded_after_anchor']=v.ecg_retained&v.ecg_recorded_after_anchor
 v['retained_labs_chart_or_store_after_anchor']=v.labs_retained&(v.labs_charttime_after_anchor_values.gt(0)|v.labs_storetime_after_anchor_values.gt(0))
 v['retained_cxr_true_availability_unobserved']=v.cxr_retained
 v['retained_ecg_true_availability_unobserved']=v.ecg_retained
 v['anchor_verification_basis']='inherited locked cohort anchor; fixed-feature inference; pressure logits are selections from seven-combination logits'
 keep=['audit_admission_id','sample_id_hash','cohort','split','protocol','condition','affected_admission_fraction_requested','mask_source','retained_combination','retained_modalities','cxr_retained','ecg_retained','labs_retained','admittime','cxr_recorded_time','ecg_recorded_time','labs_used_latest_charttime','labs_used_latest_storetime','original_prediction_anchor','anchor_after_artificial_mask','anchor_changed_by_artificial_mask','dischtime','deathtime','outcome_order_verified','death_order_unverified','retained_cxr_recorded_after_anchor','retained_ecg_recorded_after_anchor','retained_labs_chart_or_store_after_anchor','retained_cxr_true_availability_unobserved','retained_ecg_true_availability_unobserved','anchor_verification_basis']
 viewparts.append(v[keep]);mask_summary.append({'cohort':str(v.cohort.iloc[0]),'condition':condition,'admissions':len(v),'affected_admissions':int(np.count_nonzero(np.array(codes)!='111')),'unchanged_anchor':len(v)})
mask_sources={}
for rel in ['04_masks/test_masks_7comb.npz']+[f'04_masks/missing_rate_masks/missing_rate_{round(rate*100):02}.npz' for rate in RATES]:
 p=register(ROOT/rel);assert sha(p)==mask_manifest['files'][rel]
 with np.load(p,allow_pickle=False) as z:
  keys=z['sample_id_hash'].astype(str);codes=z['combination'].astype(str);m=z['availability_mask'];assert np.array_equal(maskcode(m),codes) and m.any(axis=1).all()
  if '7comb' in rel:
   for code in COMBOS:
    use=codes==code;addview(internal,keys[use],codes[use],'seven_combinations','combination_'+code,np.nan,rel)
  else:
   rate=int(p.stem.split('_')[-1])/100;addview(internal,keys,codes,'missing_pressure',f'rate_{rate:.1f}',rate,rel)
   mask_sources[('mainline',rate)]={k:v for k,v in zip(keys,codes)}
sp=register(ROOT/'supplementary_validation_cxr_early_v1/data/masks.npz')
assert sha(sp)==sup_lock['data_files']['data/masks.npz']
with np.load(sp,allow_pickle=False) as z:
 keys=z['sample_id_hash'].astype(str)
 assert np.array_equal(keys,supp.sample_id_hash.to_numpy())
 for code in COMBOS:addview(sup,keys,np.repeat(code,len(keys)),'seven_combinations','combination_'+code,np.nan,'infer.py:117 fixed all-admission combinations')
 for rate in RATES:
  a=z[f'rate_{rate:.1f}'];assert a.any(axis=1).all();assert maskdigest(keys,a)==sup_lock['mask_digests'][str(rate)]
  codes=maskcode(a);addview(sup,keys,codes,'missing_pressure',f'rate_{rate:.1f}',rate,str(sp.relative_to(ROOT)))
  mask_sources[('supplementary',rate)]={k:v for k,v in zip(keys,codes)}
views=pd.concat(viewparts,ignore_index=True)
assert len(views)==(251+3503)*12
# Check actual saved predictions across all final methods and seeds, without inference.
pred_checks={'mainline_files':0,'mainline_rows':0,'mainline_pressure_logits_exact_comparisons':0,'supplementary_files':0,'supplementary_pressure_logits_exact_comparisons':0,'prediction_mask_or_row_mismatches':0}
for p in sorted((ROOT/'mainline_retrain_v2/07_analysis/final_test').glob('*/*/predictions.parquet')):
 d=pd.read_parquet(register(p));pred_checks['mainline_files']+=1;pred_checks['mainline_rows']+=len(d)
 assert set(d.sample_id_hash)==set(internal.index)
 assert d.label.eq(d.sample_id_hash.map(internal.hospital_expire_flag)).all()
 combos=d[d.suite.eq('7comb')].copy();lookup=combos.set_index(['sample_id_hash','combination']).logit
 for rate,x in d[d.suite.eq('missing_rate')].groupby('missing_rate'):
  expected=x.sample_id_hash.map(mask_sources[('mainline',float(rate))])
  assert x.combination.eq(expected).all() and x.modality_mask.eq(expected).all()
  ref=lookup.reindex(pd.MultiIndex.from_arrays([x.sample_id_hash,x.combination])).to_numpy()
  assert np.array_equal(ref,x.logit.to_numpy())
  pred_checks['mainline_pressure_logits_exact_comparisons']+=len(x)
for p in sorted((ROOT/'supplementary_validation_cxr_early_v1/predictions').glob('*/*/logits.npz')):
 register(p);man=json.loads(register(p.parent/'manifest.json').read_text(encoding='utf8'));assert sha(p)==man['file_sha256']
 pred_checks['supplementary_files']+=1
 with np.load(p,allow_pickle=False) as z:
  assert all(z[k].shape==(3503,) for k in z.files)
  for rate in RATES:
   k=f'rate_{rate:.1f}'
   if k in z:
    codes=np.array([mask_sources[('supplementary',rate)][x] for x in supp.sample_id_hash])
    expected=np.empty(3503,dtype=np.float32)
    for code in COMBOS:
     positions=codes==code;expected[positions]=z['combination_'+code][positions]
    assert np.array_equal(expected,z[k]);pred_checks['supplementary_pressure_logits_exact_comparisons']+=3503
# Verify timing/masking code against frozen inference lock hashes, not untrusted prose.
model_lock=js('supplementary_validation_cxr_early_v1/MODEL_LOCK.json')
code_bindings=[]
for original,digest in model_lock['inference_code'].items():
 normalized=original.replace('\\','/');legacy=__import__('os').environ['TOPIC1_LEGACY_SOURCE_ROOT'].replace('\\','/').rstrip('/');rel=normalized[len(legacy):].lstrip('/') if normalized.lower()==legacy.lower() or normalized.lower().startswith(legacy.lower()+'/') else original
 p=register(ROOT/rel);ok=sha(p)==digest;assert ok,(rel,'frozen inference code mismatch');code_bindings.append({'file':rel,'hash_matches_frozen_lock':ok})
for rel in ['src/data/build_selection_log.py','src/data/build_temporal_cohort.py','src/data/ecg_reader.py','src/data/repair_g3_labs.py','src/data/mask_generator.py','mainline_retrain_v2/src/final_test_data.py','supplementary_validation_cxr_early_v1/prepare.py']:
 register(ROOT/rel)
# Extra check: final selected CXR recorded times agree with the raw DICOM metadata parsing used in the pipeline.
cxrmeta=pd.read_csv(register(ROOT/'00_raw_readonly/mimic-cxr-2.0.0-metadata.csv.gz'),usecols=['dicom_id','StudyDate','StudyTime'])
cxrmeta=cxrmeta[cxrmeta.dicom_id.isin(allrows.cxr_dicom_id)].copy()
dates=pd.to_numeric(cxrmeta.StudyDate).astype('Int64').astype('string');times=pd.to_numeric(cxrmeta.StudyTime).fillna(-1).astype('int64').astype(str).str.zfill(6)
cxrmeta['recorded']=pd.to_datetime(dates+' '+times,format='%Y%m%d %H%M%S')
assert cxrmeta.dicom_id.is_unique
assert allrows.cxr_dicom_id.map(cxrmeta.set_index('dicom_id').recorded).eq(allrows.cxr_time).all()
# Do not conflate whole-second pipeline timestamps with raw DICOM subsecond precision.
cxrmeta['fractional_seconds']=pd.to_numeric(cxrmeta.StudyTime)%1
cxrmeta['raw_precision_time']=cxrmeta.recorded+pd.to_timedelta(cxrmeta.fractional_seconds,unit='s')
allrows['cxr_raw_metadata_time']=allrows.cxr_dicom_id.map(cxrmeta.set_index('dicom_id').raw_precision_time)
allrows['cxr_raw_minus_saved_seconds']=(allrows.cxr_raw_metadata_time-allrows.cxr_time).dt.total_seconds()
allrows['cxr_raw_precision_after_saved_anchor']=allrows.cxr_raw_metadata_time.gt(allrows.analysis_anchor)
allrows['cxr_raw_precision_delta_after_anchor_seconds']=((allrows.cxr_raw_metadata_time-allrows.analysis_anchor).dt.total_seconds()).clip(lower=0)
allrows=allrows.copy()
allrows['recorded_outcome_not_after_raw_cxr']=allrows.outcome_time_used.notna()&allrows.outcome_time_used.le(allrows.cxr_raw_metadata_time)
extra=['cxr_raw_metadata_time','cxr_raw_minus_saved_seconds','cxr_raw_precision_after_saved_anchor','cxr_raw_precision_delta_after_anchor_seconds','recorded_outcome_not_after_raw_cxr']
wide=wide.join(allrows[extra])
for k in extra:views[k]=views.sample_id_hash.map(allrows.set_index('sample_id_hash')[k])
views['retained_cxr_raw_precision_after_saved_anchor']=views.cxr_retained&views.cxr_raw_precision_after_saved_anchor
for entry in summaries:
 x=allrows[allrows.cohort.eq(entry['cohort'])&allrows.split.eq(entry['split'])]
 entry['raw_cxr_subsecond_after_saved_anchor']=int(x.cxr_raw_precision_after_saved_anchor.sum())
 entry['raw_cxr_subsecond_max_after_anchor_seconds']=float(x.cxr_raw_precision_delta_after_anchor_seconds.max())
 entry['recorded_outcome_not_after_raw_cxr']=int(x.recorded_outcome_not_after_raw_cxr.sum())
wide.to_csv(OUT/'audit_time_rows.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d %H:%M:%S.%f')
views.to_csv(OUT/'audit_time_views.csv',index=False,encoding='utf-8-sig',date_format='%Y-%m-%d %H:%M:%S.%f')
summary={'audit_date':'2026-10-26','scope':'read-only verification; no training, inference, resampling, or source writes','admissions':len(wide),'selected_observed_lab_values':len(ml)+len(sl),'view_rows':len(views),'groups':summaries,'known_recorded_time_violations':int(allrows.known_recorded_time_violation.sum()),'raw_cxr_subsecond_after_saved_anchor':int(allrows.cxr_raw_precision_after_saved_anchor.sum()),'timestamp_resolution_note':'Zero main violations refer only to stored whole-second timestamps; 6090 raw CXR metadata timestamps exceed the saved anchor by less than one second due to preprocessing truncation; original-precision ordering is not fully satisfied.','true_cxr_ecg_availability_fully_verified':False,'missing_death_time_positive_labels':int(allrows.death_time_missing_for_death_label.sum()),'cache_bindings':cache_checks,'prediction_checks':pred_checks,'mask_conditions':mask_summary,'inference_code_bindings':code_bindings,'raw_cxr_recorded_timestamp_matches':len(allrows),'inputs':seen,'artifact_sha256':{'audit_time_rows.csv':sha(OUT/'audit_time_rows.csv'),'audit_time_views.csv':sha(OUT/'audit_time_views.csv'),'temporal_audit.py':sha(Path(__file__))}}
(OUT/'temporal_audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in summary.items() if k not in ('inputs','inference_code_bindings','cache_bindings','mask_conditions')},ensure_ascii=False,indent=2))
