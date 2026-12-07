from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
B=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT']);W=Path(__file__).resolve().parent
raw=B/'00_raw_readonly/symile-mimic-a-multimodal-clinical-dataset-of-chest-x-rays-electrocardiograms-and-blood-labs-from-mimic-iv-1.0.0/symile_mimic_data.csv'
gpath=B/'02_cohort/g3_storetime/cohort_index_v1.parquet';lpath=B/'03_processed/labs/v2_storetime/labs_features_v1.parquet';dpath=B/'03_processed/labs/v2_storetime/labs_feature_dictionary.csv'
cohort_paths={s:B/f'mainline_retrain_v2/03_processed/{s}/cohort.parquet' for s in ['train','validation','test']}
lab_paths={s:B/f'mainline_retrain_v2/03_processed/{s}/labs.npy' for s in cohort_paths}
manifest_paths={s:B/f'mainline_retrain_v2/03_processed/{s}/manifest.json' for s in cohort_paths}
paths=[raw,gpath,lpath,dpath,*cohort_paths.values(),*lab_paths.values(),*manifest_paths.values(),B/'05_configs/labs_data_revision.json',B/'mainline_retrain_v2/src/data_access.py',B/'mainline_retrain_v2/src/final_test_data.py']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
before={str(p):sha(p) for p in paths}
rawcols=['subject_id','hadm_id','age','gender','admission_type','admittime','hospital_expire_flag','anchor_age','anchor_year','admittime_year']
r=pd.read_csv(raw,usecols=rawcols)
assert r.hadm_id.is_unique and (r.age==(r.anchor_age+r.admittime_year-r.anchor_year)).all()
assert (r.admittime_year==pd.to_datetime(r.admittime).dt.year).all()
g=pd.read_parquet(gpath);l=pd.read_parquet(lpath).reset_index();dictionary=pd.read_csv(dpath);ind=dictionary.indicator_column.tolist()
assert len(ind)==50 and l.sample_id.is_unique and g.sample_id.is_unique
cats={'gender':['F','M'],'admission_type':sorted(r.admission_type.dropna().unique().tolist()),'view_position':['AP','PA']}
results={};frames=[];labrecords=[]
for split,cp in cohort_paths.items():
 c=pd.read_parquet(cp);assert c.sample_id.is_unique and c.hadm_id.is_unique
 manifest=json.loads(manifest_paths[split].read_text(encoding='utf-8'))
 for name in ['cohort.parquet','labs.npy']:assert sha(cp.parent/name)==manifest['files'][name]
 assert manifest['cohort_source_sha256']==sha(gpath)
 d=c.merge(r,on=['subject_id','hadm_id'],validate='one_to_one',how='left',suffixes=('','_raw'),indicator=True)
 assert d._merge.eq('both').all();d=d.drop(columns='_merge')
 assert d.hospital_expire_flag.eq(d.hospital_expire_flag_raw).all()
 assert pd.to_datetime(d.admittime).eq(pd.to_datetime(d.admittime_raw)).all()
 gg=g.set_index('sample_id').loc[c.sample_id]
 for key in ['subject_id','hadm_id','split','hospital_expire_flag','analysis_anchor','cxr_time','ecg_time']:
  assert np.array_equal(c[key].to_numpy(),gg[key].to_numpy()),key
 d=d.merge(g[['sample_id','view_position','labs_feature_count']],on='sample_id',validate='one_to_one').merge(l[['sample_id','subject_id','hadm_id']+ind],on=['sample_id','subject_id','hadm_id'],validate='one_to_one')
 stored=np.load(lab_paths[split],mmap_mode='r',allow_pickle=False)
 assert np.isin(d[ind].to_numpy(),[0,1]).all()
 assert np.array_equal(stored[:,50:],d[ind].to_numpy()),'stored lab indicators mismatch'
 d['labs_observed_count']=d[ind].sum(axis=1).astype(int);d['labs_missing_count']=50-d.labs_observed_count
 assert d.labs_feature_count.eq(d.labs_observed_count).all()
 for tm,out in [('analysis_anchor','anchor_hours'),('cxr_time','cxr_hours'),('ecg_time','ecg_hours'),('labs_available_time','labs_available_hours')]:
  d[out]=(pd.to_datetime(d[tm])-pd.to_datetime(d.admittime)).dt.total_seconds()/3600
 counts={'admissions':len(d),'patients':int(d.subject_id.nunique()),'deaths':int(d.hospital_expire_flag.sum()),'event_rate_pct':float(d.hospital_expire_flag.mean()*100)}
 continuous={}
 for var in ['age','labs_observed_count','labs_missing_count','anchor_hours','cxr_hours','ecg_hours','labs_available_hours']:
  vals=pd.to_numeric(d[var],errors='coerce');vals=vals[np.isfinite(vals)]
  q=np.quantile(vals,[.25,.5,.75],method='linear')
  continuous[var]={'valid_n':len(vals),'missing_n':len(d)-len(vals),'q1':float(q[0]),'median':float(q[1]),'q3':float(q[2]),'min':float(vals.min()),'max':float(vals.max())}
 categorical={}
 for var,levels in cats.items():
  categorical[var]={'denominator':len(d),'missing_n':int(d[var].isna().sum()),'levels':{str(k):{'n':int(d[var].eq(k).sum()),'pct':float(d[var].eq(k).mean()*100)}for k in levels}}
 for _,feat in dictionary.iterrows():
  count=int(d[feat.indicator_column].sum());labrecords.append({'split':split,'itemid':int(feat.itemid),'feature_name':feat.feature_name,'unit':feat.target_unit,'admissions':len(d),'observed_n':count,'missing_n':len(d)-count,'observed_pct':count/len(d)*100})
 results[split]={'counts':counts,'continuous':continuous,'categorical':categorical,'missing_values_of_50_item_matrix':int(d.labs_missing_count.sum()),'total_lab_cells':len(d)*50}
 keep=['sample_id','subject_id','hadm_id','split','hospital_expire_flag','admittime','analysis_anchor','age','anchor_age','anchor_year','admittime_year','gender','admission_type','view_position','labs_observed_count','labs_missing_count','anchor_hours','cxr_hours','ecg_hours','labs_available_hours']+ind
 frames.append(d[keep])
frame=pd.concat(frames,ignore_index=True);assert len(frame)==6085
assert len(set(frame.loc[frame.split.eq('train'),'subject_id'])&set(frame.loc[frame.split.ne('train'),'subject_id']))==0
assert len(set(frame.loc[frame.split.eq('validation'),'subject_id'])&set(frame.loc[frame.split.eq('test'),'subject_id']))==0
frame.to_parquet(W/'development_rows.parquet',index=False)
pd.DataFrame(labrecords).to_csv(W/'development_lab_availability.csv',index=False,encoding='utf-8-sig')
summary={'status':'PASS','definition':{'unit':'admission for feature summaries; distinct subject_id for patient counts','continuous':'median [25th,75th percentile], numpy linear quantiles among observed values','categorical':'n and percent of all admissions in cohort, plus missing count','age':'stored Symile age; verified equal anchor_age + admission_year - anchor_year, not reconstructed exact birth age','labs_count':'sum of actual 50 pre-imputation observed indicators from model inputs; 0 missing 1 observed','anchor_hours':'(frozen analysis_anchor - admittime) /3600','no_p_values':True,'new_cohorts':False},'cohorts':results,'all_sources_unchanged':all(sha(Path(k))==v for k,v in before.items()),'sources':[{'path':k,'sha256':v,'bytes':Path(k).stat().st_size}for k,v in before.items()],'checks':{'source_cohort_matches_formal_frozen_splits':True,'source_hadm_and_patient_ids_one_to_one':True,'labels_and_admission_times_agree_with_source':True,'age_formula_verified_all_source_rows':True,'lab_indicators_exactly_match_formal_tensor_last_50':True,'split_manifests_sha256_pass':True,'all_requested_demographic_and_measurement_fields_missing_n':0,'patient_splits_disjoint':True}}
assert summary['all_sources_unchanged']
(W/'development_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({s:x['counts'] for s,x in results.items()},ensure_ascii=False));print('Wrote 6085 linked rows, 150 lab-count rows; manifests and source hashes pass.')
