from pathlib import Path
import pandas as pd, json, hashlib, itertools
E=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT']);W=Path(__file__).resolve().parent;C=E/'02_cohort';R=next((E/'00_raw_readonly').glob('symile-mimic-*'))
receipts=[]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
def reg(p):
 p=Path(p);receipts.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)});return p
def csv(p):return pd.read_csv(reg(p),low_memory=False)
def pq(p):return pd.read_parquet(reg(p))
def js(p):return json.loads(reg(p).read_text(encoding='utf8'))
metadata=csv(R/'symile_mimic_data.csv');ex=csv(C/'exclusion_log.csv');flow=csv(C/'cohort_flow.csv');master=pq(C/'master_index_v0.parquet');early=pq(C/'history/pre_ecg_quality_20260906/cohort_index_v1.parquet');quality=pq(C/'cohort_index_v1.parquet');final=pq(C/'g3_storetime/cohort_index_v1.parquet');g3ex=csv(C/'g3_storetime/cohort_exclusions.csv');rev=js(E/'05_configs/labs_data_revision.json');qualityrev=js(C/'cohort_revision_manifest.json');reselection=csv(E/'03_processed/ecg/v1/quality_resolution/ecg_reselection_log.csv')
train=csv(R/'train.csv');val=csv(R/'val.csv');test_raw=csv(R/'test.csv');test=test_raw[test_raw.label.eq(1)&test_raw.hadm_id.eq(test_raw.label_hadm_id)].copy();official=pd.concat([d[['subject_id','hadm_id']].assign(split=k)for k,d in [('train',train),('validation',val),('test',test)]],ignore_index=True)
checks=[]
def ck(name,cond):
 checks.append({'check':name,'pass':bool(cond)})
 assert cond,name
for name,d in [('metadata',metadata),('exclusion',ex),('master',master),('official',official),('early6159',early),('quality6088',quality),('final6085',final)]:ck(name+'_unique_admissions',not d.hadm_id.duplicated().any())
ck('source_metadata_rows_11622',len(metadata)==11622);ck('metadata_exclusion_ID_sets',set(metadata.hadm_id)==set(ex.hadm_id))
for col in ['subject_id','hospital_expire_flag']:
 ck('exclusion_metadata_'+col,ex.set_index('hadm_id')[col].sort_index().equals(metadata.set_index('hadm_id')[col].sort_index()))
ck('official_master_IDs',set(official.hadm_id)==set(master.hadm_id));ck('official_split_inheritance',official.set_index('hadm_id').split.sort_index().equals(master.set_index('hadm_id').split.sort_index()))
ck('official_patient_binding',official.groupby('subject_id').split.nunique().max()==1)
# Source release checksums tie local CSVs to downloaded version.
checksums={}
for line in reg(R/'SHA256SUMS.txt').read_text().splitlines():
 if line.strip():
  digest,name=line.split(maxsplit=1);checksums[name.lstrip('*').removeprefix('./')]=digest
for file in ['symile_mimic_data.csv','train.csv','val.csv','test.csv']:
 expected=checksums.get(file)
 ck('official_SHA256SUMS_'+file,expected==sha(R/file))
# Reconstruct original saved sequential order; every admission counted once by first failure.
steps=[('split_unassigned','Assigned to inherited canonical splits'),('label_invalid','Mortality label available and binary'),('association_anomaly','Patient/admission association complete'),('cxr_window_missing','Eligible AP/PA CXR at >24 to 72 h'),('ecg_window_missing','ECG available at 0 to 24 h'),('labs_window_missing','Candidate numeric Labs at 0 to 24 h'),('anchor_not_before_discharge','Prediction anchor before discharge'),('corrupt_input','Recorded corrupt-input check'),('quality_failure','At least one qualified ECG at 0 to 24 h')]
remaining=pd.Series(True,index=ex.index);removed_at=pd.Series('Retained',index=ex.index);rows=[];members=[]
def counts(mask):return int(mask.sum()),int(ex.loc[mask,'subject_id'].nunique())
n,p=counts(remaining);rows.append({'order':0,'stage':'Symile-MIMIC v1.0.0 paired source','entered_admissions':n,'entered_patients':p,'excluded_admissions':0,'patients_in_excluded_admissions':0,'patients_lost_entirely':0,'remaining_admissions':n,'remaining_patients':p})
for order,(col,label)in enumerate(steps,1):
 entn,entp=counts(remaining);oldsubjects=set(ex.loc[remaining,'subject_id']);excluded=remaining&ex[col];remaining=remaining&~ex[col];n,p=counts(remaining);removed_at.loc[excluded]=col
 rows.append({'order':order,'stage':label,'entered_admissions':entn,'entered_patients':entp,'excluded_admissions':int(excluded.sum()),'patients_in_excluded_admissions':int(ex.loc[excluded,'subject_id'].nunique()),'patients_lost_entirely':len(oldsubjects-set(ex.loc[remaining,'subject_id'])),'remaining_admissions':n,'remaining_patients':p})
 ck(f'saved_flow_stage_{order}',n==int(flow.iloc[order].remaining_count) and int(excluded.sum())==int(flow.iloc[order].excluded_at_stage))
 for h in ex.loc[remaining,'hadm_id']:members.append({'stage':order,'hadm_id':int(h)})
 if order==8:ck('6159_exact_saved_history',set(ex.loc[remaining,'hadm_id'])==set(early.hadm_id))
ck('6088_exact_saved_quality',set(ex.loc[remaining,'hadm_id'])==set(quality.hadm_id));ck('6088_included_flag',set(ex.loc[ex.included,'hadm_id'])==set(quality.hadm_id))
ck('quality_71_exact_log',set(reselection.loc[reselection.action.str.startswith('exclude'),'hadm_id'])==set(early.hadm_id)-set(quality.hadm_id));ck('quality_53_replaced',int(reselection.action.eq('replace').sum())==53)
ck('g3_3_exact_difference',set(quality.hadm_id)-set(final.hadm_id)==set(g3ex.hadm_id));ck('g3_3_final_disjoint',set(g3ex.hadm_id).isdisjoint(set(final.hadm_id)));ck('active_pointer_hash',sha(C/'g3_storetime/cohort_index_v1.parquet')==rev['cohort_revision_sha256'])
entn,entp=counts(remaining);oldsubjects=set(ex.loc[remaining,'subject_id']);excluded=remaining&ex.hadm_id.isin(g3ex.hadm_id);remaining &= ~ex.hadm_id.isin(g3ex.hadm_id);n,p=counts(remaining);removed_at.loc[excluded]='labs_fixed_anchor_storetime'
rows.append({'order':10,'stage':'At least one Labs value eligible at fixed anchor','entered_admissions':entn,'entered_patients':entp,'excluded_admissions':int(excluded.sum()),'patients_in_excluded_admissions':int(ex.loc[excluded,'subject_id'].nunique()),'patients_lost_entirely':len(oldsubjects-set(ex.loc[remaining,'subject_id'])),'remaining_admissions':n,'remaining_patients':p})
ck('6085_exact_final',set(ex.loc[remaining,'hadm_id'])==set(final.hadm_id));ck('sequential_arithmetic',11622-sum(x['excluded_admissions']for x in rows)==len(final))
for d,name in [(early,'early'),(quality,'quality'),(final,'final')]:
 joined=d[['subject_id','hadm_id','split','hospital_expire_flag']].merge(master[['subject_id','hadm_id','split','hospital_expire_flag']],on='hadm_id',suffixes=('_final','_source'),validate='one_to_one')
 for col in ['subject_id','split','hospital_expire_flag']:ck(f'{name}_{col}_inherited',joined[col+'_final'].equals(joined[col+'_source']))
 ck(name+'_patients_single_split',d.groupby('subject_id').split.nunique().max()==1)
for left,right in itertools.combinations(['train','validation','test'],2):ck(f'final_{left}_{right}_no_patient_overlap',set(final.loc[final.split.eq(left),'subject_id']).isdisjoint(final.loc[final.split.eq(right),'subject_id']))
# Model data manifests confirm this is the cohort used by the current mainline.
for split in ['train','validation','test']:
 manifest=js(E/f'mainline_retrain_v2/03_processed/{split}/manifest.json');ck('mainline_'+split+'_source_hash',manifest['cohort_source_sha256']==rev['cohort_revision_sha256'])
# Compare feature availability indices to historical saved eligibility flags (before ECG quality revision).
hist=C/'history/pre_ecg_quality_20260906';ecg=csv(hist/'ecg_time_index.csv');cxr=csv(C/'cxr_time_index.csv');labs=pq(C/'labs_time_index.parquet')
for col,idx in [('ecg_window_missing',ecg),('cxr_window_missing',cxr),('labs_window_missing',labs)]:ck(col+'_agrees_index',ex[col].equals(~ex.hadm_id.isin(idx.hadm_id)))
ck('CXR_window_and_view',cxr.hours_from_admit.gt(24).all()and cxr.hours_from_admit.le(72).all()and cxr.view_position.isin(['AP','PA']).all())
ck('ECG_window_file_pairs',ecg.hours_from_admit.between(0,24).all()and ecg.hea_exists.all()and ecg.dat_exists.all())
# Trace released code and local selection without executing historical mutation routines.
codepaths=['src/data/_build_split_audits_core.py','src/data/build_split_audits.py','src/data/build_temporal_cohort.py','src/data/commit_ecg_revision.py','src/data/repair_g3_labs.py','src/data/resolve_ecg_quality.py']
for pth in codepaths:reg(E/pth)
reg(R/'code/create_dataset_splits.py')
finalsplits=final.groupby('split').agg(admissions=('hadm_id','size'),patients=('subject_id','nunique'),deaths=('hospital_expire_flag','sum')).reset_index().to_dict('records')
source_splits=official.groupby('split').agg(admissions=('hadm_id','size'),patients=('subject_id','nunique')).reset_index().to_dict('records')
unassigned=metadata[~metadata.hadm_id.isin(official.hadm_id)];ck('unassigned_only_prior_split_patients',set(unassigned.subject_id).issubset(set(official.subject_id)))
# Capture a per-admission source-to-final bridge and grouped summaries for review.
out=ex[['sample_id','subject_id','hadm_id','hospital_expire_flag','split']].copy();out['first_exclusion_stage']=removed_at;out['final_included']=remaining;out.to_csv(W/'development_admission_bridge.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(rows).to_csv(W/'development_sequential_flow.csv',index=False,encoding='utf-8-sig');pd.DataFrame(finalsplits).to_csv(W/'development_final_splits.csv',index=False,encoding='utf-8-sig')
summary={'status':'PASS','starting_resource':'Symile-MIMIC v1.0.0 symile_mimic_data.csv, not all MIMIC admissions','starting_admissions':len(metadata),'starting_patients':int(metadata.subject_id.nunique()),'source_splits':source_splits,'sequential_flow':rows,'final_splits':finalsplits,'ecg_qualified_reselections':53,'split_reassigned':0,'patient_overlap':0,'unassigned_source_admissions':len(unassigned),'unassigned_source_patients':int(unassigned.subject_id.nunique()),'source_sha256':receipts,'checks':checks,'raw_sources_unchanged':all(sha(Path(x['path']))==x['sha256']for x in receipts),'evidence_limits':['The reconstructable starting universe is the released Symile-MIMIC paired metadata; upstream whole-MIMIC-to-Symile attrition counts are not present in these frozen local audit files. No subtraction from a different MIMIC universe is used.','Historical internal/test development access is unchanged; this audit cannot restore an untouched holdout.','Saved corrupt_input flag was initialized False; zero in that bookkeeping column is not by itself an independent all-file integrity audit. CXR/ECG availability and later signal-quality evidence are reported separately.'],'official_source':{'url':'https://physionet.org/content/symile-mimic/1.0.0/','published':'2025-01-28','doi':'10.13026/3vvj-s428','web_verified':True},'code_locations':{'source_split':'src/data/_build_split_audits_core.py:22-33,210-248; official code/create_dataset_splits.py:107-122','labels':'src/data/build_split_audits.py:20-27','sequential_flags':'src/data/build_temporal_cohort.py:426-513','CXR_ECG_windows':'src/data/build_temporal_cohort.py:235-281','quality_revision':'src/data/commit_ecg_revision.py:25-50,79-94','g3_labs_revision':'src/data/repair_g3_labs.py; 05_configs/labs_data_revision.json'}}
(W/'development_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
print(pd.DataFrame(rows)[['order','stage','excluded_admissions','remaining_admissions','remaining_patients']].to_string(index=False));print('Final',finalsplits);print('Checks',len(checks),'sources',len(receipts),'PASS')
