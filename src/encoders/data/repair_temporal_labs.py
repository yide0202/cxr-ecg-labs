"""G3 availability repair; approved three-admission exclusion, fixed retained anchors."""
from pathlib import Path
import argparse, json, shutil, sys, time
import numpy as np
import pandas as pd

ROOT = Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
sys.path.insert(0, str(ROOT/'src/data'))
import labs_preprocessing as lp

OUT = ROOT/'03_processed/labs/v2_storetime'
AUD = OUT/'audit'
REV = ROOT/'02_cohort/g3_storetime'
RULE = 'finite numeric; admission charttime 0-24h inclusive; charttime and known storetime <= fixed original analysis_anchor; earliest charttime then smallest labevent_id'

def select_available(window, cohort):
    x = window.merge(cohort[['hadm_id','analysis_anchor']], on='hadm_id', validate='many_to_one')
    x['analysis_anchor'] = pd.to_datetime(x.analysis_anchor)
    for name in ['charttime','storetime']:
        x[name] = pd.to_datetime(x[name], errors='coerce')
    x['eligible'] = (np.isfinite(x.harmonized_value) & x.hours_from_admit.between(0,24)
        & x.charttime.le(x.analysis_anchor) & x.storetime.notna() & x.storetime.le(x.analysis_anchor))
    eligible = x[x.eligible].sort_values(['hadm_id','itemid','charttime','labevent_id'], kind='stable')
    return x, eligible.drop_duplicates(['hadm_id','itemid'], keep='first').copy()

def scan():
    from isal import igzip
    OUT.mkdir(parents=True, exist_ok=True); AUD.mkdir(exist_ok=True); REV.mkdir(parents=True, exist_ok=True)
    target = AUD/'labs_window_available_times.parquet'
    if target.exists():
        raise FileExistsError('Use existing scan; no implicit rescan/overwrite')
    window_path = ROOT/'03_processed/labs/v1/audit/labs_window_harmonized.parquet'
    x = pd.read_parquet(window_path)
    wanted = set(x.labevent_id); parts=[]; rows=0; started=time.perf_counter()
    raw = ROOT/'00_raw_readonly/labevents.csv.gz'
    before = raw.stat()
    # Only timestamps and identity/numeric witnesses; raw data remains readonly.
    cols=['labevent_id','subject_id','itemid','charttime','storetime','valuenum']
    with igzip.open(raw,'rt',encoding='utf-8') as handle:
        for chunk in pd.read_csv(handle,usecols=cols,chunksize=1000000):
            rows += len(chunk)
            found=chunk[chunk.labevent_id.isin(wanted)]
            if len(found): parts.append(found)
            if rows % 10000000 == 0:
                print(json.dumps({'phase':'storetime_scan','source_rows':rows,'seconds':round(time.perf_counter()-started,1)}),flush=True)
    times=pd.concat(parts,ignore_index=True)
    assert times.labevent_id.is_unique and set(times.labevent_id)==wanted
    merged=x.merge(times,on='labevent_id',suffixes=('','_raw'),validate='many_to_one')
    for field in ['subject_id','itemid','valuenum']:
        np.testing.assert_array_equal(merged[field],merged[field+'_raw'])
    np.testing.assert_array_equal(pd.to_datetime(merged.charttime),pd.to_datetime(merged.charttime_raw))
    merged=merged.drop(columns=[n for n in merged if n.endswith('_raw')])
    merged['storetime']=pd.to_datetime(merged.storetime,errors='raise')
    merged.to_parquet(target,index=False)
    after=raw.stat(); assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    lp.save_json(AUD/'storetime_source_scan.json',{'source_rows':rows,'candidate_rows':len(merged),
        'source':'00_raw_readonly/labevents.csv.gz','source_size':after.st_size,'source_mtime_ns':after.st_mtime_ns,
        'cached_window_sha256':lp.sha(window_path),'output_sha256':lp.sha(target),'missing_storetime':int(merged.storetime.isna().sum()),
        'source_identity_numeric_charttime_matches':True,'seconds':time.perf_counter()-started,
        'time_definition_source':'https://mimic.mit.edu/docs/iv/modules/hosp/labevents.html'})
    print(json.dumps({'phase':'storetime_scan_complete','candidate_rows':len(merged),'missing_storetime':int(merged.storetime.isna().sum())}),flush=True)

def stop_record():
    run=ROOT/'06_runs/cxr_seed01_retry_freeze5'; manifest=run/'run_manifest.json'
    obj=json.loads(manifest.read_text(encoding='utf-8'))
    if obj['status']=='USER_STOPPED': return
    shutil.copy2(manifest,run/'run_manifest_before_user_stop.json')
    history=json.loads((run/'history.json').read_text(encoding='utf-8'))
    obj.update(status='USER_STOPPED',stop_reason='User superseded CXR trial with G3 repair and Labs-only retraining.',
        stop_recorded_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),completed_epochs=len(history),
        retained_artifacts={p.name:lp.sha(p) for p in [run/'history.json',run/'best.ckpt',run/'last.ckpt'] if p.exists()},
        final_evaluation_completed=False)
    lp.save_json(manifest,obj)
    print(json.dumps({'status':'USER_STOPPED','run':run.name,'completed_epochs':len(history)}),flush=True)

def build():
    if (OUT/'u07_manifest.json').exists(): raise FileExistsError('Repair already built')
    c,h,labs,ids=lp.context()
    base_hash=h
    approval=json.loads((AUD/'g3_exclusion_approval.json').read_text(encoding='utf-8'))
    assert approval['approved'] and approval['excluded_count']==3
    assert lp.sha(AUD/'g3_whole_labs_missing_admissions.csv')==approval['identified_exclusions_sha256'], 'Approved exclusion list changed'
    old=pd.read_parquet(ROOT/'03_processed/labs/v1/audit/labs_selected_harmonized.parquet')
    source=AUD/'labs_window_available_times.parquet'
    scan_meta=json.loads((AUD/'storetime_source_scan.json').read_text())
    assert lp.sha(source)==scan_meta['output_sha256']
    x,b=select_available(pd.read_parquet(source),c)
    keys=['hadm_id','itemid']
    assert not x.duplicated(['hadm_id','labevent_id']).any()
    assert not (x.source_hadm_id.notna() & x.source_hadm_id.ne(x.hadm_id)).any()
    assert len(old)==182449 and old[keys].duplicated().sum()==0
    b=b.merge(c[['sample_id','subject_id','hadm_id','split']],on=['subject_id','hadm_id'],validate='many_to_one')
    excluded=c[~c.hadm_id.isin(b.hadm_id)].copy()
    previously_identified=pd.read_csv(AUD/'g3_whole_labs_missing_admissions.csv')
    assert set(excluded.sample_id)==set(previously_identified.sample_id) and len(excluded)==3
    assert excluded.split.eq('train').all() and excluded.hospital_expire_flag.eq(0).all()
    excluded['exclusion_reason']='All 50 Labs unavailable at unchanged prediction anchor; user approved exclusion.'
    lp.csv(REV/'cohort_exclusions.csv',excluded)
    oldw=old.merge(x[['hadm_id','labevent_id','storetime','analysis_anchor']],on=['hadm_id','labevent_id'],validate='one_to_one')
    bad=oldw.storetime.isna() | oldw.storetime.gt(oldw.analysis_anchor) | oldw.charttime.gt(oldw.analysis_anchor)
    changed=oldw[keys+['sample_id','split','labevent_id','charttime','storetime','harmonized_value','analysis_anchor']].merge(
        b[keys+['labevent_id','charttime','storetime','harmonized_value']],on=keys,how='left',suffixes=('_old','_new'),validate='one_to_one')
    changed=changed[changed.labevent_id_old.ne(changed.labevent_id_new)].copy()
    assert set(map(tuple,changed[keys].to_numpy()))==set(map(tuple,oldw.loc[bad,keys].to_numpy()))
    changed['decision']=np.where(changed.labevent_id_new.notna(),'replace with earliest eligible result','internal missing: no result available at fixed anchor')
    changed['admission_excluded']=changed.sample_id.isin(excluded.sample_id)
    lp.csv(AUD/'g3_changed_values.csv',changed)
    c=c[~c.sample_id.isin(excluded.sample_id)].copy().reset_index(drop=True)
    assert len(c)==6085 and c.split.value_counts().to_dict()=={'train':5416,'validation':418,'test':251}
    counts=x.groupby(keys).size().rename('candidate_count')
    ec=x[x.eligible].groupby(keys).size().rename('eligible_candidate_count')
    b=b.merge(counts,on=keys).merge(ec,on=keys)
    b['selection_rule']=RULE;b['selection_rank']=1
    slots=c[['sample_id','subject_id','hadm_id','split']].merge(pd.DataFrame({'itemid':ids}),how='cross')
    log=slots.merge(b.drop(columns=['sample_id','subject_id','split']),on=keys,how='left',validate='one_to_one')
    log['candidate_count']=log.set_index(keys).index.map(counts).fillna(0).astype(int)
    log['eligible_candidate_count']=log.set_index(keys).index.map(ec).fillna(0).astype(int)
    log['decision']=np.where(log.labevent_id.notna(),'earliest available numeric result; equal charttime tie=min labevent_id','internal missing; train median later')
    log['selection_rule']=RULE
    lp.OUT=OUT;lp.AUD=AUD
    shutil.copy2(ROOT/'03_processed/labs/v1/labs_feature_dictionary.csv',OUT/'labs_feature_dictionary.csv')
    units=pd.read_csv(ROOT/'03_processed/labs/v1/labs_unit_conversion.csv',keep_default_na=False)
    selected_counts=b.groupby(['itemid','source_unit']).size()
    units['selected_primary_count']=[int(selected_counts.get((r.itemid,r.source_unit),0)) for r in units.itertuples()]
    lp.csv(OUT/'labs_unit_conversion.csv',units)
    np.testing.assert_allclose(x.harmonized_value,x.valuenum*x.multiplier+x.offset,rtol=0,atol=0)
    lp.csv(OUT/'labs_duplicate_log.csv',log)
    b.to_parquet(AUD/'labs_selected_harmonized.parquet',index=False)
    ti=REV/'labs_time_index.parquet';b.to_parquet(ti,index=False)
    revised=c.copy()
    g=b.groupby('hadm_id')
    revised['labs_feature_count']=revised.hadm_id.map(g.size()).fillna(0).astype(int)
    revised['labs_first_time']=revised.hadm_id.map(g.charttime.min())
    revised['labs_completion_time']=revised.hadm_id.map(g.charttime.max())
    revised['labs_unit_non_null_count']=revised.hadm_id.map(g.valueuom.count()).fillna(0).astype(int)
    revised['labs_available_time']=revised.hadm_id.map(g.storetime.max())
    revised['labs_index_path']=str(ti.relative_to(ROOT)).replace('\\','/')
    revised['labs_quality_pass']=revised.labs_feature_count.gt(0)
    assert revised.labs_quality_pass.all(), 'Entire Labs modality missing: stop for user decision'
    revised['labs_feature_revision']='v2_storetime'
    revised.to_parquet(REV/'cohort_index_v1.parquet',index=False)
    h=lp.sha(REV/'cohort_index_v1.parquet')
    assert revised.analysis_anchor.equals(c.analysis_anchor)
    lp.accept(49,h,['labs_feature_dictionary.csv'],revision='v2_storetime',features=50,
        decision='Previously accepted feature names, units, order and quantile recipe unchanged; dictionary reused byte-for-byte.')
    lp.accept(50,h,['labs_unit_conversion.csv'],revision='v2_storetime',unit_conflicts=0,
        decision='Accepted conversion coefficients unchanged; primary-selection counts updated after availability filtering.')
    lp.accept(51,h,['labs_duplicate_log.csv','audit/labs_selected_harmonized.parquet','audit/g3_changed_values.csv'],
        revision='v2_storetime',selection_rule=RULE,selected_values=len(b),changed_values=len(changed),
        replacements=int(changed.labevent_id_new.notna().sum()),new_internal_missing=int(changed.labevent_id_new.isna().sum()),
        approved_excluded_admissions=3,retained_anchors_and_labels_unchanged=True)
    # Reuse the previously implemented official NumPy/sklearn/SciPy train-only pipeline.
    for step in range(52,57):
        lp.previous(step,h)
        if step==56: lp.step56(revised,h,labs,ids,cohort_path=REV/'cohort_index_v1.parquet')
        else: getattr(lp,f'step{step}')(revised,h,labs,ids)
    assert b.storetime.notna().all() and b.storetime.le(b.analysis_anchor).all() and b.charttime.le(b.analysis_anchor).all()
    assert b.hours_from_admit.between(0,24).all()
    assert (pd.to_datetime(c.cxr_time)<=pd.to_datetime(c.analysis_anchor)).all()
    assert (pd.to_datetime(c.ecg_time)<=pd.to_datetime(c.analysis_anchor)).all()
    files=['labs_feature_dictionary.csv','labs_unit_conversion.csv','labs_duplicate_log.csv','labs_clipping.json',
        'labs_scaler.pkl','stats.json','labs_features_v1.parquet','labs_split_shift.csv','labs_loader_audit.log']
    summary={'status':'PASS','rule':RULE,'cohort_sha256':h,'admissions':len(c),'patients':int(c.subject_id.nunique()),
        'split_counts':{k:int(v) for k,v in c.split.value_counts().items()},'old_selected_values':len(old),
        'candidate_values':len(x),'ineligible_candidate_values':int((~x.eligible).sum()),
        'old_late_values':int(bad.sum()),'affected_admissions':int(changed.hadm_id.nunique()),
        'replacements':int(changed.labevent_id_new.notna().sum()),'new_internal_missing':int(changed.labevent_id_new.isna().sum()),
        'changed_by_split':{s:{'values':len(v),'admissions':int(v.hadm_id.nunique()),'replacements':int(v.labevent_id_new.notna().sum()),'new_missing':int(v.labevent_id_new.isna().sum())} for s,v in changed.groupby('split')},
        'selected_values':len(b),'late_selected_values_after':0,'unknown_selected_storetime_after':0,
        'post_anchor_cxr':0,'post_anchor_ecg':0,'all_missing_labs_admissions':0,
        'anchor_shifted':False,'admissions_removed':3,'patient_split_changed':False,'labels_changed':False,
        'original_admissions':6088,'base_cohort_sha256':base_hash,
        'new_internal_missing_retained':int((changed.labevent_id_new.isna() & ~changed.admission_excluded).sum()),
        'unavailable_values_in_excluded_admissions':int(changed.admission_excluded.sum()),
        'feature_dimension':100,'train_fit_admissions':int(c.split.eq('train').sum()),'validation_test_fit_admissions':0,
        'boundary_semantics':'available no later than anchor (<=), preserving the existing anchor; not strict <',
        'source_definition_url':'https://mimic.mit.edu/docs/iv/modules/hosp/labevents.html',
        'scope':'Fix observed Labs availability leakage with approved three-admission exclusion and fixed retained anchors; not a new clinical anchor design or prospective validation.'}
    lp.save_json(AUD/'g3_repair_acceptance.json',summary)
    lp.save_json(OUT/'u07_manifest.json',{'cohort_sha256':h,'revision':'v2_storetime','status':'COMPLETE',
        'required_outputs':{f:lp.sha(OUT/f) for f in files},'base_version':'03_processed/labs/v1',
        'source_hashes':{str(p.relative_to(ROOT)).replace('\\','/'):lp.sha(p) for p in [Path(__file__),ROOT/'src/data/labs_preprocessing.py']}})
    revision={'revision':'v2_storetime','base_cohort_sha256':base_hash,'labs_dir':str(OUT.relative_to(ROOT)).replace('\\','/'),
        'cohort_path':str((REV/'cohort_index_v1.parquet').relative_to(ROOT)).replace('\\','/'),
        'cohort_revision_sha256':lp.sha(REV/'cohort_index_v1.parquet'),
        'time_index_path':str(ti.relative_to(ROOT)).replace('\\','/'),'time_index_sha256':lp.sha(ti),
        'labs_manifest_sha256':lp.sha(OUT/'u07_manifest.json'),'acceptance_sha256':lp.sha(AUD/'g3_repair_acceptance.json'),
        'updated_base_columns':['labs_feature_count','labs_first_time','labs_completion_time','labs_unit_non_null_count','labs_index_path','labs_quality_pass'],
        'selection_rule':RULE,'excluded_sample_ids':excluded.sample_id.tolist(),
        'exclusions_path':str((REV/'cohort_exclusions.csv').relative_to(ROOT)).replace('\\','/'),
        'exclusions_sha256':lp.sha(REV/'cohort_exclusions.csv')}
    lp.save_json(OUT/'data_revision.json',revision)
    print(json.dumps({'phase':'G3_REPAIR_PASS',**summary}),flush=True)

def approve():
    target=AUD/'g3_exclusion_approval.json'
    if target.exists(): raise FileExistsError('Approval already recorded')
    backup=AUD/'pre_approval';backup.mkdir(exist_ok=True)
    for path in [OUT/'step49_acceptance.json',OUT/'step50_acceptance.json',OUT/'step51_failure.json',ROOT/'01_inventory/u09/g3_repair_status.json']:
        if path.exists():shutil.copy2(path,backup/path.name)
    lp.save_json(target,{'approved':True,'user_response':'同意','excluded_count':3,
        'scope':'Exclude only the three previously identified train admissions with all Labs unavailable; preserve raw data; retrain Labs-only with selected focal recipe.',
        'identified_exclusions_sha256':lp.sha(AUD/'g3_whole_labs_missing_admissions.csv'),
        'recorded_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
    lp.save_json(ROOT/'01_inventory/u09/g3_repair_status.json',{'status':'REBUILDING','approved_exclusions':3,'training_started':False})

def activate():
    revision=json.loads((OUT/'data_revision.json').read_text())
    assert json.loads((AUD/'g3_repair_acceptance.json').read_text())['status']=='PASS'
    pointer=ROOT/'05_configs/labs_data_revision.json'
    if pointer.exists():raise FileExistsError('Active revision already exists')
    lp.save_json(pointer,revision)
    lp.save_json(ROOT/'01_inventory/u09/g3_repair_status.json',{'status':'DATA_REPAIRED','approved_exclusions':3,
        'revision':'v2_storetime','cohort_sha256':revision['cohort_revision_sha256'],'training_started':False})
    print(json.dumps({'status':'ACTIVE_REVISION','cohort_sha256':revision['cohort_revision_sha256']}),flush=True)

def record_blocker():
    c=pd.read_parquet(ROOT/'02_cohort/cohort_index_v1.parquet')
    _,selected=select_available(pd.read_parquet(AUD/'labs_window_available_times.parquet'),c)
    lost=c[~c.hadm_id.isin(selected.hadm_id)].copy()
    assert len(lost)>0
    changes=pd.read_csv(AUD/'g3_changed_values.csv')
    lp.csv(AUD/'g3_whole_labs_missing_admissions.csv',lost[['sample_id','subject_id','hadm_id','split','hospital_expire_flag','analysis_anchor','labs_feature_count']])
    status={'status':'BLOCKED_USER_DECISION','step':51,'reason':'Strict availability filtering leaves entire Labs modality missing for some admissions.',
        'cohort_rows':len(c),'affected_admissions':int(changes.hadm_id.nunique()),'changed_values':len(changes),
        'replacement_values':int(changes.labevent_id_new.notna().sum()),'new_internal_missing_values':int(changes.labevent_id_new.isna().sum()),
        'whole_labs_missing_admissions':len(lost),'whole_missing_by_split':{k:int(v) for k,v in lost.split.value_counts().items()},
        'whole_missing_deaths':int(lost.hospital_expire_flag.sum()),'original_cohort_modified':False,
        'old_processed_features_modified':False,'active_revision_created':False,'stats_refitted':False,'training_started':False,
        'proposed_user_decision':'Exclude the three train admissions from the complete-modality reference cohort; preserve their raw data and exclusion reasons. Do not move anchor or represent fully missing Labs as observed.',
        'source_rule':RULE,'updated_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    lp.save_json(OUT/'step51_failure.json',status)
    lp.save_json(ROOT/'01_inventory/u09/g3_repair_status.json',status)
    print(json.dumps(status,ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['scan','stop-record','build','record-blocker','approve','activate'])
    args=parser.parse_args()
    {'scan':scan,'stop-record':stop_record,'build':build,'record-blocker':record_blocker,'approve':approve,'activate':activate}[args.action]()
