"""Publish the approved quality revision, preserving pre-revision artifacts."""
from pathlib import Path
import sys, json, shutil
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
sys.path.insert(0,str(ROOT/'src/data'))
from ecg_reader import digest, save_json, save_csv, COHORT_HASH
from build_temporal_cohort import build_anchor_definition
from resume_temporal_cohort import build_temporal_leakage_report
OUT=ROOT/'03_processed/ecg/v1'; WORK=OUT/'quality_resolution'; C=ROOT/'02_cohort'; X=ROOT/'03_processed/cxr/v1'
REV='v1_ecg_quality_r1'
ORIGINAL_COHORT_SHA='47051f76938ace1d9088bd0317b94b704cef57d0b8d9bbe0bab08e5ab7c2b0b8'

def backup(folder):
    archive=folder/'history/pre_ecg_quality_20260906'
    archive.mkdir(parents=True,exist_ok=False)
    bound={}
    for path in folder.iterdir():
        if path.is_file() and path.suffix not in ('.npy','.docx'):
            shutil.copy2(path,archive/path.name)
            bound[path.name]=digest(archive/path.name)
    save_json(archive/'snapshot_manifest.json',bound)
    return archive

def main():
    summary=json.loads((WORK/'reselection_summary.json').read_text())
    assert summary['status']=='PASS'
    assert digest(WORK/'ecg_reselection_log.csv')==summary['reselection_log_sha256']
    old=pd.read_parquet(C/'cohort_index_v1.parquet')
    assert digest(C/'cohort_index_v1.parquet')==ORIGINAL_COHORT_SHA, 'Revision already published or unexpected input; do not overwrite'
    d=pd.read_csv(WORK/'ecg_reselection_log.csv')
    removed=set(d.loc[d.action.ne('replace'),'sample_id'])
    c=old[~old.sample_id.isin(removed)].copy()
    for rr in d[d.action.eq('replace')].itertuples(index=False):
        sel=c.sample_id.eq(rr.sample_id)
        c.loc[sel,'ecg_study_id']=int(rr.selected_ecg_study_id)
        c.loc[sel,'ecg_path']=rr.selected_ecg_path
        c.loc[sel,'ecg_time']=pd.Timestamp(rr.selected_ecg_time)
        c.loc[sel,'ecg_hours_from_admit']=rr.selected_hours_from_admit
    new_anchor=c[['ecg_time','labs_completion_time','cxr_time']].apply(pd.to_datetime).max(axis=1)
    assert new_anchor.eq(pd.to_datetime(c.analysis_anchor)).all()
    assert c.groupby('subject_id').split.nunique().eq(1).all()
    assert c.sample_id.is_unique and c.ecg_path.is_unique and c.ecg_study_id.is_unique
    assert c.ecg_hours_from_admit.between(0,24).all()
    assert new_anchor.lt(pd.to_datetime(c.dischtime)).all()
    unchanged=['subject_id','hadm_id','split','hospital_expire_flag','cxr_path','labs_key','analysis_anchor']
    pd.testing.assert_frame_equal(c[unchanged],old.loc[c.index,unchanged])
    c['cohort_version']=REV; c['ecg_quality_pass']=True
    c=c.reset_index(drop=True)
    # Preserve all previous metadata, acceptance records and the old frozen cohort.
    backups={str(folder.relative_to(ROOT)):str(backup(folder).relative_to(ROOT)) for folder in (C,OUT,X)}
    srcbackup=OUT/'history/pre_ecg_quality_20260906/source_code'; srcbackup.mkdir()
    for folder,patterns in ((ROOT/'src/data',['ecg*.py','cxr_statistics.py','audit_cxr_loader.py']), (ROOT/'tests',['test_ecg*.py'])):
        for pat in patterns:
            for p in folder.glob(pat): shutil.copy2(p,srcbackup/p.name)
    selection=pd.read_csv(C/'selection_log.csv',low_memory=False)
    ecg=pd.read_csv(C/'ecg_time_index.csv',parse_dates=['ecg_time'])
    for rr in d.itertuples(index=False):
        si=selection.hadm_id.eq(rr.hadm_id)&selection.modality.eq('ECG')
        ei=ecg.hadm_id.eq(rr.hadm_id)
        selection.loc[si,'quality_check_stage']='U06 physical signal quality checked; '+REV
        selection.loc[si,'eligible_candidate_count']=int(rr.qualified_candidate_count)
        selection.loc[si,'selection_rule']='earliest ECG passing physical signal quality in 0-24h; no imputation'
        selection.loc[si,'selection_issue']=rr.reason
        if rr.action=='replace':
            for field,value in {'selected_record_id':int(rr.selected_ecg_study_id),'selected_study_id':int(rr.selected_ecg_study_id),'record_time':rr.selected_ecg_time,'selected_path':rr.selected_ecg_path,'hours_from_admit':rr.selected_hours_from_admit,'selection_changed_from_raw_earliest':1}.items():
                selection.loc[si,field]=value
            selection.loc[si,'official_match']=pd.to_numeric(selection.loc[si,'official_selected_record_id'],errors='coerce').eq(rr.selected_ecg_study_id)
            for field,value in {'ecg_study_id':int(rr.selected_ecg_study_id),'ecg_path':rr.selected_ecg_path,'ecg_time':pd.Timestamp(rr.selected_ecg_time),'hours_from_admit':rr.selected_hours_from_admit,'eligible_candidate_count':int(rr.qualified_candidate_count),'selection_rule':'earliest ECG passing physical signal quality in 0-24h'}.items():
                ecg.loc[ei,field]=value
        else:
            selection.loc[si,'is_primary']=0
            selection.loc[si,['selected_record_id','selected_study_id','record_time','selected_path','hours_from_admit']]=None
            selection.loc[si,'official_match']=False
            ecg=ecg[~ei].copy()
    save_csv(C/'selection_log.csv',selection); save_csv(C/'ecg_time_index.csv',ecg)
    exclusion=pd.read_csv(C/'exclusion_log.csv',low_memory=False)
    er=exclusion.sample_id.isin(removed)
    assert exclusion.loc[er,'included'].all()
    exclusion.loc[er,'included']=False; exclusion.loc[er,'quality_failure']=True
    exclusion.loc[er,'exclusion_reasons']='ECG_QUALITY_NO_QUALIFIED_RECORD_0_24H'
    exclusion.loc[er,'primary_exclusion_reason']='ECG_QUALITY_NO_QUALIFIED_RECORD_0_24H'
    exclusion['ecg_quality_resolution']=exclusion.sample_id.map(d.set_index('sample_id').action).fillna('not_changed')
    save_csv(C/'exclusion_log.csv',exclusion)
    flow=pd.read_csv(C/'cohort_flow.csv')
    fi=flow.stage.eq('quality_failure')
    flow.loc[fi,'excluded_at_stage']=len(removed); flow.loc[fi,'remaining_count']=len(c)
    flow.loc[fi,'criterion']='ECG_QUALITY_NO_QUALIFIED_RECORD_0_24H'
    flow.loc[flow.stage.eq('final_frozen_cohort'),['entered_count','remaining_count']]=len(c)
    assert int(flow.excluded_at_stage.sum())+len(c)==int(flow.iloc[0].entered_count)
    assert int(exclusion.included.sum())==len(c)
    save_csv(C/'cohort_flow.csv',flow)
    # Keep the 0-24h lab values and CXR selections unchanged; refresh eligibility/anchor bookkeeping.
    labs=pd.read_parquet(C/'labs_time_index.parquet')
    labs['charttime']=pd.to_datetime(labs.charttime)
    cxr=pd.read_csv(C/'cxr_time_index.csv',parse_dates=['cxr_time'])
    master=pd.read_parquet(C/'master_index_v0.parquet')
    definition,anchor=build_anchor_definition(master,ecg,labs,cxr)
    definition['version']=REV; definition['final_main_analysis_count']=len(c)
    (C/'anchor_definition.yaml').write_text(yaml.safe_dump(definition,sort_keys=False,allow_unicode=True),encoding='utf-8')
    leakage=build_temporal_leakage_report(anchor[anchor.hadm_id.isin(c.hadm_id)].copy(),labs)
    save_csv(C/'temporal_leakage_report.csv',leakage)
    c.to_parquet(C/'cohort_index_v1.parquet',index=False)
    sha=digest(C/'cohort_index_v1.parquet')
    (C/'cohort_index_v1.sha256').write_text(sha+'  cohort_index_v1.parquet\n',encoding='ascii')
    old_manifest=json.loads((OUT/'ecg_source_manifest.json').read_text())
    files={z['path']:z for z in old_manifest['files']}
    new_manifest=json.loads((WORK/'candidate_source_manifest.json').read_text())
    source_files={z['relative_path']:z for z in new_manifest['files']}
    for path in c.ecg_path:
        for ext in ('.hea','.dat'):
            rel=path+ext
            if rel not in files:
                z=source_files['source_wfdb/'+rel]
                source=WORK/'source_wfdb'/rel; dest=OUT/'source_wfdb'/rel
                dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists(): assert digest(dest)==z['sha256']
                else: shutil.copy2(source,dest)
                assert digest(dest)==z['sha256']
                files[rel]=dict(path=rel,archive_member=z['archive_member'],bytes=z['bytes'],sha256=z['sha256'])
    desired={path+ext for path in c.ecg_path for ext in ('.hea','.dat')}
    old_manifest.update(cohort_sha256=sha,admissions=len(c),unique_records=c.ecg_path.nunique(),files=[files[p] for p in sorted(desired)],quality_revision=REV)
    save_json(OUT/'ecg_source_manifest.json',old_manifest)
    # CXR tensors are immutable and still indexed by their original processed_row.
    for name in ['cxr_processed_index.csv','cxr_source_mapping.csv','cxr_quality_flags.csv']:
        a=pd.read_csv(X/name)
        a=a.set_index('sample_id').loc[c.sample_id].reset_index()
        a['cohort_version']=REV; a['cohort_sha256']=sha
        save_csv(X/name,a)
    gate=json.loads((X/'step38_acceptance.json').read_text())
    gate.update(rows=len(c),indexed_rows=len(c),cohort_sha256=sha,counts=c.groupby('split').size().to_dict(),quality_revision=REV,
        tensor_cache_policy='Original tensor rows retained; processed_row explicitly maps revised cohort to immutable cache')
    save_json(X/'step38_acceptance.json',gate)
    # Original U03 split assignment manifest remains unchanged; provide the final analysis subset explicitly.
    split={s:dict(count=len(g),subject_ids=sorted(g.subject_id.unique().tolist()),hadm_ids=g.hadm_id.tolist(),sample_ids=g.sample_id.tolist(),positive_count=int(g.hospital_expire_flag.sum())) for s,g in c.groupby('split')}
    save_json(C/'analysis_split_manifest.json',dict(cohort_sha256=sha,version=REV,original_assignment_manifest_sha256=digest(C/'split_manifest_v1.json'),splits=split))
    comparison=[]
    for s,g in old.groupby('split'):
        new=c[c.split.eq(s)]; excluded=g[g.sample_id.isin(removed)]
        comparison.append(dict(split=s,before=len(g),after=len(new),replaced=int(((d.split==s)&(d.action=='replace')).sum()),excluded=len(excluded),excluded_percent=100*len(excluded)/len(g),positive_before=int(g.hospital_expire_flag.sum()),positive_after=int(new.hospital_expire_flag.sum()),positive_excluded=int(excluded.hospital_expire_flag.sum()),mortality_rate_before=float(g.hospital_expire_flag.mean()),mortality_rate_after=float(new.hospital_expire_flag.mean())))
    save_csv(WORK/'cohort_revision_split_summary.csv',pd.DataFrame(comparison))
    result=dict(status='PASS',version=REV,original_rows=len(old),revised_rows=len(c),patients=c.subject_id.nunique(),replaced=int(d.action.eq('replace').sum()),excluded=len(removed),
        original_cohort_sha256=ORIGINAL_COHORT_SHA,cohort_sha256=sha,source_manifest_sha256=digest(OUT/'ecg_source_manifest.json'),anchor_changed_count=0,
        split_assignment_changed_count=0,patient_overlap_count=0,duplicate_ecg_count=0,backups=backups,split_summary=comparison,policy=json.loads((WORK/'quality_policy.json').read_text()))
    save_json(C/'cohort_revision_manifest.json',result)
    problem_path=OUT/'step41_problem.json'
    if problem_path.exists():
        problem=json.loads(problem_path.read_text(encoding='utf-8'))
        problem['historical_status']=problem['status']
        problem['status']='RESOLVED_BY_USER_APPROVED_QUALITY_REVISION'
        problem['resolution']=d.set_index('sample_id').loc[problem['sample_id']].action
        problem['full_cohort_signal_quality_audit_performed']=True
        problem['resolution_manifest']='02_cohort/cohort_revision_manifest.json'
        problem['decision']='User approved ECG quality reselection and exclusion; preserve old source and old cohort snapshot.'
        save_json(problem_path,problem)
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__': main()
