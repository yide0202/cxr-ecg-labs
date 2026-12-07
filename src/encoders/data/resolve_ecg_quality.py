"""User-approved ECG quality reselection, using unmodified original WFDB bytes."""
from pathlib import Path
import sys, json, re, tarfile, time, shutil, hashlib, gzip
import numpy as np
import pandas as pd

ROOT=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
sys.path.insert(0,str(ROOT/'src/data'))
from ecg_reader import digest, save_json, save_csv, HashingInput, load_cohort
from ecg_preprocessing import mapping, reorder, fixed_length, quality_metrics, ORDER
import wfdb
from isal import igzip
OUT=ROOT/'03_processed/ecg/v1'
WORK=OUT/'quality_resolution'
ARCHIVE=ROOT/'00_raw_readonly/mimic-iv-ecg-1.0.tar.gz'
_hash_inventory=pd.read_csv(ROOT/'01_inventory/raw_hashes.csv')
EXPECTED=_hash_inventory.loc[_hash_inventory.relative_path.eq(ARCHIVE.name),'sha256'].item()
assert EXPECTED==json.loads((OUT/'ecg_source_manifest.json').read_text())['archive_sha256']
ORIGINAL_COHORT_SHA='47051f76938ace1d9088bd0317b94b704cef57d0b8d9bbe0bab08e5ab7c2b0b8'

class ArchiveInput(HashingInput):
    def readinto(self,buffer):
        data=self.read(len(buffer))
        buffer[:len(data)]=data
        return len(data)

def targets():
    cohort_path=ROOT/'02_cohort/cohort_index_v1.parquet'
    quality_path=OUT/'ecg_quality_flags.csv'
    snapshot=ROOT/'02_cohort/history/pre_ecg_quality_20260906/cohort_index_v1.parquet'
    if snapshot.exists():
        cohort_path=snapshot
        quality_path=OUT/'history/pre_ecg_quality_20260906/ecg_quality_flags.csv'
    assert digest(cohort_path)==ORIGINAL_COHORT_SHA
    c=pd.read_parquet(cohort_path)
    q=pd.read_csv(quality_path)
    assert c.sample_id.tolist()==q.sample_id.tolist()
    return c,q,c[q.nan_inf | q.all_zero].copy()

def extract():
    WORK.mkdir(exist_ok=True)
    c,q,bad=targets()
    save_csv(WORK/'affected_admissions.csv',bad)
    subjects=set(bad.subject_id.astype(int))
    cache=WORK/'source_wfdb'
    cache.mkdir(exist_ok=True)
    print(f'TARGETS admissions={len(bad)} patients={len(subjects)}',flush=True)
    manifest=WORK/'candidate_source_manifest.json'
    if manifest.exists():
        m=json.loads(manifest.read_text())
        assert m['archive_sha256']==EXPECTED and m['original_cohort_sha256']==ORIGINAL_COHORT_SHA
        assert all(digest(WORK/x['relative_path'])==x['sha256'] for x in m['files'])
        print('CANDIDATE_SOURCE_CACHE_VERIFIED',flush=True)
        return
    start=last=time.perf_counter(); files=[]; n=0; seen=set()
    before=ARCHIVE.stat()
    with ARCHIVE.open('rb') as raw:
        src=ArchiveInput(raw)
        with igzip.IGzipFile(fileobj=src,mode='rb') as gz, tarfile.open(fileobj=gz,mode='r|',bufsize=64*1024) as tar:
            for member in tar:
                n+=1
                if n%512==0: tar.members.clear()
                rel=member.name.removeprefix('mimic-iv-ecg-1.0/')
                match=re.fullmatch(r'files/p\d{4}/p(\d{8})/s\d{8}/\d{8}\.(hea|dat)',rel)
                take=(match and int(match[1]) in subjects) or rel=='record_list.csv'
                if take:
                    if not member.isfile() or member.size>128*1024*1024 or member.name in seen:
                        raise ValueError('Unexpected target archive member')
                    seen.add(member.name)
                    dest=(cache/rel) if match else (WORK/'record_list.csv')
                    assert dest.resolve().is_relative_to(WORK.resolve())
                    if shutil.disk_usage(WORK).free-member.size<30*1024**3: raise RuntimeError('Disk headroom below 30 GiB')
                    payload=tar.extractfile(member).read()
                    assert len(payload)==member.size
                    sha=hashlib.sha256(payload).hexdigest()
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    if dest.exists(): assert digest(dest)==sha
                    else:
                        with dest.open('xb') as f: f.write(payload)
                    files.append(dict(relative_path=str(dest.relative_to(WORK)).replace('\\','/'),archive_member=member.name,bytes=member.size,sha256=sha))
                now=time.perf_counter()
                if now-last>=20:
                    print(json.dumps(dict(members=n,files=len(files),compressed_GiB=round(src.count/1024**3,2),seconds=round(now-start,1))),flush=True)
                    last=now
        while src.read(8*1024*1024): pass
        actual=src.sha.hexdigest()
    after=ARCHIVE.stat()
    save_json(WORK/'archive_extraction_check.json',dict(actual_sha256=actual,expected_sha256=EXPECTED,bytes_read=src.count,
        expected_bytes=before.st_size,stat_unchanged=(before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),
        matched=actual==EXPECTED,decoder='python-isal 1.8.0 gzip-compatible',files=len(files)))
    assert actual==EXPECTED and (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    assert (WORK/'record_list.csv').is_file()
    save_json(manifest,dict(status='PASS',archive_sha256=actual,original_cohort_sha256=ORIGINAL_COHORT_SHA,members=n,files=files,seconds=time.perf_counter()-start))
    print(f'EXTRACTION_PASS files={len(files)} archive_unchanged=True',flush=True)

POLICY={
    'version':'ecg_quality_reselection_r1',
    'authorization':'User approved earliest qualified ECG within same admission 0-24h, otherwise exclude admission from complete main analysis.',
    'hard_rejection':['any NaN or Inf','any entire 10-second lead physically zero','invalid 12-lead mapping or units or sample rate or length'],
    'partial_zero_lead_basis':'Conservative complete-12-lead requirement, separate from official Symile whole-record-zero criterion.',
    'screen_only':['nonzero near-constant','partial flatline','extreme amplitude','suspected saturation'],
    'window':'0 <= ECG time - admission time <= 24 hours',
    'tie_break':'ECG time then original record_list.csv row order',
    'imputation':False,'amplitude_clipping':False,'lead_synthesis':False,
    'selection_uses_outcome':False,'patient_split_reassignment':False,
    'official_reference':'https://physionet.org/content/symile-mimic/1.0.0/'
}

def evaluate():
    c,q,bad=targets()
    m=json.loads((WORK/'candidate_source_manifest.json').read_text())
    assert m['status']=='PASS' and m['archive_sha256']==EXPECTED
    save_json(WORK/'quality_policy.json',POLICY)
    file_index={x['relative_path']:x for x in m['files']}
    assert digest(WORK/'record_list.csv')==file_index['record_list.csv']['sha256']
    rec=pd.read_csv(WORK/'record_list.csv',parse_dates=['ecg_time'])
    rec['source_row']=np.arange(len(rec))
    rec=rec[rec.subject_id.isin(bad.subject_id)]
    candidates=[]; decisions=[]
    for admission in bad.itertuples(index=False):
        cand=rec[rec.subject_id.eq(admission.subject_id)].copy()
        cand['hours_from_admit']=(cand.ecg_time-pd.Timestamp(admission.admittime)).dt.total_seconds()/3600
        cand=cand[cand.hours_from_admit.between(0,24,inclusive='both')].sort_values(['ecg_time','source_row'],kind='stable')
        assert str(admission.ecg_path) in set(cand.path)
        valid=[]
        for rr in cand.itertuples(index=False):
            base=WORK/'source_wfdb'/rr.path
            for ext in ('.hea','.dat'):
                rel='source_wfdb/'+rr.path+ext
                if rel not in file_index: raise FileNotFoundError('Candidate file missing: '+rel)
                assert digest(WORK/rel)==file_index[rel]['sha256']
            h=wfdb.rdheader(str(base))
            assert h.record_name==str(rr.study_id)
            assert set(h.file_name)=={str(rr.study_id)+'.dat'}
            assert [int(z.split(':')[1]) for z in h.comments if z.startswith('<subject_id>:')]==[int(admission.subject_id)]
            assert pd.Timestamp(h.base_datetime)==rr.ecg_time
            perm,missing,duplicate,unknown=mapping(h.sig_name)
            reasons=[]; details=[]; nan=inf=zero=0
            if missing or duplicate or unknown: reasons.append('INVALID_LEAD_MAPPING')
            if h.fs!=500 or h.sig_len!=5000 or h.n_sig!=12: reasons.append('INVALID_FS_SHAPE')
            if set(h.units)!={'mV'}: reasons.append('INVALID_UNITS')
            if not reasons:
                r=wfdb.rdrecord(str(base),physical=True,return_res=32)
                x=reorder(r)
                assert x.shape==(12,5000)
                nan=int(np.isnan(x).sum()); inf=int(np.isinf(x).sum())
                zero=int(np.all(np.isfinite(x)&(x==0),axis=1).sum())
                if nan or inf: reasons.append('NONFINITE_SIGNAL')
                if zero: reasons.append('ENTIRE_ZERO_LEAD')
                details=quality_metrics(x,r.fs,[r.adc_gain[j] for j in perm])
            flag_names=sorted({k for d in details for k,v in d['flags'].items() if v})
            result=dict(sample_id=admission.sample_id,subject_id=int(admission.subject_id),hadm_id=int(admission.hadm_id),split=admission.split,
                ecg_study_id=int(rr.study_id),ecg_path=rr.path,ecg_time=str(rr.ecg_time),hours_from_admit=rr.hours_from_admit,
                source_row=int(rr.source_row),qualified=not reasons,rejection_reasons=';'.join(reasons),nan_count=nan,inf_count=inf,
                entire_zero_lead_count=zero,screening_flags=';'.join(flag_names),lead_details=json.dumps(details,allow_nan=False,separators=(',',':')))
            candidates.append(result)
            if not reasons: valid.append(result)
        chosen=valid[0] if valid else None
        if chosen and chosen['ecg_path']==admission.ecg_path: raise AssertionError('Original flagged signal unexpectedly passes')
        decisions.append(dict(sample_id=admission.sample_id,subject_id=int(admission.subject_id),hadm_id=int(admission.hadm_id),split=admission.split,
            original_ecg_study_id=int(admission.ecg_study_id),original_ecg_path=admission.ecg_path,original_ecg_time=str(admission.ecg_time),
            window_candidate_count=len(cand),qualified_candidate_count=len(valid),action='replace' if chosen else 'exclude_admission_from_main_analysis',
            selected_ecg_study_id=chosen['ecg_study_id'] if chosen else None,selected_ecg_path=chosen['ecg_path'] if chosen else None,
            selected_ecg_time=chosen['ecg_time'] if chosen else None,selected_hours_from_admit=chosen['hours_from_admit'] if chosen else None,
            reason='EARLIEST_QUALIFIED_ECG_0_24H' if chosen else 'NO_QUALIFIED_ECG_0_24H_AFTER_SIGNAL_QUALITY'))
    audit=pd.DataFrame(candidates); d=pd.DataFrame(decisions)
    save_csv(WORK/'ecg_candidate_quality_audit.csv',audit)
    save_csv(WORK/'ecg_reselection_log.csv',d)
    result=dict(status='PASS',affected_admissions=len(d),candidate_records=len(audit),replaced=int(d.action.eq('replace').sum()),
        excluded=int(d.action.ne('replace').sum()),by_split={f'{a}/{b}':int(v) for (a,b),v in d.groupby(['split','action']).size().items()})
    result['candidate_audit_sha256']=digest(WORK/'ecg_candidate_quality_audit.csv')
    result['reselection_log_sha256']=digest(WORK/'ecg_reselection_log.csv')
    save_json(WORK/'reselection_summary.json',result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['extract','evaluate'],default='extract',nargs='?')
    a=p.parse_args(); {'extract':extract,'evaluate':evaluate}[a.action]()
