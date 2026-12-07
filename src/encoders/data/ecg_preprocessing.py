"""Topic_02_02 U06 steps42-44. Original WFDB values; no signal repair."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import time
import uuid
from pathlib import Path
import numpy as np
import pandas as pd
from ecg_reader import ECGReader, ROOT, COHORT_HASH, digest, save_json, save_csv
from ecg_batch_read import ordered_prefetch

ORDER = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
ALIASES = {x.upper(): x for x in ORDER}
VERSION = 'ecg_wfdb_v1'
OUT = ROOT / '03_processed/ecg/v1'

def mapping(names):
    canonical = [ALIASES.get(str(x).strip().upper()) for x in names]
    unknown = [str(x) for x, c in zip(names, canonical) if c is None]
    duplicate = [x for x, n in Counter(canonical).items() if x is not None and n > 1]
    missing = [x for x in ORDER if x not in canonical]
    permutation = [canonical.index(x) if x in canonical else None for x in ORDER]
    return permutation, missing, duplicate, unknown

def reorder(record, digital=False):
    permutation, missing, duplicate, unknown = mapping(record.sig_name)
    if duplicate or unknown or missing:
        raise ValueError('Unresolved lead mapping; no implicit lead synthesis')
    values = record.d_signal if digital else record.p_signal
    return values[:, permutation].T.copy()

def require_previous(step):
    p = OUT / f'step{step}_acceptance.json'
    value = json.loads(p.read_text(encoding='utf-8'))
    if value['status'] != 'PASS' or value.get('cohort_sha256') != COHORT_HASH:
        raise ValueError(f'Step{step} has not passed on this cohort')
    if step == 41:
        bindings = value['bound_sha256']
        paths = {'source_manifest':OUT/'ecg_source_manifest.json',
                 'reader_source':Path(__file__).with_name('ecg_reader.py'),
                 'reader_tests':ROOT/'tests/test_ecg_reader.py',
                 'reader_test_csv':OUT/'ecg_reader_test.csv'}
    else:
        bindings = value['output_sha256']
        paths = {name:OUT/name for name in bindings}
    if any(digest(paths[name]) != sha for name,sha in bindings.items()):
        raise ValueError(f'Step{step} artifacts changed after acceptance')
    return value

def begin(step):
    run = {'step':step, 'run_id':uuid.uuid4().hex, 'started_at':datetime.now(timezone.utc).isoformat(),
           'cohort_sha256':COHORT_HASH, 'status':'RUNNING'}
    save_json(OUT/f'step{step}_acceptance.json',run)
    return run

def finish(run, files, **fields):
    run.update(fields)
    run['completed_at'] = datetime.now(timezone.utc).isoformat()
    run['implementation_sha256'] = digest(Path(__file__))
    run['output_sha256'] = {name:digest(OUT/name) for name in files}
    save_json(OUT/f"step{run['step']}_acceptance.json",run)
    print(json.dumps(run,ensure_ascii=False),flush=True)

def update_status(step, **kwargs):
    value = {'unit':'U06','status':f'COMPLETED_THROUGH_STEP{step}',
             'completed_steps':list(range(41,step+1)), 'steps_not_started':list(range(step+1,49)),
             'cohort_sha256':COHORT_HASH, 'original_archive_modified':False,
             'frozen_cohort_modified':True,'old_cohort_preserved':True,'quality_revision':'v1_ecg_quality_r1','nan_imputation_performed':False,
             'completion_word_report_created':False}
    value.update(kwargs)
    save_json(OUT/'u06_status.json',value)

def step42():
    require_previous(41)
    run=begin(42)
    reader=ECGReader()
    rows=[]
    permutations={}
    for i,row in enumerate(reader.rows):
        h=reader.read_header(i)
        perm,missing,duplicate,unknown=mapping(h.sig_name)
        permutations[json.dumps(h.sig_name)] = perm
        rows.append({'sample_id':row['sample_id'],'subject_id':row['subject_id'],
                     'hadm_id':row['hadm_id'],'split':row['split'],'ecg_path':row['ecg_path'],
                     'source_leads':json.dumps(h.sig_name),'target_leads':json.dumps(ORDER),
                     'source_indices_in_target_order':json.dumps(perm),
                     'missing_leads':json.dumps(missing),'duplicate_leads':json.dumps(duplicate),
                     'unknown_leads':json.dumps(unknown),'missing_count':len(missing),
                     'duplicate_count':len(duplicate),'unknown_count':len(unknown),
                     'mapping_status':'PASS' if not (missing or duplicate or unknown) else 'REVIEW_REQUIRED',
                     'sampling_rate_hz':h.fs,'source_length':h.sig_len,'units':json.dumps(h.units),
                     'format':json.dumps(h.fmt),'processing_version':VERSION})
        if (i+1)%1000==0: print(f'STEP42 headers={i+1}/{len(reader)}',flush=True)
    frame=pd.DataFrame(rows)
    save_csv(OUT/'ecg_lead_audit.csv',frame)
    save_json(OUT/'lead_mapping.json', {'processing_version':VERSION,'canonical_order':ORDER,
        'normalization':'strip surrounding whitespace; case-insensitive exact standard lead name only',
        'aliases':ALIASES,'observed_source_to_target_indices':permutations,
        'missing_lead_policy':'mark and stop for decision; no invented waveform',
        'duplicate_unknown_policy':'stop; do not silently select/drop leads'})
    bad=int(frame.mapping_status.ne('PASS').sum())
    finish(run,['lead_mapping.json','ecg_lead_audit.csv'],status='PASS' if bad==0 else 'FAIL',
           rows=len(frame),missing_records=int(frame.missing_count.gt(0).sum()),
           duplicate_records=int(frame.duplicate_count.gt(0).sum()),
           unknown_records=int(frame.unknown_count.gt(0).sum()),
           sampling_rate_counts=frame.sampling_rate_hz.value_counts().to_dict(),
           length_counts=frame.source_length.value_counts().to_dict(),
           canonical_order=ORDER)
    if bad: raise ValueError('Step42 has unresolved leads')
    update_status(42)


def fixed_length(values, fs, target=5000):
    if fs != 500:
        raise ValueError('Unexpected sampling rate; no unapproved resampling')
    if values.ndim != 2 or values.shape[0] != 12 or values.shape[1] == 0:
        raise ValueError('Invalid ECG shape before length normalization')
    n=values.shape[1]
    if n >= target:
        return values[:,:target].copy(), max(n-target,0), 0
    return np.pad(values,((0,0),(0,target-n)),mode='constant',constant_values=0),0,target-n

def step43():
    require_previous(42)
    run=begin(43)
    reader=ECGReader()
    rows=[]
    for i,row in enumerate(reader.rows):
        record=reader.read(i)
        mapped=reorder(record)
        values,cropped,padded=fixed_length(mapped,record.fs)
        assert values.shape==(12,5000)
        assert np.array_equal(values[:,:min(mapped.shape[1],5000)],mapped[:,:5000],equal_nan=True)
        rows.append({'sample_id':row['sample_id'],'subject_id':row['subject_id'],
                     'hadm_id':row['hadm_id'],'split':row['split'],'ecg_path':row['ecg_path'],
                     'sampling_rate_hz':record.fs,'original_length':record.sig_len,
                     'target_length':5000,'output_shape':'12x5000','cropped_points_per_lead':cropped,
                     'padded_points_per_lead':padded,'action':'crop_tail' if cropped else 'right_zero_pad' if padded else 'unchanged',
                     'processing_version':VERSION})
        if (i+1)%1000==0: print(f'STEP43 waveforms={i+1}/{len(reader)}',flush=True)
    frame=pd.DataFrame(rows)
    save_csv(OUT/'ecg_length_log.csv',frame)
    finish(run,['ecg_length_log.csv'],status='PASS',rows=len(frame),output_shape=[12,5000],
           crop_rule='retain first 5000 points; truncate tail only',
           pad_rule='right-pad physical zero; report every padded point; never fill internal missing samples',
           cropped_records=int(frame.cropped_points_per_lead.gt(0).sum()),
           padded_records=int(frame.padded_points_per_lead.gt(0).sum()),
           unchanged_records=int(frame.action.eq('unchanged').sum()),signal_values_repaired=False)
    update_status(43)


# Step44 screening rules, not clinical quality labels and not automatic exclusion.
# Flatline/sustained amplitude: Langley et al., CinC 2011, 38:281-284.
# Raw high-amplitude threshold: Chudacek et al., CinC 2011 Rule III (3.75 mV).
QUALITY_RULES = {
    'version':'u06_quality_screen_v1',
    'scope':'unfiltered physical mV; deterministic screening only; no clinical quality ground truth',
    'all_zero':'all 5000 finite values in a lead equal physical zero',
    'near_constant':'all points finite and full-lead peak-to-peak <= one ADC quantization step from header gain',
    'flatline_min_seconds':1.0,
    'extreme_abs_mV':3.75,
    'sustained_amplitude_abs_mV':2.0,
    'sustained_amplitude_duration_seconds_exclusive':0.2,
    'saturation_label':'suspected saturation from sustained amplitude, not proof of hardware clipping',
    'nonfinite':'any NaN or Inf; preserve exact intervals in quality flags',
    'reference_flat_saturation':'https://physionet.org/files/challenge-2011/1.0.0/papers/0281.pdf',
    'reference_high_amplitude':'https://physionet.org/files/challenge-2011/1.0.0/sources/chudacv_at_fel.cvut.cz-ChallengeEntry.java',
    'implementation_note':'Transparent subset of published threshold rules, expressed in WFDB physical units; not the complete original classifier. Near-constant is an explicitly declared quantization-based engineering flag.',
    'decision':'flag only; no interpolation, clipping, filtering, exclusion or cohort change',
    'fit_scope':'no fitting on train/validation/test and no outcome labels used'
}

def intervals(mask):
    edges=np.diff(np.r_[False,np.asarray(mask,dtype=bool),False].astype(np.int8))
    return list(zip(np.flatnonzero(edges==1).tolist(),(np.flatnonzero(edges==-1)-1).tolist()))

def longest(mask):
    return max((b-a+1 for a,b in intervals(mask)),default=0)

def quality_metrics(values, fs, gains):
    details=[]
    for j,name in enumerate(ORDER):
        x=values[j]
        finite=np.isfinite(x)
        f=x[finite]
        nan=int(np.isnan(x).sum()); inf=int(np.isinf(x).sum())
        resolution=1.0/float(gains[j])
        ptp=float(np.ptp(f)) if f.size else None
        std=float(np.std(f,dtype=np.float64)) if f.size else None
        equal=np.isfinite(x[:-1]) & np.isfinite(x[1:]) & (x[:-1]==x[1:])
        constant=longest(equal)+1 if finite.any() else 0
        runs=intervals(~finite)
        sustained=longest(finite & (np.abs(x)>QUALITY_RULES['sustained_amplitude_abs_mV']))
        flags={
            'all_zero':bool(finite.all() and np.all(x==0)),
            'near_constant':bool(finite.all() and ptp <= resolution*(1+1e-6)),
            'flatline':bool(constant/fs>=QUALITY_RULES['flatline_min_seconds']),
            'extreme_amplitude':bool(f.size and np.max(np.abs(f))>QUALITY_RULES['extreme_abs_mV']),
            'nan_inf':bool(nan+inf),
            'suspected_saturation':bool(sustained/fs>QUALITY_RULES['sustained_amplitude_duration_seconds_exclusive'])
        }
        details.append({'lead':name,'nan_count':nan,'inf_count':inf,
            'finite_min_mV':float(f.min()) if f.size else None,
            'finite_max_mV':float(f.max()) if f.size else None,
            'finite_std_mV':std,'finite_peak_to_peak_mV':ptp,'adc_resolution_mV':resolution,
            'max_constant_run_points':constant,'max_sustained_amplitude_points':sustained,
            'nonfinite_intervals_zero_based_inclusive':runs,
            'max_nonfinite_run_points':max((b-a+1 for a,b in runs),default=0),'flags':flags})
    return details

def step44():
    require_previous(43)
    run=begin(44)
    reader=ECGReader()
    rows=[]
    for i,record in ordered_prefetch(reader.read,range(len(reader))):
        row=reader.rows[i]
        if any(u!='mV' for u in record.units):
            raise ValueError('Quality thresholds require verified physical mV units')
        values,_,_=fixed_length(reorder(record),record.fs)
        perm,_,_,_=mapping(record.sig_name)
        gains=[record.adc_gain[j] for j in perm]
        if not np.isfinite(gains).all() or min(gains)<=0:
            raise ValueError('Invalid ADC gain')
        details=quality_metrics(values,record.fs,gains)
        flags={key:any(d['flags'][key] for d in details) for key in details[0]['flags']}
        affected=[d['lead'] for d in details if any(d['flags'].values())]
        rows.append({'sample_id':row['sample_id'],'subject_id':row['subject_id'],
            'hadm_id':row['hadm_id'],'split':row['split'],'ecg_path':row['ecg_path'],
            'shape':'12x5000','sampling_rate_hz':record.fs,**flags,
            'all_zero_record':bool(np.isfinite(values).all() and np.all(values==0)),
            'nan_count':sum(d['nan_count'] for d in details),'inf_count':sum(d['inf_count'] for d in details),
            'max_nonfinite_run_points':max(d['max_nonfinite_run_points'] for d in details),
            'nonfinite_leads':json.dumps([d['lead'] for d in details if d['nan_count']+d['inf_count']]),
            'affected_leads':json.dumps(affected),'any_quality_flag':any(flags.values()),
            'signal_quality_state':'SCREENING_FLAG_RETAINED_BY_APPROVED_POLICY' if any(flags.values()) else 'NO_SCREENING_FLAG',
            'processing_decision':'retain_with_screening_flags' if any(flags.values()) else 'retain_unchanged',
            'processing_version':VERSION,'quality_rule_version':QUALITY_RULES['version'],
            'lead_details':json.dumps(details,allow_nan=False,separators=(',',':'))})
        if (i+1)%1000==0: print(f'STEP44 waveforms={i+1}/{len(reader)}',flush=True)
    frame=pd.DataFrame(rows)
    assert len(frame)==len(reader) and frame.sample_id.is_unique
    assert frame.sample_id.tolist()==reader.cohort.sample_id.tolist()
    save_csv(OUT/'ecg_quality_flags.csv',frame)
    names=['all_zero','all_zero_record','near_constant','flatline','extreme_amplitude','nan_inf','suspected_saturation','any_quality_flag']
    counts={name:int(frame[name].sum()) for name in names}
    split_counts={str(s):{'records':len(g),**{name:int(g[name].sum()) for name in names}}
                  for s,g in frame.groupby('split')}
    finish(run,['ecg_quality_flags.csv'],status='PASS',rows=len(frame),rules=QUALITY_RULES,
        flag_record_counts=counts,split_counts=split_counts,
        total_nan_points=int(frame.nan_count.sum()),total_inf_points=int(frame.inf_count.sum()),
        max_nonfinite_run_points=int(frame.max_nonfinite_run_points.max()),
        nonfinite_record_ids=frame.loc[frame.nan_inf,'sample_id'].tolist(),
        acceptance_scope='All required signal anomalies screened and traceable; PASS does not mean all signals clean',
        signal_repairs_performed=False,advance_to_step45_allowed=(counts['nan_inf']==0 and counts['all_zero']==0),
        processing_policy_status='USER_APPROVED_QUALITY_RESELECTION_APPLIED',
        quality_revision_manifest='02_cohort/cohort_revision_manifest.json')
    if counts['nan_inf'] or counts['all_zero']:
        raise ValueError('Unresolved hard quality failure after reselection; stop before step45')
    update_status(44,status='STEP44_QUALITY_RESOLUTION_COMPLETE_READY_FOR_STEP45',
        signal_repair_performed=False,flag_record_counts=counts)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--step',type=int,choices=[42,43,44],required=True)
    args=parser.parse_args()
    {42:step42,43:step43,44:step44}[args.step]()
