"""Resolve the active Labs feature revision without rewriting frozen enrollment."""
from pathlib import Path
import hashlib,json
import pandas as pd

UPDATED_COLUMNS={'labs_feature_count','labs_first_time','labs_completion_time','labs_unit_non_null_count','labs_index_path','labs_quality_pass'}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def active_labs(root):
    root=Path(root).resolve(); pointer=root/'05_configs/labs_data_revision.json'
    status=root/'01_inventory/u09/g3_repair_status.json'
    if status.exists() and json.loads(status.read_text(encoding='utf-8'))['status'] in ['BLOCKED_USER_DECISION','REBUILDING']:
        raise RuntimeError('G3 repair awaiting user cohort decision; old leaky Labs must not silently enter new training.')
    if not pointer.exists(): return root/'03_processed/labs/v1',None
    revision=json.loads(pointer.read_text(encoding='utf-8'))
    if revision['revision']!='v2_storetime': raise ValueError('Unknown Labs revision')
    for field in ['labs_dir','cohort_path','time_index_path']:
        if not (root/revision[field]).resolve().is_relative_to(root): raise ValueError('Revision path escape')
    folder=root/revision['labs_dir']
    for path,key in [(root/revision['cohort_path'],'cohort_revision_sha256'),
        (root/revision['time_index_path'],'time_index_sha256'),
        (folder/'u07_manifest.json','labs_manifest_sha256'),
        (folder/'audit/g3_repair_acceptance.json','acceptance_sha256'),
        (root/revision['exclusions_path'],'exclusions_sha256')]:
        if sha(path)!=revision[key]: raise ValueError('Labs revision artifact changed: '+str(path))
    acceptance=json.loads((folder/'audit/g3_repair_acceptance.json').read_text())
    if acceptance['status']!='PASS': raise ValueError('G3 repair not accepted')
    return folder,revision

def revised_cohort(root,base,base_hash):
    _,revision=active_labs(root)
    if revision is None:return base
    if revision['base_cohort_sha256']!=base_hash:raise ValueError('Revision enrollment mismatch')
    c=pd.read_parquet(Path(root)/revision['cohort_path'])
    excluded=revision['excluded_sample_ids']
    if len(excluded)!=3 or len(set(excluded))!=3:raise ValueError('Unapproved exclusion size')
    removed=base[base.sample_id.isin(excluded)]
    if len(removed)!=3 or not removed.split.eq('train').all():raise ValueError('Unapproved exclusion scope')
    base=base[~base.sample_id.isin(excluded)].reset_index(drop=True)
    unchanged=[k for k in base if k not in UPDATED_COLUMNS]
    pd.testing.assert_frame_equal(c[unchanged],base[unchanged],check_exact=True)
    if not c.labs_quality_pass.all():raise ValueError('Unexpected whole Labs missingness')
    if not pd.to_datetime(c.labs_available_time).le(pd.to_datetime(c.analysis_anchor)).all():
        raise ValueError('Post-anchor Labs revision')
    return c
