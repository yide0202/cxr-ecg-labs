"""Hash each consumed cache once per unchanged file version, then recheck stat."""
from runtime import *

_VERIFIED={}

def checked_file(path,expected):
    p=output(path);st=p.stat();signature=(st.st_size,st.st_mtime_ns,expected)
    if _VERIFIED.get(str(p))!=signature:
        check(sha(p)==expected,'Independent cache hash mismatch: '+str(p))
        _VERIFIED[str(p)]=signature

def raw_cache(split):
    split_check(split);folder=output('03_processed/'+split)
    manifest=read(folder/'manifest.json')
    check(manifest['split']==split and manifest['cohort_source_sha256']==COHORT_SHA,'Raw cache provenance mismatch')
    for name,h in manifest['files'].items():checked_file(folder/name,h)
    return manifest

def feature_file(path,split,modality):
    split_check(split);p=output(path);parts=p.relative_to(ROOT).parts
    check(parts[:2]==('03_processed','features') and len(parts)==5,'Unexpected feature cache location')
    label,role=parts[2:4]
    check((modality=='cxr' and role in ['C1','C2','C0']) or (modality=='ecg' and role=='E0') or (modality=='labs' and role=='Labs'),'Feature modality mismatch')
    source=read(ROOT/'01_inventory/input_registry.json')['sources'][label][role]
    manifest=read(p.parent/'manifest.json');check(manifest['source']==source,'Feature source mismatch')
    item=manifest['splits'][split]
    check(item['path']==p.relative_to(ROOT).as_posix(),'Feature path mismatch')
    check(item['cohort_sha256']==sha(output(f'03_processed/{split}/cohort.parquet')),'Feature cohort row binding mismatch')
    check(manifest['encoder_state_unchanged'] is True,'Unverified frozen feature extraction')
    checked_file(p,item['sha256'])
    for name,h in manifest['validation_artifacts'].items():checked_file(p.parent/name,h)
    return item

def teacher_file(path,expected_seed=None):
    """Accept only the fresh same-seed formal Weighted full-reference teacher."""
    from experiment_spec import configs
    p=output(path);manifest=read(p.parent/'manifest.json');source=manifest['source']
    check(source['source']=='formal_weighted_full_reference' and source['split']=='train'
          and source['test_access'] is False,'Teacher provenance mismatch')
    check(manifest['stop_gradient'] is True,'Teacher stop-gradient witness missing')
    check(manifest['teacher_state_unchanged'] is True,'Teacher frozen-state witness missing')
    seed=source['seed']
    if expected_seed is not None:check(seed==expected_seed,'Student/teacher seed mismatch')
    matches=[c for c in configs() if c['stage']==10 and c['family']=='weighted' and c['seed']==seed]
    check(len(matches)==1,'Teacher must bind to exactly one preregistered Weighted run')
    cfg=matches[0];run=output(cfg['run_relpath']);checkpoint=run/'best.ckpt'
    expected_path=output(f"03_processed/teachers/{cfg['seed_label']}/train.npy")
    check(p==expected_path,'Teacher cache seed/path mismatch')
    check(source['candidate_id']==cfg['candidate_id'] and source['run_id']==cfg['run_id']
          and output(source['checkpoint'])==checkpoint,'Teacher does not originate from locked formal Weighted run')
    check(source['lock_sha256']==sha(ROOT/'05_configs/preregistration_lock.json'),'Teacher preregistration lock mismatch')
    reference_path=ROOT/'05_configs/full_reference_manifest.json'
    reference=read(reference_path)
    check(reference['primary_family']=='weighted' and reference['assignment']=='USER_FIXED_BEFORE_TRAINING_NO_RESELECTION',
          'Formal primary full-reference binding changed')
    check(source['full_reference_manifest_sha256']==sha(reference_path),'Teacher full-reference manifest changed')
    reference_item=reference['seed_checkpoints'][cfg['seed_label']]
    check(reference_item['seed']==seed and reference_item['run_id']==cfg['run_id']
          and output(reference_item['checkpoint'])==checkpoint
          and reference_item['sha256']==source['checkpoint_sha256'],'Teacher differs from formal full-reference seed binding')
    check(read(p.parent/'build_status.json')['status']=='COMPLETE','Partial/failed teacher cache is not usable')
    check(read(run/'config.yaml')==cfg,'Teacher configuration mismatch')
    run_manifest=read(run/'run_manifest.json')
    check(run_manifest['status']=='COMPLETE' and run_manifest['seed']==seed
          and run_manifest['test_access'] is False,'Teacher source run is not a sealed complete formal fit')
    check(run_manifest['lock_sha256']==source['lock_sha256'],'Teacher source run lock mismatch')
    check(run_manifest['artifacts']['best.ckpt']==source['checkpoint_sha256'],'Teacher source checkpoint hash mismatch')
    check(manifest['cohort_sha256']==sha(ROOT/'03_processed/train/cohort.parquet'),'Teacher row binding mismatch')
    check(manifest['source_features']=={
        modality: f"03_processed/features/{cfg['seed_label']}/{role}/train.npy"
        for modality,role in [('cxr','C2'),('ecg','E0'),('labs','Labs')]},'Teacher feature identity mismatch')
    check(source['student_seed']==seed,'Teacher mapping is not same-seed')
    checked_file(p,manifest['sha256']);checked_file(checkpoint,source['checkpoint_sha256'])
    return manifest
