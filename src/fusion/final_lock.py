"""Freeze all fixed formal fits before the only authorized test evaluation.

The external SHA256 is mandatory. Creation never materializes test labels or
predictions. This lock freezes results, not a validation-driven model choice.
"""
from runtime import *
import argparse

LOCK = 'FINAL_MAINLINE_RETRAIN_V2_LOCK.json'
SIDECAR = 'FINAL_MAINLINE_RETRAIN_V2_LOCK.sha256'
_VERIFIED = {}


def checked_file(path, expected):
    path = Path(path).resolve()
    check(path.is_relative_to(ROOT) or path.is_relative_to(MAIN), 'Lock path escaped registered roots')
    st = path.stat()
    signature = (st.st_size, st.st_mtime_ns, expected)
    if _VERIFIED.get(str(path)) != signature:
        check(sha(path) == expected, 'Final-locked file changed: ' + str(path))
        _VERIFIED[str(path)] = signature


def catalog_receipts():
    from experiment_spec import configs as core_configs
    from baselines_spec import configs as direct_configs
    from trainer import completed as completed_core
    from baselines_trainer import completed as completed_direct
    receipts = []
    for configs, completed in ((core_configs(), completed_core), (direct_configs(), completed_direct)):
        for cfg in configs:
            run = output(cfg['run_relpath'])
            manifest = completed(run, cfg)
            check(manifest['test_access'] is False, 'Premature test access in training manifest')
            receipts.append(dict(run_id=cfg['run_id'], stage=cfg['stage'], family=cfg['family'],
                seed=cfg['seed'], seed_label=cfg['seed_label'], config=cfg,
                checkpoint=cfg['run_relpath']+'/best.ckpt',
                checkpoint_sha256=manifest['artifacts']['best.ckpt'],
                run_manifest=cfg['run_relpath']+'/run_manifest.json',
                run_manifest_sha256=sha(run/'run_manifest.json'),
                artifacts={cfg['run_relpath']+'/'+name: value for name,value in manifest['artifacts'].items()},
                teacher=manifest.get('teacher')))
    check(len(receipts)==70 and len({r['run_id'] for r in receipts})==70, 'Expected 70 distinct formal fits')
    return receipts


def prerequisite_checks():
    from trainer import phase_checks
    from baselines_trainer import verify_u13_lock
    phase_checks();verify_u13_lock()
    core_audit=read(ROOT/'01_inventory/CORE_RESULTS_AUDIT.json')
    check(core_audit['verdict'] in ('PASS','WARN') and core_audit['launch_blocking_count']==0
          and core_audit['scope']=='formal_core25_train_validation_only_excludes_U13_global_lock_and_test',
          'Completed core-result audit has a blocking issue or wrong scope')
    preflight=read(ROOT/'01_inventory/postlock_evaluation_preflight.json')
    check(preflight['status']=='PASS' and preflight['test_access'] is False
          and preflight['actual_test_file_reads']==0 and preflight['actual_checkpoint_loads']==0,
          'Post-lock evaluation synthetic preflight missing or invalid')
    for rel,h in preflight['code_hashes'].items():checked_file(output(rel),h)
    core=read(ROOT/'01_inventory/pipeline_status.json')
    direct=read(ROOT/'01_inventory/u13_pipeline_status.json')
    check(core['state']=='CORE_TRAINING_COMPLETE_TEST_SEALED' and core['completed_runs']==25
          and core['test_access'] is False, 'Core 25 fits not complete/test sealed')
    check(direct['state']=='U13_TRAINING_COMPLETE_TEST_SEALED' and direct['completed_runs']==45
          and direct['test_access'] is False, 'U13 45 fits not complete/test sealed')
    for base in ('preregistration_lock','u13_preregistration_lock'):
        check((ROOT/'05_configs'/str(base+'.sha256')).read_text().split()[0]
              ==sha(ROOT/'05_configs'/str(base+'.json')), 'Preregistration sidecar mismatch: '+base)
    return core,direct


def create_lock():
    check(not output(LOCK).exists() and not output(SIDECAR).exists(), 'Final lock is immutable; refusing overwrite')
    for rel in ('03_processed/test','03_processed/test_features','07_analysis/final_test'):
        check(not output(rel).exists(), 'Premature test output exists before final freeze: '+rel)
    prerequisite_checks()
    runs=catalog_receipts()
    registry=read(ROOT/'01_inventory/input_registry.json')
    files={}
    for rel in ('05_configs/preregistration_lock.json','05_configs/preregistration_lock.sha256',
                '05_configs/u13_preregistration_lock.json','05_configs/u13_preregistration_lock.sha256'):
        files[rel]=sha(ROOT/rel)
    for base in ('preregistration_lock','u13_preregistration_lock'):
        files.update(read(ROOT/'05_configs'/str(base+'.json'))['files'])
    for run in runs:
        files.update(run['artifacts']);files[run['run_manifest']]=run['run_manifest_sha256']
    for folder in ('src','tests','05_configs','03_processed/teachers','04_masks/train'):
        for path in output(folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                files[path.relative_to(ROOT).as_posix()]=sha(path)
    for rel in ('01_inventory/pipeline_status.json','01_inventory/u13_pipeline_status.json',
                '01_inventory/postlock_evaluation_preflight.json',
                '01_inventory/postlock_evaluation_preflight.stdout.log',
                '01_inventory/postlock_evaluation_preflight.stderr.log',
                '01_inventory/CORE_RESULTS_AUDIT.json','01_inventory/CORE_RESULTS_AUDIT.md',
                '01_inventory/mainline_stat_snapshot.json',
                '07_analysis/core_run_registry.json','07_analysis/u13_run_registry.json',
                '06_runs/zerofill/manifest.json','06_runs/zerofill/synthetic_acceptance.json'):
        files[rel]=sha(ROOT/rel)
    required=['src/final_lock.py','src/final_test_data.py','src/final_test_evaluation.py',
              'src/final_statistics.py','05_configs/postlock_evaluation_plan.json']
    check(all(rel in files for rel in required),'Final evaluation implementation/plan not finished before lock')
    for split in ('train','validation'):
        folder=f'03_processed/{split}'
        for name,h in read(ROOT/folder/'manifest.json')['files'].items():
            rel=folder+'/'+name;checked_file(ROOT/rel,h);files[rel]=h
    for path in output('03_processed/features').rglob('manifest.json'):
        value=read(path)
        check(value['generation']=='fresh_formal_source_encoder_forward'
              and value['development_cache_reused'] is False,'Nonformal feature source')
        files[path.relative_to(ROOT).as_posix()]=sha(path)
        for split in ('train','validation'):
            p=path.parent/(split+'.npy');files[p.relative_to(ROOT).as_posix()]=sha(p)
    source_files={COHORT:COHORT_SHA}
    for label,sources in registry['sources'].items():
        for role,source in sources.items():
            check(source['seed']==SEEDS[int(label[-2:])-1]==source['actual_config']['seed'],'Source seed identity mismatch')
            source_files[source['checkpoint']]=source['checkpoint_sha256']
            source_files[source['config_path']]=source['config_sha256']
    u11=verify_u11();source_files.update(u11['files'])
    for rel,h in source_files.items():checked_file(MAIN/rel,h)
    reference=read(ROOT/'05_configs/full_reference_manifest.json')
    check(reference['primary_family']=='weighted' and reference['assignment']=='USER_FIXED_BEFORE_TRAINING_NO_RESELECTION',
          'Primary full reference differs from advance assignment')
    teachers={label:read(ROOT/'03_processed/teachers'/label/'manifest.json') for label in registry['sources']}
    for label,teacher in teachers.items():
        check(teacher['source']['seed']==teacher['source']['student_seed']==SEEDS[int(label[-2:])-1]
              and teacher['source']['checkpoint_sha256']==reference['seed_checkpoints'][label]['sha256']
              and teacher['stop_gradient'] is True,'Teacher source/seed/stop-gradient mismatch')
    for rel,h in files.items():checked_file(ROOT/rel,h)
    value=dict(status='FINAL_FIXED_MODELS_FROZEN_TEST_MAY_OPEN_WITH_EXTERNAL_SHA',suite='mainline_retrain_v2',
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z'),model_selection=False,expected_new_fits=70,
        core_fits=25,U13_fits=45,seeds=SEEDS,files=dict(sorted(files.items())),source_files=dict(sorted(source_files.items())),
        data_split=registry['data'],cohort_sha256=COHORT_SHA,encoders=registry['sources'],
        full_reference=reference,teacher=teachers,U11=u11,runs=runs,
        environment=read(ROOT/'01_inventory/environment.json'),
        checkpoint_selection='Within fixed run: validation AUPRC, exact tie lower Brier; no across-config selection',
        evaluation_plan=read(ROOT/'05_configs/postlock_evaluation_plan.json'),
        test_designation='historically exposed internal test',test_read_before_lock=False,
        suites_separate=['original_mainline','transformer_max_explore_v2','mainline_retrain_v2'],
        post_test_rule='No model/config/teacher/reference replacement; no additional tuning or seed retraining')
    json_write(LOCK,value,exclusive=True)
    digest=sha(ROOT/LOCK)
    with output(SIDECAR).open('x',encoding='ascii') as f:f.write(digest+'  '+LOCK+'\n')
    event('final_model_lock_created',sha256=digest,new_fits=70,test_inferences=0)
    require_final_lock(digest)
    print('FINAL_LOCK_COMPLETE',digest,flush=True)
    return digest


def require_final_lock(expected_sha):
    check(isinstance(expected_sha,str) and len(expected_sha)==64
          and all(c in '0123456789abcdef' for c in expected_sha.lower()),'Explicit external final-lock SHA256 required')
    check(output(LOCK).is_file() and output(SIDECAR).is_file(),'Final-model lock is absent; test remains sealed')
    actual=sha(ROOT/LOCK)
    check(actual==expected_sha.lower()==output(SIDECAR).read_text().split()[0],'Final lock/SHA/external identity differs')
    lock=read(ROOT/LOCK)
    check(lock['status']=='FINAL_FIXED_MODELS_FROZEN_TEST_MAY_OPEN_WITH_EXTERNAL_SHA'
          and lock['suite']=='mainline_retrain_v2' and lock['expected_new_fits']==70
          and lock['model_selection'] is False and lock['test_read_before_lock'] is False,'Invalid final lock scope')
    check(len(lock['runs'])==70 and lock['seeds']==SEEDS,'Incomplete final model population')
    for rel,h in lock['files'].items():checked_file(output(rel),h)
    for rel,h in lock['source_files'].items():checked_file(MAIN/rel,h)
    from trainer import source_stat_check
    source_stat_check();verify_u11();verify_protected()
    return lock


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--create',action='store_true')
    parser.add_argument('--verify-sha')
    args=parser.parse_args()
    check(bool(args.create)!=bool(args.verify_sha),'Choose exactly one of --create or --verify-sha')
    registry=read(ROOT/'01_inventory/input_registry.json');install_guard(registry['allowed_main_reads'])
    if args.create:create_lock()
    else:require_final_lock(args.verify_sha);print('FINAL_LOCK_VERIFIED',flush=True)
