"""Create the pretraining configuration/code lock, NOT the final test-unlock lock."""
from runtime import *

CORE_NAMES=['runtime','experiment_spec','prepare_finalfit','data_access','feature_cache',
 'cache_integrity','encoders','projection_heads','modality_embedding','masked_inputs',
 'masked_transformer','modality_dropout','consistency_loss','trainer','teacher_cache',
 'evaluator','finalfit_runner','build_formal_features','preflight','freeze_core_plan']

def main():
    from experiment_spec import templates,configs
    from cache_integrity import raw_cache,feature_file
    registry=read(ROOT/'01_inventory/input_registry.json');install_guard(registry['allowed_main_reads'])
    verify_u11();verify_protected()
    check(read(ROOT/'01_inventory/feature_cache_status.json')['status']=='COMPLETE','Fresh formal features incomplete')
    check(read(ROOT/'01_inventory/preflight.json')['status']=='PASS','Preflight not passed')
    check(read(ROOT/'01_inventory/doc_reproduction.json')['status']=='PASS','Documented invocation not reproduced')
    audit=read(ROOT/'01_inventory/EXPERIMENT_AUDIT.json')
    check(audit['verdict'] in ['PASS','WARN'] and audit['launch_blocking_count']==0,'Prelaunch review not cleared')
    for p,h in audit['audited_input_hashes'].items():check(sha(ROOT/p)==h,'Audited implementation changed: '+p)
    check(read(ROOT/'05_configs/fixed_finalfit_plan.json')==templates(),'Fixed plan changed')
    for c in configs():check(read(ROOT/'05_configs/runs'/str(c['run_id']+'.json'))==c,'Saved run config mismatch')
    files=['src/'+name+'.py' for name in CORE_NAMES]+['AGENTS.md','EXPERIMENT_PLAN.md',
        'tests/test_masked_attention.py','01_inventory/input_registry.json','01_inventory/u11_identity.json',
        '01_inventory/data_acceptance.json','01_inventory/environment.json','01_inventory/preflight.json',
        '01_inventory/doc_reproduction.json','01_inventory/EXPERIMENT_AUDIT.json',
        '05_configs/fixed_finalfit_plan.json','05_configs/protocol_binding.json','05_configs/formal_cache_build_lock.json']
    files += [p.relative_to(ROOT).as_posix() for p in (ROOT/'src/vendor').iterdir() if p.is_file()]
    files += [p.relative_to(ROOT).as_posix() for p in (ROOT/'05_configs/runs').glob('*.json')]
    for split in ['train','validation']:
        raw_cache(split);files.append(f'03_processed/{split}/manifest.json')
    count=0
    for label,sources in registry['sources'].items():
        for role in ['C2','E0','Labs']:
            folder=f'03_processed/features/{label}/{role}';files.append(folder+'/manifest.json')
            for split in ['train','validation']:
                feature_file(folder+'/'+split+'.npy',split,{'C2':'cxr','E0':'ecg','Labs':'labs'}[role])
            count+=1
    check(count==15,'Frozen feature encoder count differs')
    lock=dict(status='PREREGISTERED_FIXED_FINAL_FIT_TEST_SEALED',suite='mainline_retrain_v2',
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z'),files={p:sha(ROOT/p) for p in sorted(set(files))},
        expected_runs=25,seeds=SEEDS,primary_full_reference='weighted_fusion',
        test_access=False,unlocks_test=False,model_selection=False,
        U13='separate fixed-method preregistration before that phase; test remains sealed')
    json_write('05_configs/preregistration_lock.json',lock,exclusive=True)
    output('05_configs/preregistration_lock.sha256').write_text(sha(ROOT/'05_configs/preregistration_lock.json')+'  preregistration_lock.json\n',encoding='ascii')
    verify_lock();print('FIXED_CORE_PLAN_LOCKED_TEST_SEALED',flush=True)

if __name__=='__main__':main()
