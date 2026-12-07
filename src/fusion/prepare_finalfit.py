"""Identity-only registration and train/validation preparation. No fitting/search/test."""
from runtime import *
import argparse,shutil,platform,subprocess

DATA_FILES=[COHORT,'03_processed/cxr/v1/cxr_processed_index.csv','03_processed/cxr/v1/cxr_224.npy',
 '03_processed/ecg/v2_g3/ecg_processed_index.csv','03_processed/ecg/v2_g3/ecg_5000.npy',
 '03_processed/ecg/v2_g3/ecg_normalization.json','03_processed/ecg/v2_g3/ecg_filter_config.yaml',
 '03_processed/labs/v2_storetime/labs_features_v1.parquet','03_processed/labs/v2_storetime/labs_feature_dictionary.csv',
 '03_processed/labs/v2_storetime/stats.json','05_configs/labs_data_revision.json']
VENDORS={'src/models/ribeiro_official.py':'ribeiro_official.py',
 'src/models/rtdl_official.py':'rtdl_official.py',
 '01_inventory/u10/official_sources/concat_fusion.py':'concat_fusion.py',
 '01_inventory/u10/official_sources/attention_fusion.py':'attention_fusion.py',
 'src/models/ribeiro_official.LICENSE':'ribeiro_official.LICENSE',
 'src/models/rtdl_official.LICENSE':'rtdl_official.LICENSE',
 '01_inventory/u10/official_sources/LICENSE_torchmultimodal':'LICENSE_torchmultimodal'}
U11_SHA='294238f49e068fe90316a97524fc6dac04704201067e65578e1e9e6f1f414a84'

def register():
    import yaml
    check(not output('01_inventory/input_registry.json').exists(),'Registry exists; do not overwrite')
    # Development INPUT IDENTITY ONLY. This is performed before runtime denies all
    # development artifact reads. No metrics, cache or learned fusion are imported.
    original=read(DEVELOPMENT/'01_inventory/input_registry.json')
    provenance=dict(path=str(DEVELOPMENT/'01_inventory/input_registry.json'),
        sha256=sha(DEVELOPMENT/'01_inventory/input_registry.json'),purpose='input_identity_only')
    if output('01_inventory/mainline_stat_snapshot.json').exists(): verify_protected()
    else: json_write('01_inventory/mainline_stat_snapshot.json',main_stats(),exclusive=True)
    u11=read(MAIN/'04_masks/mask_manifest_v1.json')
    check(sha(MAIN/'04_masks/mask_manifest_v1.json')==U11_SHA,'U11 manifest identity mismatch')
    check(u11['status']=='FROZEN' and u11['cohort_sha256']==COHORT_SHA,'U11/cohort identity')
    maskfiles={**u11['files'],**u11['source_hashes'],**u11['configuration_hashes'],
        '04_masks/mask_manifest_v1.json':U11_SHA,
        '04_masks/mask_manifest_v1.sha256':'58d7868016a5d2d3cc2bd3e5cac6748943fa66b1ef4911e8d6a004450eea8d9f',
        u11['full_reference']['manifest']:u11['full_reference']['sha256']}
    plans=['05_configs/u10_preln1_v1/mainline_plan.json','05_configs/u12_v1/proposed_plan.json']
    allowed=DATA_FILES+list(VENDORS)+list(maskfiles)+plans
    for label,srcs in original['sources'].items():
        for role in ['C2','E0','Labs']:
            allowed.extend([srcs[role]['checkpoint'],srcs[role]['config_path']])
    install_guard(allowed)
    for p,h in maskfiles.items():check(sha(MAIN/p)==h,'U11 hash mismatch: '+p)
    identity=dict(status='PASS',files=maskfiles,cohort_sha256=COHORT_SHA,
        mask_schema_only=True,test_labels_read=False,old_reference_is_provenance_only=True)
    if output('01_inventory/u11_identity.json').exists():
        check(read(output('01_inventory/u11_identity.json'))==identity,'Existing identity mismatch')
    else:json_write('01_inventory/u11_identity.json',identity,exclusive=True)
    u10=read(MAIN/plans[0])['encoder_sources'];u12=read(MAIN/plans[1])['encoder_sources']
    sources={}
    for i,seed in enumerate(SEEDS,1):
        label=f'seed{i:02}';sources[label]={}
        for role in ['C2','E0','Labs']:
            source=original['sources'][label][role]
            cfg=yaml.safe_load((MAIN/source['config_path']).read_text(encoding='utf-8'))
            check(sha(MAIN/source['checkpoint'])==source['checkpoint_sha256'],'Source checkpoint hash mismatch')
            check(sha(MAIN/source['config_path'])==source['config_sha256'],'Source config hash mismatch')
            check(cfg==source['actual_config'] and cfg['seed']==seed and cfg['cohort_sha256']==COHORT_SHA,'Source config/seed/cohort mismatch')
            if role in ('E0','Labs'):
                m='ecg' if role=='E0' else 'labs'
                for current in [u10[label][m],u12[label][m]]:
                    check(current['checkpoint']==source['checkpoint'] and current['checkpoint_sha256']==source['checkpoint_sha256'],role+' current formal version differs from development')
                    check(current['config']==cfg,role+' current formal config mismatch')
            else:
                check(cfg['cxr_scope']=='layer4' and cfg['freeze_epochs']==2,'C2 source policy mismatch')
            expected_dim={'C2':'pre_fc_2048','E0':'temporal_mean_320','Labs':'pre_output_128'}[role]
            check(source['feature_interface']==expected_dim,'Source feature interface mismatch')
            sources[label][role]=source
            print('IDENTITY_PASS',label,role,cfg.get('loss','BCEWithLogitsLoss'),source['checkpoint_sha256'],flush=True)
    vendors={}
    for src,name in VENDORS.items():
        dest='src/vendor/'+name;h=sha(MAIN/src)
        expected=original['vendors'].get('vendor/'+name,{})
        check(expected.get('sha256')==h,'Official vendor source hash mismatch: '+src)
        check(not output(dest).exists(),'Vendor file exists')
        shutil.copyfile(MAIN/src,output(dest));vendors[dest]=dict(source=src,sha256=h,unmodified=True)
    data={}
    for p in DATA_FILES:
        h=sha(MAIN/p);st=(MAIN/p).stat()
        check(h==original['data'][p]['sha256'],'Fixed input data hash mismatch: '+p)
        data[p]=dict(sha256=h,size=st.st_size,mtime_ns=st.st_mtime_ns)
    check(data[COHORT]['sha256']==COHORT_SHA,'Cohort hash mismatch')
    check(data['03_processed/labs/v2_storetime/labs_features_v1.parquet']['sha256']==sources['seed01']['Labs']['actual_config']['labs_tensor_sha256'],'Labs tensor identity')
    json_write('01_inventory/input_registry.json',dict(status='IDENTITY_PASS',sources=sources,data=data,
        vendors=vendors,allowed_main_reads=sorted(set(allowed)),cohort_sha256=COHORT_SHA,
        labels='hospital_expire_flag',allowed_splits=['train','validation'],test_access=False,
        source_identity_registry=provenance,mainline_readonly=True,formal_root=str(ROOT)),exclusive=True)
    from experiment_spec import templates,configs
    json_write('05_configs/fixed_finalfit_plan.json',templates(),exclusive=True)
    for cfg in configs():json_write('05_configs/runs/'+cfg['run_id']+'.json',cfg,exclusive=True)
    json_write('05_configs/protocol_binding.json',dict(u11_unchanged=True,
        manifest='04_masks/mask_manifest_v1.json',manifest_sha256=U11_SHA,
        original_protocol='05_configs/protocol_registry.yaml',protocol_sha256=maskfiles['05_configs/protocol_registry.yaml'],
        historical_reference=u11['full_reference'],formal_primary='weighted_fusion',
        formal_teacher='same_seed_new_weighted',test_access=False),exclusive=True)
    verify_u11();verify_protected()
    print('FORMAL_INPUT_REGISTRATION_PASS',flush=True)

def data():
    registry=read(ROOT/'01_inventory/input_registry.json');install_guard(registry['allowed_main_reads'])
    verify_u11();verify_protected()
    from data_access import prepare_data
    prepare_data();verify_protected()
    print('FRESH_FORMAL_TRAIN_VALIDATION_CACHE_PASS',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['register','data'])
    args=parser.parse_args();globals()[args.phase]()
