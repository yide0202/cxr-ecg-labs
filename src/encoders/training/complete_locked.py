"""U10 prespecified configurations and immutable provenance; no test-set search."""
import json, time, sys, inspect, importlib.metadata
from pathlib import Path
import torch, yaml
from src.data.features_checks import ROOT, digest, verify_lineage
from src.training.run_temporal_labs import once
from src.training.temporal_imaging_locked import SOURCE_PATHS as IMAGING_SOURCES

PLAN = ROOT / '05_configs/complete_seed_plan.json'
RUN_ROOT = ROOT / '06_runs/complete_runs'
AUDIT = ROOT / '01_inventory/u10'
SELECTION = ROOT / '05_configs/complete_selection_lock.json'
G5_GATE = ROOT / '01_inventory/u09/g5_recheck/G5_matched_recheck.json'
FAMILIES = ('complete_concat', 'weighted_fusion', 'complete_transformer')
STRATEGIES = ('frozen', 'staged', 'end_to_end')
SOURCE_PATHS = sorted(set(IMAGING_SOURCES + [
    'src/models/projection_heads.py', 'src/models/complete_baselines.py',
    'src/data/complete_feature_cache.py', 'src/training/complete_locked.py',
    'src/training/run_complete.py', 'src/training/prepare_complete.py',
    'src/analysis/select_complete.py', 'src/analysis/evaluate_complete.py',
    'tests/test_complete.py',
    '01_inventory/u09/official_sources/medfuse_fusion_trainer.py',
    '01_inventory/u09/official_sources/source_versions.json',
    '01_inventory/u09/official_sources/ecg_source_versions.json',
    '01_inventory/u09/official_sources/labs_source_versions.json',
    '01_inventory/u09/official_sources/cava_LICENSE',
    '01_inventory/u09/official_sources/rtdl_LICENSE',
    '01_inventory/u10/official_sources/concat_fusion.py',
    '01_inventory/u10/official_sources/attention_fusion.py',
    '01_inventory/u10/official_sources/LICENSE_torchmultimodal']))

def initialize():
    if PLAN.exists(): raise FileExistsError('U10 plan already exists')
    gate = json.loads(G5_GATE.read_text())
    cohort, sha = verify_lineage()
    if gate.get('may_enter_u10') is not True or gate['cohort_sha256'] != sha:
        raise ValueError('Matched-cohort G5 is not released for U10')
    summary_path = ROOT / '07_analysis/unimodal_g3_statistics.json'
    summary = json.loads(summary_path.read_text())
    if summary['status'] != 'COMPLETE' or summary['cohort_sha256'] != sha or len(summary['rows']) != 15:
        raise ValueError('Matched unimodal evidence is incomplete')
    sources = {}; preservation = dict(summary['evidence_sha256'])
    for n, seed in enumerate(range(20260904, 20260909), 1):
        sources[f'seed{n:02d}'] = {}
        for modality in ('cxr', 'ecg', 'labs'):
            run_id = f'labs_seed{n:02d}_g3_focal' if modality == 'labs' else f'{modality}_seed{n:02d}_g3'
            run = ROOT / '06_runs' / run_id
            manifest = json.loads((run / 'run_manifest.json').read_text())
            if manifest['status'] != 'COMPLETE' or manifest['cohort_sha256'] != sha or manifest['seed'] != seed:
                raise ValueError('Wrong initial encoder: ' + run_id)
            if manifest['test_evaluations'] != 0: raise ValueError('Initial encoder was test-tuned')
            for filename, expected in manifest['artifacts'].items():
                if digest(run / filename) != expected: raise ValueError('Initial run artifact changed')
            sources[f'seed{n:02d}'][modality] = {
                'run_id': run_id, 'seed': seed, 'config': yaml.safe_load((run / 'config.yaml').read_text()),
                'checkpoint': str((run / 'best.ckpt').relative_to(ROOT)).replace('\\', '/'),
                'checkpoint_sha256': digest(run / 'best.ckpt'),
                'manifest_sha256': digest(run / 'run_manifest.json')}
    imaging = json.loads((ROOT / '05_configs/imaging_g3_seed_plan.json').read_text())
    source_dir = AUDIT / 'official_sources'
    fusion_hashes = {name: digest(source_dir / name) for name in ('concat_fusion.py', 'attention_fusion.py')}
    transformer_source = Path(inspect.getsourcefile(torch.nn.TransformerEncoder))
    common = dict(embedding_dim=128, fusion_dropout=.1, attention_heads=4, transformer_ff_dim=256,
        transformer_layers=1, token_order=['CLS', 'cxr', 'ecg', 'labs'], modality_type_embedding=False,
        batch_size=16, num_workers=2, cached_num_workers=0, drop_last=False, augmentation=False,
        amp=False, precision='float32', gradient_clip_norm=1., max_amp_skips_per_epoch=0,
        optimizer='Adam', learning_rate=.0001, encoder_learning_rates={'cxr':.000002951, 'ecg':.0001, 'labs':.0001},
        betas=[.9, .999], weight_decay=0., loss='BCEWithLogitsLoss', pos_weight=1.,
        max_epochs=50, min_epochs=5, patience=15, min_delta=0., freeze_epochs=2,
        scheduler='ReduceLROnPlateau', scheduler_factor=.5, scheduler_patience=10,
        prediction_threshold=.5, selection_metric='validation_AUPRC', cohort_sha256=sha,
        test_access=False, official_fusion_hashes=fusion_hashes)
    plan = dict(created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), status='LOCKED',
        unit='U10', steps=list(range(75,83)), cohort_sha256=sha, seeds=list(range(20260904,20260909)),
        common=common, encoder_sources=sources,
        strategy_meanings={
            'frozen':'All encoders frozen/eval throughout. Only projections/fusion/output train.',
            'staged':'Epochs 1-2 encoders frozen/eval; from epoch 3 all encoders train jointly.',
            'end_to_end':'All encoders train jointly from epoch 1.'},
        recipe_basis={
            'encoder_initialization':'Corresponding matched-cohort unimodal seed best.ckpt, never test-selected.',
            'fusion':'Direct pinned Meta TorchMultimodal concat/attention; direct PyTorch TransformerEncoder/MHA; RTDL concat MLP.',
            'training':'MedFuse official trainer: unweighted BCE, Adam and plateau factor .5/patience 10. Existing U09 Trainer: validation AP early stopping, best checkpoint, clipping.',
            'local_prespecified_choices':'d128; one Transformer layer, 4 heads, FF256; dropout .1; FP32 batch16; fusion lr1e-4; encoder lr one tenth of each original unimodal rate; original 50/15 epoch budget; no claim of reproducing a published MedFuse architecture/result.'},
        search_scope='Only the three step79 freeze strategies, on train/validation, for concat and Transformer.',
        selection_rule='Review all six real train/validation curves and best-checkpoint gaps for numerical validity and overfitting before release; record eligibility and reasons for EVERY strategy, without inventing a retrospective numeric cutoff. Select highest seed01 validation AUPRC among eligible strategies per family; ties lower Brier, higher AUROC, strategy name. If none are eligible, stop. Never equate declining train loss alone with no overfit.',
        step80_rule='Five seeds each for selected concat and Transformer. Reuse the exact selected seed01 run; do not train a duplicate seed01.',
        step81_rule='Best unimodal by matched five-seed validation mean AUPRC. Pair identical held-out patient clusters for each of five seeds; bootstrap the mean of seed-specific metric differences, not averaged-probability ensemble.',
        full_reference_rule='Select concat or Transformer by five-seed validation mean AUPRC (tie lower mean Brier, higher mean AUROC, family name); operational teacher seed01 fixed in advance, never best test seed.',
        effect_size_definition='Relative AUPRC change = (full AUPRC - unimodal AUPRC) / unimodal AUPRC; also retain absolute metric differences.',
        bootstrap=dict(replicates=2000, seed=20260908, unit='subject_id', confidence=.95, interval='percentile'),
        input_gate_sha256=digest(G5_GATE), unimodal_summary_sha256=digest(summary_path),
        source_hashes={p:digest(ROOT/p) for p in SOURCE_PATHS}, data_hashes=imaging['data_hashes'],
        initial_artifact_hashes=preservation,
        runtime=dict(python=sys.version, torch=torch.__version__, torch_git_version=torch.version.git_version,
            transformer_source=str(transformer_source), transformer_source_sha256=digest(transformer_source),
            packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scikit-learn','torchvision','pyarrow']}),
        official_references=[
            'https://github.com/facebookresearch/multimodal/tree/e54f602d1cb33f8a5deb3540955271c4223f7c9c/torchmultimodal/modules/fusions',
            'https://github.com/nyuad-cai/MedFuse/tree/3f8b54ec555ac9b8e84ebf98c4854aa6fbd0e4fa',
            'https://github.com/yandex-research/rtdl-revisiting-models/blob/e3ed46cac38568785289d8fa16b8cfa585bde27e/package/rtdl_revisiting_models.py',
            'https://github.com/pytorch/pytorch'])
    RUN_ROOT.mkdir(exist_ok=False)
    once(PLAN, json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False))
    for family in FAMILIES:
        save_config(config_for(plan, family, 'frozen', 1))
    for family in ('complete_concat','complete_transformer'):
        for strategy in ('staged','end_to_end'): save_config(config_for(plan, family, strategy, 1))
    print(json.dumps({'event':'U10_plan_locked','plan_sha256':digest(PLAN),'cohort_sha256':sha}),flush=True)
    return plan

def config_for(plan, family, strategy, seed_number):
    if family not in FAMILIES or strategy not in STRATEGIES or seed_number not in range(1,6):
        raise ValueError('Unplanned U10 configuration')
    if family=='weighted_fusion' and (strategy!='frozen' or seed_number!=1):
        raise ValueError('Weighted fusion is the single step77 reference, not an added search')
    run_id = family if strategy=='frozen' and seed_number==1 else family+'_'+strategy
    if seed_number>1: run_id += f'_seed{seed_number:02d}'
    step = (76 if family=='complete_concat' else 77 if family=='weighted_fusion' else 78) if seed_number==1 and strategy=='frozen' else 79 if seed_number==1 else 80
    return {**plan['common'], 'run_id':run_id, 'family':family, 'strategy':strategy,
        'seed_label':f'seed{seed_number:02d}', 'seed':plan['seeds'][seed_number-1], 'step':step}

def save_config(config):
    once(ROOT/'05_configs'/(config['run_id']+'.yaml'), yaml.safe_dump(config, sort_keys=False))

def read_plan(expected_sha=None, *, check_initial_artifacts=False):
    if expected_sha is not None and digest(PLAN)!=expected_sha: raise ValueError('U10 plan changed')
    plan=json.loads(PLAN.read_text())
    if digest(G5_GATE)!=plan['input_gate_sha256']: raise ValueError('G5 release changed')
    for section in ('source_hashes','data_hashes'):
        for path, sha in plan[section].items():
            if digest(ROOT/path)!=sha: raise ValueError('Locked U10 artifact changed: '+path)
    if check_initial_artifacts:
        for path, sha in plan['initial_artifact_hashes'].items():
            if digest(ROOT/path)!=sha: raise ValueError('Unimodal evidence changed: '+path)
    runtime=plan['runtime']
    if digest(Path(runtime['transformer_source']))!=runtime['transformer_source_sha256']:
        raise ValueError('Official Transformer runtime changed')
    return plan

def require_step(step):
    gate=json.loads((AUDIT/f'step{step}_acceptance.json').read_text())
    if gate.get('status')!='PASS': raise ValueError(f'U10 step{step} is not accepted')
    if 'run_manifest_sha256' in gate:
        path=RUN_ROOT/gate['run_id']/'run_manifest.json'
        if digest(path)!=gate['run_manifest_sha256']:raise ValueError('Preceding run manifest changed')
        run=json.loads(path.read_text())
        if run['status']!='COMPLETE':raise ValueError('Preceding run is no longer complete')
        for name,sha in run['artifacts'].items():
            if digest(path.parent/name)!=sha:raise ValueError('Preceding run artifact changed')
    bindings={'selection_lock_sha256':SELECTION,'run_index_sha256':RUN_ROOT/'run_index.csv',
        'statistics_sha256':ROOT/'07_analysis/complete_statistics.json',
        'full_reference_manifest_sha256':ROOT/'05_configs/full_reference_manifest.json'}
    for field,path in bindings.items():
        if field in gate and digest(path)!=gate[field]:raise ValueError('Preceding gate binding changed: '+field)
    return gate

def check_run_gate(config):
    step=config['step']
    require_step({76:75,77:76,78:77,79:78,80:79}[step])
    if step==80:
        lock=json.loads(SELECTION.read_text())
        if lock['selected'][config['family']]['strategy']!=config['strategy']:
            raise ValueError('Not a selected step80 strategy')

def optimizer_for(model, config):
    encoder_ids={id(p) for p in model.encoders.parameters()}
    groups=[{'params':[p for p in model.parameters() if id(p) not in encoder_ids], 'lr':config['learning_rate']}]
    for m, encoder in model.encoders.items():
        groups.append({'params':list(encoder.parameters()),'lr':config['encoder_learning_rates'][m]})
    optimizer=torch.optim.Adam(groups,betas=tuple(config['betas']),weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=config['scheduler_factor'],patience=config['scheduler_patience'])
    return optimizer,scheduler
