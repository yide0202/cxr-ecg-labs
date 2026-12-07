"""Run fixed U13 controls after the 25 formal core fits; never unlock test."""
from runtime import *
import argparse
import traceback


def status(state, **values):
    json_write('01_inventory/u13_pipeline_status.json', dict(state=state, suite='mainline_retrain_v2',
               time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), test_access=False, **values))


def core_gate():
    from experiment_spec import configs
    from trainer import completed
    from baselines_trainer import phase_checks_u13
    phase_checks_u13()
    pipeline = read(ROOT / '01_inventory/pipeline_status.json')
    check(pipeline['state'] == 'CORE_TRAINING_COMPLETE_TEST_SEALED' and pipeline['completed_runs'] == 25
          and pipeline['test_access'] is False, 'U13 requires all 25 formal core fits complete with test sealed')
    catalog = configs()
    check(len(catalog) == 25 and len({cfg['run_id'] for cfg in catalog}) == 25, 'Core fixed catalog changed')
    registry = read(ROOT / '07_analysis/core_run_registry.json')
    check(len(registry) == 25 and {entry['run_id'] for entry in registry} == {cfg['run_id'] for cfg in catalog},
          'Core registry has missing or extra formal runs')
    by_id = {entry['run_id']: entry for entry in registry}
    for cfg in catalog:
        run = output(cfg['run_relpath'])
        manifest = completed(run, cfg)
        entry = by_id[cfg['run_id']]
        check(entry['config'] == cfg and entry['checkpoint_sha256'] == manifest['artifacts']['best.ckpt']
              and entry['artifact_run'] == cfg['run_relpath'] and entry['reused_development_artifact'] is False,
              'Core registry/run checkpoint mismatch: ' + cfg['run_id'])
    return catalog


def zero_fill_sources(catalog):
    return [dict(seed=cfg['seed'], seed_label=cfg['seed_label'], family=cfg['family'],
                 run_id=cfg['run_id'], checkpoint=cfg['run_relpath'] + '/best.ckpt',
                 checkpoint_sha256=sha(output(cfg['run_relpath']) / 'best.ckpt'),
                 source_run_manifest_sha256=sha(output(cfg['run_relpath']) / 'run_manifest.json'), config=cfg)
            for cfg in catalog if cfg['stage'] == 10]


def prepare_zero_fill(catalog):
    """Step99 adapters bind formal weights, never copy or retrain those weights."""
    import torch
    from masked_transformer import CompleteModel
    from baselines_models import ZeroFillAdapter, DIMS
    from baselines_trainer import LOCK
    sources = zero_fill_sources(catalog)
    check(len(sources) == 15 and {source['family'] for source in sources} == {'concat', 'weighted', 'transformer'},
          'Zero-fill needs exactly 15 fixed formal complete-input models')
    folder = output('06_runs/zerofill')
    if folder.exists():
        value = read(folder / 'manifest.json')
        check(value['status'] == 'COMPLETE' and value['sources'] == sources and value['training_runs'] == 0,
              'Partial/changed zero-fill registration; automatic overwrite forbidden')
        check(value['test_access'] is False and value['u13_lock_sha256'] == sha(ROOT / LOCK), 'Zero-fill lock/test mismatch')
        check(sha(folder / 'synthetic_acceptance.json') == value['artifacts']['synthetic_acceptance.json'],
              'Zero-fill acceptance receipt changed')
        return value
    folder.mkdir(parents=True)
    value = dict(status='RUNNING', suite='mainline_retrain_v2', sources=sources, training_runs=0,
                 test_access=False, test_evaluations=0, checkpoint_copied=False,
                 method='zero embeddings after source projection, same complete fuser, no availability-aware additions',
                 u13_lock_sha256=sha(ROOT / LOCK), core_lock_sha256=sha(ROOT / '05_configs/preregistration_lock.json'))
    json_write(folder / 'manifest.json', value)
    try:
        rows = []
        for source in sources:
            cfg = source['config']
            seed_all(cfg['seed'])
            model = CompleteModel(cfg, encoders=None).cpu().eval().requires_grad_(False)
            state = torch.load(output(source['checkpoint']), map_location='cpu', weights_only=False)
            check(state['config'] == cfg, 'Zero-fill formal checkpoint configuration mismatch')
            model.load_state_dict(state['model'], strict=True)
            adapter = ZeroFillAdapter(model.fusion).eval().requires_grad_(False)
            generator = torch.Generator().manual_seed(731001 + cfg['seed'])
            features = {modality: torch.randn(7, dimension, generator=generator) for modality, dimension in DIMS.items()}
            with torch.no_grad():
                accepted = []
                for code in COMBINATIONS:
                    mask = torch.tensor([[bit == '1' for bit in code]], dtype=torch.bool).expand(7, -1)
                    logits = adapter(features, mask)
                    check(logits.shape == (7,) and torch.isfinite(logits).all().item(), 'Zero-fill synthetic seven-combination failure')
                    accepted.append(code)
                full = torch.ones(7, 3, dtype=torch.bool)
                check(torch.equal(adapter(features, full), model(features, full)), 'Zero-fill111 is not identical to formal complete model')
            rows.append(dict(run_id=cfg['run_id'], source_checkpoint_sha256=source['checkpoint_sha256'],
                             combinations=accepted, full111_exact_identity=True, synthetic_only=True,
                             trainable_parameters=0, extra_parameters=0, test_data_access=False))
            del model, adapter, state
        json_write(folder / 'synthetic_acceptance.json', dict(status='PASS', checks=rows, test_access=False), exclusive=True)
        value.update(status='COMPLETE', adapters=15, combinations_per_adapter=7,
                     artifacts={'synthetic_acceptance.json': sha(folder / 'synthetic_acceptance.json')})
        json_write(folder / 'manifest.json', value)
        return value
    except Exception as exc:
        value.update(status='FAILED_STOP', error=repr(exc), traceback=traceback.format_exc())
        json_write(folder / 'manifest.json', value)
        raise


def completed_entry(cfg):
    from baselines_trainer import completed
    run = output(cfg['run_relpath'])
    manifest = completed(run, cfg)
    values = read(run / 'metrics.json')
    return dict(stage=13, candidate_id=cfg['candidate_id'], family=cfg['family'], seed=cfg['seed'],
                seed_label=cfg['seed_label'], run_id=cfg['run_id'], artifact_run=cfg['run_relpath'],
                combination=cfg['combination'], checkpoint_sha256=manifest['artifacts']['best.ckpt'],
                AUPRC=values['selection']['AUPRC'], Brier=values['selection']['Brier'],
                best_epoch=values['best_epoch'], epochs=values['epochs'], seconds=values['seconds'],
                trainable_parameters=values['trainable_parameters'], total_parameters=values['total_parameters'],
                teacher=None, reused_development_artifact=False, test_access=False, config=cfg)


def registry_save(entries):
    import pandas as pd
    check(len({entry['run_id'] for entry in entries}) == len(entries), 'Duplicate U13 run registry entry')
    json_write('07_analysis/u13_run_registry.json', entries)
    pd.DataFrame([{key: value for key, value in entry.items() if key != 'config'} for entry in entries]).to_csv(
        output('07_analysis/u13_run_index.csv'), index=False)


def run():
    from baselines_spec import configs
    from baselines_trainer import fit, phase_checks_u13
    core = core_gate()
    catalog = configs()
    check(len(catalog) == 45 and len({cfg['run_id'] for cfg in catalog}) == 45, 'U13 catalog must contain exactly45 unique fixed fits')
    families = {family: sum(cfg['family'] == family for cfg in catalog)
                for family in ('combination_specific', 'medfuse_style', 'drfuse_style')}
    check(families == dict(combination_specific=35, medfuse_style=5, drfuse_style=5), 'U13 budget changed')
    for family in ('medfuse_style', 'drfuse_style'):
        check(sorted(cfg['seed'] for cfg in catalog if cfg['family'] == family) == SEEDS, 'U13 style seed coverage changed')
    for code in COMBINATIONS:
        check(sorted(cfg['seed'] for cfg in catalog if cfg['combination'] == code) == SEEDS, 'U13 combination seed coverage changed')
    status('ZEROFILL_SYNTHETIC_ACCEPTANCE', planned_runs=45, completed_runs=0)
    zero_fill = prepare_zero_fill(core)
    entries = []
    for cfg in catalog:
        status('TRAINING', stage=13, run_id=cfg['run_id'], completed_runs=len(entries), planned_runs=45)
        fit(cfg)
        entries.append(completed_entry(cfg))
        registry_save(entries)
    phase_checks_u13()
    check(len(entries) == 45 and {entry['run_id'] for entry in entries} == {cfg['run_id'] for cfg in catalog},
          'U13 completion coverage mismatch')
    combinations = [entry for entry in entries if entry['family'] == 'combination_specific']
    per_seed_cost = {f'seed{index:02}': dict(models=7,
        total_trainable_parameters=sum(entry['trainable_parameters'] for entry in combinations if entry['seed'] == seed),
        total_parameters_standalone_sum=sum(entry['total_parameters'] for entry in combinations if entry['seed'] == seed),
        total_training_seconds=sum(entry['seconds'] for entry in combinations if entry['seed'] == seed),
        maintenance='seven independent fixed heads per seed; common frozen source encoder files may be shared')
        for index, seed in enumerate(SEEDS, 1)}
    status('U13_TRAINING_COMPLETE_TEST_SEALED', completed_runs=45, planned_runs=45,
           zero_fill_adapters=zero_fill['adapters'], combination_specific_cost=per_seed_cost,
           registry_sha256=sha(ROOT / '07_analysis/u13_run_registry.json'),
           final_global_lock_created=False, next_authorized_phase='Final model/hash lock before any unified test evaluation')
    event('u13_training_complete_test_sealed', new_fits=45, zero_fill_adapters=15, test_inferences=0)
    print('U13_TRAINING_COMPLETE_TEST_SEALED', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Execute the45 fixed U13 fits after core completion')
    parser.parse_args()
    # Preconditions are inside try, including input registry/guard installation.
    try:
        registry = read(ROOT / '01_inventory/input_registry.json')
        install_guard(registry['allowed_main_reads'])
        run()
    except Exception as exc:
        failure = dict(error=repr(exc), traceback=traceback.format_exc())
        prior_path = output('01_inventory/u13_pipeline_status.json')
        if prior_path.exists() and read(prior_path).get('state') == 'U13_TRAINING_COMPLETE_TEST_SEALED':
            event('u13_refused_completed_stage_restart', **failure)
        else:
            status('FAILED_STOP', **failure)
        raise


if __name__ == '__main__':
    main()
