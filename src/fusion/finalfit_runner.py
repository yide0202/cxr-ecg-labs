"""Run the 25 predeclared formal fits only; never unlock test or run a search."""
from runtime import *
import argparse, traceback


def status(state, **values):
    json_write('01_inventory/pipeline_status.json', dict(state=state, suite='mainline_retrain_v2',
               time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), test_access=False, **values))


def completed_entry(cfg):
    from trainer import completed
    run = output(cfg['run_relpath'])
    manifest = completed(run, cfg)
    values = read(run/'metrics.json')
    return dict(stage=cfg['stage'], candidate_id=cfg['candidate_id'], family=cfg['family'],
                seed=cfg['seed'], seed_label=cfg['seed_label'], run_id=cfg['run_id'],
                artifact_run=cfg['run_relpath'], checkpoint_sha256=sha(run/'best.ckpt'),
                AUPRC=values['selection']['AUPRC'], Brier=values['selection']['Brier'],
                best_epoch=values['best_epoch'], epochs=values['epochs'],
                teacher=manifest['teacher'], reused_development_artifact=False, config=cfg)


def registry_save(entries):
    import pandas as pd
    json_write('07_analysis/core_run_registry.json', entries)
    pd.DataFrame([{key: value for key, value in entry.items() if key != 'config'} for entry in entries]).to_csv(
        output('07_analysis/run_index.csv'), index=False)


def freeze_weighted_reference(entries):
    weighted = [entry for entry in entries if entry['stage'] == 10 and entry['family'] == 'weighted']
    check(sorted(entry['seed'] for entry in weighted) == SEEDS, 'Fixed Weighted reference needs all five seeds')
    value = dict(status='FROZEN_FOR_TRAINING_REFERENCE_TEST_SEALED', suite='mainline_retrain_v2',
                 primary_family='weighted', assignment='USER_FIXED_BEFORE_TRAINING_NO_RESELECTION',
                 secondary_families=['concat', 'transformer'],
                 lock_sha256=sha(ROOT/'05_configs/preregistration_lock.json'),
                 seed_checkpoints={entry['seed_label']: dict(seed=entry['seed'], run_id=entry['run_id'],
                    checkpoint=entry['artifact_run']+'/best.ckpt', sha256=entry['checkpoint_sha256'])
                    for entry in weighted}, teacher_mapping='student seedXX -> Weighted seedXX', test_access=False)
    path = output('05_configs/full_reference_manifest.json')
    if path.exists():
        check(read(path) == value, 'The preregistered Weighted reference cannot be changed')
    else:
        json_write(path, value, exclusive=True)


def run(features_only=False):
    from experiment_spec import configs
    from trainer import fit, phase_checks
    from feature_cache import build_features
    from teacher_cache import build_weighted_teachers
    phase_checks()
    catalog = configs()
    check(len(catalog) == 25 and len({c['run_id'] for c in catalog}) == 25,
          'Formal fixed-fit registry must contain exactly 25 unique runs')
    full = [cfg for cfg in catalog if cfg['stage'] == 10]
    proposed = [cfg for cfg in catalog if cfg['stage'] == 12]
    check(len(full) == 15 and len(proposed) == 10, 'Formal fit stage counts differ from preregistration')
    status('FRESH_FORMAL_FEATURE_CACHING', planned_runs=25)
    build_features()
    phase_checks()
    if features_only:
        status('FORMAL_FEATURES_COMPLETE_TEST_SEALED', planned_runs=25)
        return
    entries = []
    for cfg in full:
        status('TRAINING', stage=10, run_id=cfg['run_id'], completed_runs=len(entries), planned_runs=25)
        fit(cfg)
        entries.append(completed_entry(cfg))
        registry_save(entries)
    freeze_weighted_reference(entries)
    phase_checks()
    status('FRESH_SAME_SEED_WEIGHTED_TEACHER_CACHING', completed_runs=15, planned_runs=25)
    teachers = build_weighted_teachers()
    for cfg in proposed:
        status('TRAINING', stage=12, run_id=cfg['run_id'], completed_runs=len(entries), planned_runs=25)
        fit(cfg, teacher=teachers[cfg['seed']])
        entries.append(completed_entry(cfg))
        registry_save(entries)
    phase_checks()
    check(len(entries) == 25 and {e['run_id'] for e in entries} == {c['run_id'] for c in catalog},
          'Formal core run completion mismatch')
    status('CORE_TRAINING_COMPLETE_TEST_SEALED', completed_runs=25, planned_runs=25,
           next_authorized_phase='U13 fixed direct baselines; global model lock required before test',
           final_global_lock_created=False)
    event('core_training_complete_test_sealed', runs=25, test_inferences=0)
    print('CORE_TRAINING_COMPLETE_TEST_SEALED', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Run all 25 fixed fits (default)')
    parser.add_argument('--features-only', action='store_true', help='Only build formal features after the plan lock')
    arguments = parser.parse_args()
    check(not (arguments.run and arguments.features_only), 'Choose one execution mode')
    try:
        registry = read(ROOT/'01_inventory/input_registry.json')
        install_guard(registry['allowed_main_reads'])
        run(features_only=arguments.features_only)
    except Exception as exc:
        status('FAILED_STOP', error=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
