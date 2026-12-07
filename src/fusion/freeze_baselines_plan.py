"""Prepare fixed U13 configs and synthetic receipts; freeze only after independent review.

    python -B src/freeze_u13_plan.py --prepare --preflight
    python -B src/freeze_u13_plan.py --freeze --audit 01_inventory/U13_EXPERIMENT_AUDIT.json

Neither mode trains models, opens clinical datasets, nor unlocks test. The
synthetic child is application-guarded against clinical data/checkpoint reads.
"""
from runtime import *
import argparse
import ast
import importlib.util
import subprocess
import traceback
import uuid

PLAN = '05_configs/u13_fixed_plan.json'
CONFIG_DIR = '05_configs/u13_runs'
LOCK = '05_configs/u13_preregistration_lock.json'
LOCK_SHA = '05_configs/u13_preregistration_lock.sha256'
PREFLIGHT = '01_inventory/u13_preflight.json'
DEFAULT_AUDIT = '01_inventory/U13_EXPERIMENT_AUDIT.json'
SOURCE_MANIFEST = '00_sources/u13/u13_source_manifest.json'
NOTES = ['00_sources/u13/U13_OFFICIAL_SOURCE_AND_ADAPTATION_NOTE.md',
         '00_sources/u13/adaptation_note.md']
CODE = ['src/u13_spec.py', 'src/u13_models.py', 'src/u13_trainer.py',
        'src/u13_runner.py', 'src/freeze_u13_plan.py']
TESTS = ['tests/test_u13_models.py']
SENTINEL = 'U13_SYNTHETIC_RESULT_JSON='


def ensure_pre_freeze():
    check(not output(LOCK).exists() and not output(LOCK_SHA).exists(),
          'U13 is already locked or partially locked; do not alter preparation/preflight')
    check(not output('FINAL_MAINLINE_RETRAIN_V2_LOCK.json').exists(),
          'Global final model lock exists; U13 preparation may not restart')


def source_files():
    manifest = read(ROOT / SOURCE_MANIFEST)
    result = []
    for item in manifest['files']:
        path = '00_sources/u13/' + item['repo'] + '/' + item['path']
        check(sha(output(path)) == item['sha256'], 'Pinned U13 official source changed: ' + path)
        result.append(path)
    check(len(result) == 11 and len(set(result)) == 11, 'U13 pinned source count changed')
    return result


def fixed_files():
    from baselines_spec import configs
    return sorted(set(CODE + TESTS + NOTES + [PLAN, SOURCE_MANIFEST]
                      + [CONFIG_DIR + '/' + cfg['run_id'] + '.json' for cfg in configs()]
                      + source_files()))


def assert_not_core_target(path):
    core = read(ROOT / '05_configs/preregistration_lock.json')
    relative = output(path).relative_to(ROOT).as_posix()
    check(relative not in core['files'] and relative != '05_configs/preregistration_lock.json',
          'U13 may not modify a core-lock file: ' + relative)


def save_identical_or_new(path, value):
    assert_not_core_target(path)
    destination = output(path)
    if destination.exists():
        check(read(destination) == value, 'Existing U13 preparation differs; preserve it and stop: ' + str(path))
    else:
        json_write(destination, value, exclusive=True)


def prepare():
    from baselines_spec import configs, templates
    ensure_pre_freeze()
    core_before = sha(ROOT / '05_configs/preregistration_lock.json')
    catalog = configs()
    check(len(catalog) == 45 and len({cfg['run_id'] for cfg in catalog}) == 45,
          'Expected exactly 45 fixed U13 runs')
    for cfg in catalog:
        check(not output(cfg['run_relpath']).exists(), 'U13 training artifacts already exist before plan lock')
    source_files()
    save_identical_or_new(PLAN, templates())
    for cfg in catalog:
        save_identical_or_new(CONFIG_DIR + '/' + cfg['run_id'] + '.json', cfg)
    expected = {cfg['run_id'] + '.json' for cfg in catalog}
    check({path.name for path in output(CONFIG_DIR).glob('*.json')} == expected,
          'U13 config directory contains missing or extra configurations')
    check(sha(ROOT / '05_configs/preregistration_lock.json') == core_before, 'Core lock changed during U13 preparation')
    print('U13_FIXED_PLAN_AND_45_CONFIGS_PREPARED_TEST_SEALED_NO_LOCK', flush=True)


def validate_prepared():
    from baselines_spec import configs, templates
    check(read(ROOT / PLAN) == templates(), 'U13 fixed plan/template mismatch')
    catalog = configs()
    for cfg in catalog:
        check(read(ROOT / CONFIG_DIR / (cfg['run_id'] + '.json')) == cfg,
              'Saved U13 run config differs: ' + cfg['run_id'])
    check({path.name for path in output(CONFIG_DIR).glob('*.json')}
          == {cfg['run_id'] + '.json' for cfg in catalog}, 'U13 saved config set differs')
    return catalog


def install_synthetic_guard():
    # No original scientific artifact is allowlisted. Venv/package code stays readable.
    install_guard([])
    forbidden = [output(prefix) for prefix in ('02_cohort', '03_processed', '04_masks', '06_runs', '07_analysis')]
    data_suffixes = {'.npy', '.npz', '.parquet', '.ckpt', '.pt', '.pth', '.pkl', '.pickle', '.csv'}

    def synthetic_guard(name, args):
        if name != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1], args[2] or 0
        writing = (isinstance(mode, str) and any(char in mode for char in 'wax+')) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        if not writing and path.is_relative_to(ROOT):
            if any(path.is_relative_to(prefix) for prefix in forbidden) or path.suffix.lower() in data_suffixes:
                raise PermissionError('Synthetic U13 preflight forbids data/checkpoint reads: ' + str(path))
    sys.addaudithook(synthetic_guard)


def synthetic_child():
    import unittest
    install_synthetic_guard()
    path = output(TESTS[0])
    module_spec = importlib.util.spec_from_file_location('u13_synthetic_preflight_tests', path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    import torch
    payload = dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests_run=result.testsRun,
                   failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
                   expected_failures=len(result.expectedFailures), unexpected_successes=len(result.unexpectedSuccesses),
                   device='CPU', synthetic_only=True, test_data_access=False, checkpoints_loaded=False,
                   python=sys.version, executable=sys.executable, torch=torch.__version__,
                   cuda_runtime=torch.version.cuda, cuda_device_execution=False)
    print(SENTINEL + json.dumps(payload, allow_nan=False), flush=True)
    return 0 if result.wasSuccessful() else 1


def text_receipt(path, value):
    assert_not_core_target(path)
    with output(path).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(value)


def preflight():
    ensure_pre_freeze()
    validate_prepared()
    input_paths = fixed_files()
    before = {path: sha(ROOT / path) for path in input_paths}
    core_before = sha(ROOT / '05_configs/preregistration_lock.json')
    attempt = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    folder = output('01_inventory/u13_preflight_attempts/' + attempt)
    folder.mkdir(parents=True)
    command = [sys.executable, '-B', str(output('src/freeze_u13_plan.py')), '--synthetic-child']
    receipt = dict(status='RUNNING', synthetic_only=True, test_access=False, training_started=False,
                   final_lock_created=False, command=command, parent_command=[sys.executable, *sys.argv],
                   cwd=str(ROOT), started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                   core_lock_sha256=core_before, checked_input_hashes=before, attempt=attempt,
                   data_access_guard='Python audit hooks deny original scientific reads and local clinical/cache/checkpoint paths; not an OS sandbox claim')
    json_write(folder / 'request.json', receipt, exclusive=True)
    started = time.monotonic()
    try:
        ast_result = []
        for relative in CODE + TESTS:
            path = output(relative)
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
            ast_result.append(dict(path=relative, status='PASS', sha256=before[relative]))
        environment = dict(os.environ)
        environment['PYTHONDONTWRITEBYTECODE'] = '1'
        completed = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                                   text=True, encoding='utf-8', errors='replace', timeout=300)
        text_receipt(folder / 'stdout.log', completed.stdout)
        text_receipt(folder / 'stderr.log', completed.stderr)
        payloads = [line[len(SENTINEL):] for line in completed.stdout.splitlines() if line.startswith(SENTINEL)]
        check(len(payloads) == 1, 'Synthetic child did not emit exactly one structured result')
        result = json.loads(payloads[0])
        check(completed.returncode == 0 and result['status'] == 'PASS' and result['tests_run'] == 9
              and result['failures'] == 0 and result['errors'] == 0 and result['skipped'] == 0,
              'U13 synthetic preflight did not pass all nine tests')
        after = {path: sha(ROOT / path) for path in input_paths}
        check(before == after, 'U13 source/config changed during preflight')
        check(sha(ROOT / '05_configs/preregistration_lock.json') == core_before, 'Core lock changed during U13 preflight')
        receipt.update(status='PASS', ast_checks=ast_result, synthetic_result=result,
                       exit_code=completed.returncode, seconds=time.monotonic() - started,
                       completed=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                       code_and_configs_unchanged=True, core_lock_unchanged=True,
                       artifacts={path.relative_to(ROOT).as_posix(): sha(path)
                                  for path in (folder / 'request.json', folder / 'stdout.log', folder / 'stderr.log')})
        json_write(folder / 'result.json', receipt, exclusive=True)
        receipt['attempt_result'] = dict(path=(folder / 'result.json').relative_to(ROOT).as_posix(),
                                         sha256=sha(folder / 'result.json'))
        assert_not_core_target(PREFLIGHT)
        json_write(PREFLIGHT, receipt)
        print('U13_SYNTHETIC_PREFLIGHT_PASS_9_TESTS_6_AST_FILES_TEST_SEALED_NO_LOCK', flush=True)
    except Exception as exc:
        receipt.update(status='FAILED_STOP', error=repr(exc), traceback=traceback.format_exc(),
                       seconds=time.monotonic() - started, failed=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        # Every failed attempt remains immutable; never silently retry training.
        if not (folder / 'result.json').exists():
            json_write(folder / 'result.json', receipt, exclusive=True)
        assert_not_core_target(PREFLIGHT)
        json_write(PREFLIGHT, receipt)
        raise


def freeze(audit_path):
    from baselines_spec import configs
    from baselines_trainer import verify_u13_lock
    # Existing locks are verified, never refreshed to bless modified files.
    if output(LOCK).exists():
        verify_u13_lock()
        expected = sha(ROOT / LOCK) + '  u13_preregistration_lock.json\n'
        check(output(LOCK_SHA).read_text(encoding='ascii') == expected, 'Existing U13 lock sidecar missing/changed')
        print('U13_PLAN_ALREADY_LOCKED_VERIFIED_NO_MUTATION', flush=True)
        return
    ensure_pre_freeze()
    validate_prepared()
    registry = read(ROOT / '01_inventory/input_registry.json')
    install_guard(registry['allowed_main_reads'])
    verify_lock()
    verify_u11()
    verify_protected()
    receipt = read(ROOT / PREFLIGHT)
    check(receipt['status'] == 'PASS' and receipt['synthetic_only'] is True
          and receipt['test_access'] is False and receipt['training_started'] is False,
          'A passing synthetic-only U13 preflight is required')
    current = fixed_files()
    check(set(receipt['checked_input_hashes']) == set(current), 'U13 preflight input set differs from current fixed inputs')
    for path, expected in receipt['checked_input_hashes'].items():
        check(sha(ROOT / path) == expected, 'U13 implementation changed after preflight: ' + path)
    check(receipt['core_lock_sha256'] == sha(ROOT / '05_configs/preregistration_lock.json'), 'Core lock differs from U13 preflight')
    for path, expected in receipt['artifacts'].items():
        check(sha(ROOT / path) == expected, 'U13 preflight trace changed: ' + path)
    check(sha(output(receipt['attempt_result']['path'])) == receipt['attempt_result']['sha256'], 'U13 preflight attempt result changed')
    audit_file = output(audit_path)
    check(audit_file.is_relative_to(output('01_inventory')), 'U13 review must be an inventory audit artifact')
    audit = read(audit_file)
    check(audit['verdict'] in ('PASS', 'WARN') and audit['launch_blocking_count'] == 0,
          'Independent U13 code review has not cleared launch blockers')
    audited = audit['audited_input_hashes']
    required_review = set(CODE + TESTS + NOTES + [PLAN, SOURCE_MANIFEST])
    check(required_review.issubset(audited), 'Independent U13 review omits required implementation/plan/source files')
    for path, expected in audited.items():
        check(sha(output(path)) == expected, 'Independently audited U13 input changed: ' + path)
    all_files = sorted(set(current + [PREFLIGHT, '05_configs/preregistration_lock.json',
                        '01_inventory/input_registry.json', '01_inventory/u11_identity.json',
                        audit_file.relative_to(ROOT).as_posix(), receipt['attempt_result']['path']]
                        + list(receipt['artifacts'])))
    lock = dict(status='PREREGISTERED_FIXED_U13_TEST_SEALED', suite='mainline_retrain_v2',
                created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), files={path: sha(ROOT / path) for path in all_files},
                expected_training_runs=45, zero_fill_adapters=15, seeds=SEEDS,
                core_lock_sha256=sha(ROOT / '05_configs/preregistration_lock.json'),
                audit_path=audit_file.relative_to(ROOT).as_posix(),
                checkpoint_selection='validation AUPRC descending; exact tie Brier ascending; fixed configuration only',
                test_access=False, unlocks_test=False, model_selection=False,
                formal_training_started=False, configuration_count=len(configs()))
    assert_not_core_target(LOCK)
    assert_not_core_target(LOCK_SHA)
    json_write(LOCK, lock, exclusive=True)
    with output(LOCK_SHA).open('x', encoding='ascii', newline='\n') as stream:
        stream.write(sha(ROOT / LOCK) + '  u13_preregistration_lock.json\n')
    verify_u13_lock()
    print('FIXED_U13_PLAN_LOCKED_TEST_SEALED_NO_TRAINING', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--audit', default=DEFAULT_AUDIT)
    parser.add_argument('--synthetic-child', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.synthetic_child:
        check(not (args.prepare or args.preflight or args.freeze), 'Synthetic child cannot prepare/freeze')
        raise SystemExit(synthetic_child())
    check(args.prepare or args.preflight or args.freeze, 'Choose --prepare/--preflight or explicit --freeze')
    check(not (args.freeze and (args.prepare or args.preflight)), 'Freeze must be a separate command after review')
    if args.prepare:
        prepare()
    if args.preflight:
        preflight()
    if args.freeze:
        freeze(args.audit)


if __name__ == '__main__':
    main()
