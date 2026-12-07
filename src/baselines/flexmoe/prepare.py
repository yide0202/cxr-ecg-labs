"""Validate authorized frozen inputs and prepare an external Flex-MoE run directory."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True,
                        help='Prepared baseline assets with inputs/ and audit/ metadata')
    args = parser.parse_args()
    workdir, assets = args.workdir.resolve(), args.assets.resolve()
    source = Path(__file__).resolve().parent
    if not assets.is_dir():
        parser.error('The authorized asset directory does not exist')
    if (workdir.is_relative_to(source) or source.is_relative_to(workdir)
            or workdir.is_relative_to(assets) or assets.is_relative_to(workdir)):
        parser.error('Use a separate work directory outside the source and input directories')
    os.environ['TOPIC1_BASELINE_ROOT'] = str(workdir)
    os.environ['TOPIC1_BASELINE_ASSETS'] = str(assets)
    import runtime as r
    r.check(not r.LOCK.exists(), 'A training input record already exists; do not overwrite')
    external = {}

    def pin(relative, expected=None):
        path = (assets / relative).resolve()
        r.check(path.is_relative_to(assets), 'Input path escapes the asset directory')
        r.check(not any(x.lower() in ('test', 'supplementary', 'results', 'predictions')
                        for x in path.relative_to(assets).parts), 'Held-out inputs are not used for fitting')
        actual = r.sha(path)
        if expected is not None:
            r.check(actual == expected, 'Input identity mismatch: ' + relative)
        external[str(path)] = actual
        return path

    checks = r.read(pin('audit/development_input_checks.json'))
    schedule = r.read(pin('audit/training_masks_and_orders.json'))
    r.check(checks['patient_overlap'] == 0, 'Training and validation patients must not overlap')
    for split in ('train', 'validation'):
        pin(f'inputs/cohort/{split}.parquet', checks['cohorts'][split]['sha256'])
    for index, seed in enumerate(r.SEEDS, 1):
        for modality in r.MODALITIES:
            base = f'inputs/features/seed{index:02}/{modality}'
            manifest = r.read(pin(base + '/manifest.json'))
            r.check(manifest['source']['seed'] == seed, 'Frozen encoder seed mismatch')
            for split in ('train', 'validation'):
                rec = manifest['splits'][split]
                r.check(rec['cohort_sha256'] == checks['cohorts'][split]['sha256'],
                        'Feature row order must match the cohort')
                pin(base + f'/{split}.npy', rec['sha256'])
    pairs = [(item['seed'], item['epoch']) for item in schedule]
    r.check(len(pairs) == 250 and set(pairs) == {(s, e) for s in r.SEEDS for e in range(1, 51)},
            'Expected all five seeds and 50 saved per-admission mask allocations')
    for item in schedule:
        r.check(Path(item['path']).parts[:2] == ('inputs', 'training_masks'), 'Unexpected mask path')
        pin(item['path'], item['sha256'])
    r.check(len(external) == 299, 'Prepared input inventory is incomplete')
    r.validate_plan(r.read(source / 'configs/training.json'))
    files = {p.relative_to(source).as_posix(): r.sha(p)
             for p in source.rglob('*') if p.is_file() and p.suffix in ('.py', '.json')}
    r.configure()
    record = dict(files=files, external_read_files=external,
                  plan_sha256=r.sha(source / 'configs/training.json'),
                  planned_runs=5, curriculum_sort_epochs=5,
                  test_and_supplementary_sealed=True)
    r.write(r.LOCK, record, exclusive=True)
    r.LOCK.with_suffix('.sha256').write_text(r.sha(r.LOCK) + '\n', encoding='ascii')
    r.verify_lock()
    print(f'Prepared five-seed Flex-MoE training inputs in {workdir}')


if __name__ == '__main__':
    main()
