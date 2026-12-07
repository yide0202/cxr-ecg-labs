"""Launch a baseline using its prepared external training directory."""
from pathlib import Path
import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('simmlm', 'cmf', 'flexmoe'))
    parser.add_argument('--workdir', required=True, type=Path)
    parser.add_argument('--assets', type=Path,
                        help='Prepared train/validation asset directory; required for Flex-MoE')
    parser.add_argument('--seed', type=int, choices=range(20260904, 20260909))
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    workdir = args.workdir.resolve()
    if not workdir.is_dir():
        parser.error('Run the preparation command before training')
    if workdir.is_relative_to(repository) or repository.is_relative_to(workdir):
        parser.error('Use an external training directory')
    source = repository / 'src/baselines'
    if args.method == 'flexmoe':
        if args.assets is None or not args.assets.is_dir():
            parser.error('Flex-MoE requires --assets with the prepared baseline inputs')
        entry = source / 'flexmoe/train.py'
    else:
        entry = source / f'train_{args.method}.py'
    env = os.environ.copy()
    env['TOPIC1_BASELINE_ROOT'] = str(workdir)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    if args.assets is not None:
        env['TOPIC1_BASELINE_ASSETS'] = str(args.assets.resolve())
    command = [sys.executable, '-B', str(entry)]
    if args.seed is not None:
        command += ['--seed', str(args.seed)]
    return subprocess.call(command, cwd=workdir, env=env)


if __name__ == '__main__':
    raise SystemExit(main())
