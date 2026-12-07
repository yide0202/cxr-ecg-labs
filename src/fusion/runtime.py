"""Experiment-only filesystem guard and immutable artifact helpers."""
from pathlib import Path
import os, sys, json, hashlib, time, random

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path(__import__('os').environ['TOPIC1_SOURCE_ROOT']).resolve()
DEVELOPMENT = Path(__import__('os').environ['TOPIC1_EXPERIMENTS_ROOT'] + '/transformer_max_explore_v2').resolve()
COHORT = '02_cohort/g3_storetime/cohort_index_v1.parquet'
COHORT_SHA = 'ba84d8afbcfdc6d23f72fac9ab3f2d9375991ddfae3004507aede28b2e8ca0a7'
SEEDS = list(range(20260904, 20260909))
MODALITIES = ('cxr', 'ecg', 'labs')
COMBINATIONS = ('001', '010', '100', '011', '101', '110', '111')

def check(ok, message):
    if not ok: raise RuntimeError(message)

def output(path):
    p = (ROOT / path).resolve()
    check(p.is_relative_to(ROOT), 'Write escapes mainline_retrain_v2: ' + str(p))
    return p

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def json_write(path, value, exclusive=False):
    p = output(path); p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    if exclusive:
        with p.open('x', encoding='utf-8') as f: f.write(text)
    else:
        tmp = p.with_suffix(p.suffix + '.tmp')
        tmp.write_text(text, encoding='utf-8'); tmp.replace(p)

def event(kind, **values):
    p = output('01_inventory/access_audit.jsonl'); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('a', encoding='utf-8') as f:
        f.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), event=kind, **values), ensure_ascii=False, allow_nan=False) + '\n')

def split_check(split):
    if split not in ('train', 'validation'):
        event('denied_split', requested=str(split)); raise ValueError('Only train/validation are permitted')

def configure_runtime():
    sys.dont_write_bytecode = True
    for name, folder in {'TEMP':'runtime/tmp','TMP':'runtime/tmp','TORCH_HOME':'runtime/torch',
            'MPLCONFIGDIR':'runtime/matplotlib','XDG_CACHE_HOME':'runtime/cache',
            'CUDA_CACHE_PATH':'runtime/cuda'}.items():
        p = output(folder); p.mkdir(parents=True, exist_ok=True); os.environ[name] = str(p)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

def install_guard(allowed_main):
    """Python I/O deny-list plus an exact allow-list for mainline inputs.

    Native mmap/Arrow/Torch writes additionally use output() at every call site.
    Mainline size/mtime snapshots independently detect native/external mutations.
    This is defense in depth, not an OS sandbox claim.
    """
    allowed = {(MAIN / p).resolve() for p in allowed_main}
    writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    def guard(name, args):
        if name == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(args[0])).resolve(); mode = args[1]; flags = args[2] or 0
            writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or flags & writes
            if writing and not p.is_relative_to(ROOT):
                raise PermissionError('Independent experiment write guard: ' + str(p))
            if not writing and p.is_relative_to(DEVELOPMENT):
                raise PermissionError('Development artifacts forbidden in formal fitting: ' + str(p))
            if not writing and p.is_relative_to(MAIN) and not p.is_relative_to(ROOT) and not p.is_relative_to(MAIN/'.venv') and p not in allowed:
                raise PermissionError('Unregistered mainline read: ' + str(p))
        elif name in ('os.remove', 'os.rmdir', 'os.mkdir', 'os.chmod', 'os.utime'):
            if isinstance(args[0], (str, bytes, os.PathLike)):
                p = Path(os.fsdecode(args[0])).resolve()
                if not p.is_relative_to(ROOT): raise PermissionError('Mutation outside experiment: ' + str(p))
        elif name in ('os.rename', 'os.link', 'os.symlink'):
            for arg in args[:2]:
                if isinstance(arg, (str, bytes, os.PathLike)):
                    if not Path(os.fsdecode(arg)).resolve().is_relative_to(ROOT):
                        raise PermissionError('Move/link outside independent experiment')
    sys.addaudithook(guard)
    event('guard_installed', main_read_allowlist=sorted(str(p.relative_to(MAIN)).replace('\\','/') for p in allowed),
          writes_root=str(ROOT), test_split_allowed=False)

def seed_all(seed):
    import numpy as np, torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)

def main_stats():
    result = {}
    # No contents of test files are read. Raw archives and the environment are not
    # experiment outputs; all scientific mainline directories are covered.
    folders = ['01_inventory','02_cohort','03_processed','04_masks','05_configs','06_runs',
               '07_analysis','08_figures','09_tables','10_manuscript','src','tests']
    for folder in folders:
        for p in (MAIN/folder).rglob('*'):
            if p.is_file():
                st=p.stat(); result[p.relative_to(MAIN).as_posix()] = [st.st_size, st.st_mtime_ns]
    return result

def verify_protected():
    before = read(ROOT/'01_inventory/mainline_stat_snapshot.json')
    now = main_stats()
    changes = [p for p in sorted(set(before)|set(now)) if before.get(p)!=now.get(p)]
    check(not changes, 'Mainline file mutation detected: ' + repr(changes[:20]))

def verify_lock():
    lock=read(ROOT/'05_configs/preregistration_lock.json')
    for p,h in lock['files'].items(): check(sha(ROOT/p)==h, 'Locked file changed: '+p)
    return lock

def verify_u11():
    identity=read(ROOT/'01_inventory/u11_identity.json')
    for p,h in identity['files'].items():
        check(sha(MAIN/p)==h, 'U11 frozen identity changed: '+p)
    return identity

configure_runtime()
