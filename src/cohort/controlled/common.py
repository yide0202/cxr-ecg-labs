"""Isolated I/O for the approved supplemental evaluation; legacy sources read-only."""
from pathlib import Path
import hashlib, json, os, sys, time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
MAIN = BASE / 'mainline_retrain_v2'
INV = BASE / '01_inventory/external_validation/all_admission_inventory_20260916'
ECGROOT = Path(__import__('os').environ['TOPIC1_RAW_ECG_ROOT'])
SYM = next((BASE/'00_raw_readonly').glob('symile-mimic-*/symile_mimic_data.csv')).parent
LAB = BASE / '03_processed/labs/v2_storetime'
SEEDS = list(range(20260904, 20260909))
COMBINATIONS = ('001','010','100','011','101','110','111')
RATES = (.1,.3,.5,.7,.9)
sys.dont_write_bytecode = True
sys.path[:0] = [str(MAIN/'src'), str(BASE), str(BASE/'src/data')]

def runtime():
    for key, name in {'TEMP':'tmp','TMP':'tmp','TORCH_HOME':'torch','MPLCONFIGDIR':'matplotlib',
                      'XDG_CACHE_HOME':'cache','CUDA_CACHE_PATH':'cuda'}.items():
        p = HERE/'runtime'/name
        p.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(p)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def write(p, value):
    p = (HERE/p).resolve()
    assert p.is_relative_to(HERE)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(p)

def log(phase, **values):
    obj = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), phase=phase, **values)
    print(json.dumps(obj, ensure_ascii=False), flush=True)
    with (HERE/'progress.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False)+'\n')

runtime()
