"""Training runtime for frozen-feature SimMLM and CMF-SMD experiments."""
from pathlib import Path
import os,sys,json,hashlib,random,time
ROOT=Path(os.environ.get('TOPIC1_BASELINE_ROOT', Path.cwd()/'baseline_runs')).resolve()
SEEDS=list(range(20260904,20260909))
COMBINATIONS=('001','010','100','011','101','110','111')
MODALITIES=('cxr','ecg','labs')
def check(ok,msg):
 if not ok:raise RuntimeError(msg)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def output(p):
 p=Path(p);p=(ROOT/p).resolve() if not p.is_absolute() else p.resolve()
 check(p.is_relative_to(ROOT),'Write outside independent root: '+str(p))
 return p
def write(p,x,exclusive=False):
 p=output(p);p.parent.mkdir(parents=True,exist_ok=True)
 if exclusive:check(not p.exists(),'Existing artifact may not be overwritten: '+str(p))
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def configure():
 check('TOPIC1_BASELINE_ROOT' in os.environ,'Set TOPIC1_BASELINE_ROOT to the prepared external working directory')
 repository=Path(__file__).resolve().parents[2]
 check(not ROOT.is_relative_to(repository) and not repository.is_relative_to(ROOT),'Training work directory must be separate from the repository')
 for name in ['TEMP','TMP','TMPDIR']:
  p=output('runtime/tmp');p.mkdir(parents=True,exist_ok=True);os.environ[name]=str(p)
 for name,rel in [('TORCH_HOME','runtime/torch'),('CUDA_CACHE_PATH','runtime/cuda'),('MPLCONFIGDIR','runtime/matplotlib')]:
  p=output(rel);p.mkdir(parents=True,exist_ok=True);os.environ[name]=str(p)
 os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
 os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
def seed_all(seed):
 import numpy as np,torch
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.use_deterministic_algorithms(True);torch.set_num_threads(4)
def state_digest(model):
 h=hashlib.sha256()
 for name,x in model.state_dict().items():
  h.update(name.encode());h.update(x.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def training_read_guard():
 """Seal source projects and local evaluation inputs during model fitting."""
 source=Path(read(ROOT/'configs/input_roots.json')['source_root']).resolve()
 venv=(source/'.venv').resolve()
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,os.PathLike)):return
  try:p=Path(os.fsdecode(args[0])).resolve()
  except (ValueError,OSError):return
  if p.is_relative_to(source) and not p.is_relative_to(venv):
   raise PermissionError('Training cannot read the original source project: '+str(p))
  if p.is_relative_to(ROOT) and any(part.lower() in ('test','supplementary','supplementary_evaluation') for part in p.parts):
   raise PermissionError('Evaluation data sealed during training: '+str(p))
 sys.addaudithook(audit)
