"""Isolated frozen-model bridge. No datasets, labels, predictions, or scores loaded.

Exact scientific class files are copied byte-for-byte in source_snapshot. Only
runtime paths/I-O helpers are replaced. All tensor inputs belong to the caller.
"""
from pathlib import Path
import os,sys,json,hashlib,types,random
ROOT=Path(__file__).resolve().parents[1]
MAIN=Path(r'E:\new topic1')
FORMAL=MAIN/'mainline_retrain_v2'
SNAPSHOT=ROOT/'code/source_snapshot'
SEEDS=tuple(range(20260904,20260909))
MODALITIES=('cxr','ecg','labs')
COMBINATIONS=('001','010','100','011','101','110','111')
DIMS={'cxr':2048,'ecg':320,'labs':128}
sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for key,folder in {'TEMP':'tmp','TMP':'tmp','TMPDIR':'tmp','TORCH_HOME':'torch','MPLCONFIGDIR':'matplotlib','XDG_CACHE_HOME':'cache','CUDA_CACHE_PATH':'cuda'}.items():
 p=ROOT/'runtime'/folder;p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def check(value,message):
 if not value:raise RuntimeError(message)
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def guard_mainline_writes(name,args):
 writes=os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND
 if name=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1] or '';flags=args[2] or 0
  writing=any(c in str(mode) for c in 'wax+') or bool(flags&writes)
  if writing and not p.is_relative_to(ROOT):raise PermissionError('Write outside independent topic1_final: '+str(p))
 elif name in ('os.mkdir','os.remove','os.rmdir','os.chmod','os.utime') and isinstance(args[0],(str,bytes,os.PathLike)):
  p=Path(os.fsdecode(args[0])).resolve()
  if not p.is_relative_to(ROOT):raise PermissionError('Mutation outside independent experiment: '+str(p))
 elif name in ('os.rename','os.link','os.symlink'):
  for value in args[:2]:
   if isinstance(value,(str,bytes,os.PathLike)) and not Path(os.fsdecode(value)).resolve().is_relative_to(ROOT):raise PermissionError('Move/link outside experiment')
sys.addaudithook(guard_mainline_writes)
import numpy as np
import torch
from torch import nn

def seed_all(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.use_deterministic_algorithms(True);torch.set_num_threads(4)

# Never import the original module, whose module-scope call writes caches/logs.
check('runtime' not in sys.modules,'Import model_bridge before any legacy runtime')
stub=types.ModuleType('runtime')
for name,val in dict(Path=Path,ROOT=FORMAL,MAIN=MAIN,SEEDS=SEEDS,MODALITIES=MODALITIES,COMBINATIONS=COMBINATIONS,
                    check=check,read=read,sha=sha,seed_all=seed_all,hashlib=hashlib).items():setattr(stub,name,val)
stub.__file__=str(Path(__file__))+'::readonly_runtime_stub'
sys.modules['runtime']=stub
sys.path.insert(0,str(SNAPSHOT))
SOURCE_MANIFEST=read(SNAPSHOT/'SOURCE_MANIFEST.json')
for entry in SOURCE_MANIFEST['copies']:
 check(sha(entry['copy'])==entry['sha256'] and sha(entry['source'])==entry['sha256'],'Source code/copy changed: '+entry['source'])
from encoders import SourceEncoder,sources_for
from masked_transformer import CompleteModel
from baselines_models import CombinationSpecific,DrFuseStyle,MedFuseStyle,ZeroFillAdapter,validate_inputs
LOCK_PATH=FORMAL/'FINAL_MAINLINE_RETRAIN_V2_LOCK.json'
LOCK=read(LOCK_PATH)
check(sha(LOCK_PATH)==LOCK_PATH.with_suffix('.sha256').read_text().split()[0],'Formal lock sidecar mismatch')

class AvailableWeighted(nn.Module):
 """Manual W1/W2: retain P, Q, gate and classifier; only availability reduction differs."""
 def __init__(self,formal_fusion):
  super().__init__();check(formal_fusion.family=='weighted' and not formal_fusion.proposed,'Weighted complete fuser required')
  self.formal_fusion=formal_fusion;self.last_weights=None
 def forward(self,features,mask):
  safe=validate_inputs(features,mask);f=self.formal_fusion
  projected_first={m:f.projection[m](safe[m]) for m in MODALITIES}
  z={m:torch.where(mask[:,i:i+1],projected_first[m],torch.zeros_like(projected_first[m])) for i,m in enumerate(MODALITIES)}
  gate=f.fusion.attention[0](torch.cat([z[m] for m in sorted(z)],dim=-1))
  weights=torch.softmax(gate.masked_fill(~mask,float('-inf')),dim=-1)
  projected=[]
  for i,m in enumerate(MODALITIES):
   q=f.fusion.encoding_projection[m](z[m]);q=torch.where(mask[:,i:i+1],q,torch.zeros_like(q))
   projected.append(weights[:,i:i+1]*q)
  self.last_weights=weights.detach();f.last_weights=weights.detach()
  return f.head(torch.sum(torch.stack(projected),dim=0)).reshape(len(mask))

def binding(method,seed,code=None):
 check(seed in SEEDS,'Unregistered seed')
 alias={'our':'proposed','without_consistency':'proposed_no_consistency','drfuse':'drfuse_style','medfuse':'medfuse_style','w0':'weighted_fusion','w1':'weighted_fusion'}
 candidate=alias.get(method,method)
 if candidate in ('separate','combination_specific'):
  check(code in COMBINATIONS,'Separate route requires a single registered mask');candidate='combination_'+code
 rows=[r for r in LOCK['runs'] if r['seed']==seed and r['config']['candidate_id']==candidate]
 check(len(rows)==1,'Ambiguous formal checkpoint')
 r=rows[0];path=FORMAL/r['checkpoint'];check(sha(path)==r['checkpoint_sha256'],'Checkpoint hash mismatch')
 return dict(method=method,seed=seed,code=code,checkpoint=str(path),checkpoint_sha256=r['checkpoint_sha256'],config=r['config'],run_id=r['run_id'])

def load_fusion(method,seed,code=None,device='cuda'):
 b=binding(method,seed,code);cfg=b['config'];seed_all(seed)
 if cfg['stage']==13:
  if cfg['family']=='combination_specific':model=CombinationSpecific(cfg['combination'])
  elif cfg['family']=='drfuse_style':model=DrFuseStyle()
  elif cfg['family']=='medfuse_style':model=MedFuseStyle()
  else:raise ValueError('Unknown registered U13 family')
 else:model=CompleteModel(cfg,encoders=None)
 state=torch.load(b['checkpoint'],map_location='cpu',weights_only=False)
 check(state['config']==cfg,'Checkpoint/config mismatch');model.load_state_dict(state['model'],strict=True)
 if method=='w0':model=ZeroFillAdapter(model.fusion)
 elif method=='w1':model=AvailableWeighted(model.fusion)
 return model.to(device=device,dtype=torch.float32).eval().requires_grad_(False),b

def load_encoder(modality,seed,device='cuda'):
 check(modality in MODALITIES and seed in SEEDS,'Encoder key invalid');seed_all(seed)
 source=sources_for('C2',seed)[modality]
 model=SourceEncoder(source,modality).to(device=device,dtype=torch.float32).eval().requires_grad_(False)
 return model,dict(modality=modality,seed=seed,source=source)

def frozen_digest(model):
 h=hashlib.sha256()
 for key,tensor in sorted(model.state_dict().items()):
  t=tensor.detach().cpu().contiguous();h.update(key.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode());h.update(t.numpy().tobytes())
 return h.hexdigest()
