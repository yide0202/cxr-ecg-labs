"""New actual-mask calibration. Pure reuse of locked mature statsmodels GLM."""
from pathlib import Path
import ast,os,sys,json,hashlib,warnings
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1];TOP=R.parent;S=R/'s07'
Q=TOP.parent/'Topic1_问题7_概率校准实验'
sys.path.insert(0,str(Q/'vendor/python'))
import numpy as np,pandas as pd,statsmodels.api as sm
from scipy.special import expit
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning
from expanded_statistics import metric3,receipt_files,verify_pinned,require,interval as base_interval,sha
SEEDS=list(range(20260904,20260909));CODES=['001','010','100','011','101','110','111'];REPS=2000
METRICS=['Mortality','MeanPred','Bias','CITL','Slope','Brier','NLL','AUROC','AUPRC','AbsBias']
SOURCE=TOP/'s07/code/s07_common.py'
scope=dict(np=np,sm=sm,warnings=warnings,PerfectSeparationWarning=PerfectSeparationWarning)
tree=ast.parse(SOURCE.read_text(encoding='utf-8-sig'))
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fit_glm']
require(len(nodes)==1,'Originalfit missing')
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),'exec'),scope)
fit_glm=scope['fit_glm']

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def jsonclean(v):
 if isinstance(v,dict):return {k:jsonclean(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [jsonclean(x) for x in v]
 if isinstance(v,(float,np.floating)) and not np.isfinite(v):return None
 if isinstance(v,np.generic):return v.item()
 return v
def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(jsonclean(v),f,ensure_ascii=False,indent=2,allow_nan=False,default=str)
def csv(rows,p):
 require(not Path(p).exists(),'Refuseoverwrite '+str(p));pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig')
def ci(v):return base_interval(v)
def strictmean(v,axis=0):return np.where(np.isfinite(v).all(axis),np.mean(v,axis=axis),np.nan)
def guard(mode):
 def hook(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  raw=os.fsdecode(args[0]);p=Path(raw).resolve();md=args[1] or '';flags=args[2] or 0
  if raw.lower() in ('nul',r'\\.\nul'):return
  writing=any(x in str(md) for x in 'wax+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
  if writing:require(p.is_relative_to(R),'Writeoutside新目录')
  elif any(x.lower()=='test' for x in p.parts) or 'internal251' in str(p).lower():raise PermissionError('Internal251blocked')
  if mode=='fit' and not writing and (p.is_relative_to(S/'evaluation') or p.is_relative_to(TOP/'s07/statistics') or p.is_relative_to(Q/'inputs/evaluation')):raise PermissionError('Evaluationaccessduringfit')
 sys.addaudithook(hook)
def check_plan():
 plan=read(R/'inventory/EXPANDED_S07_IMPLEMENTATION_LOCK.json')
 for f,h in plan['code_hashes'].items():require(sha(R/'code'/f)==h,'S07codechanged '+f)
 require(sha(SOURCE)==plan['original_glm_source_sha256'],'OriginalGLMsourcechanged')
 require(sha(R/'config/EXPANSION_PROTOCOL_LOCK.json')==plan['protocol_sha256'],'Protocolchanged')
 return plan
def gate_joint():
 p=R/'inventory/JOINT_VALIDATION_COMPLETE.json';q=read(p)
 require(q['status']=='COMPLETE','Jointvalidationincomplete')
 return sha(p)
def role_data(role):
 """Column-filtered identity/time/label and predicate-filtered predictions."""
 dl=read(R/'inventory/INPUT_COHORT_LOCK.json');f=R/'data/cohort_expanded.parquet'
 verify_pinned(f,receipt_files(dl,R/'data'))
 c=pd.read_parquet(f,filters=[('role','==',role)])
 c=c[c.eligible_inference].sort_values('row_id').reset_index(drop=True);c['mask']=c['mask'].astype(str).str.zfill(3)
 require(c.hadm_id.is_unique and c.role.eq(role).all(),'roleidentity')
 rec=read(R/'predictions/INFERENCE_COMPLETE.json');require(rec['status'].startswith('COMPLETE'),'Inferenceincomplete')
 pinned=receipt_files(rec,R/'predictions');z=np.empty((5,len(c)));hashes={}
 for i,seed in enumerate(SEEDS):
  p=R/'predictions'/f'{seed}_actual.parquet';verify_pinned(p,pinned);hashes[p.name]=sha(p)
  g=pd.read_parquet(p,filters=[('role','==',role)]).set_index('hadm_id').loc[c.hadm_id].reset_index();g['mask']=g['mask'].astype(str).str.zfill(3)
  require(len(g)==len(c) and g.seed.eq(seed).all(),'seed rows')
  for k in ['subject_id','hadm_id','sample_id_hash','label','role','mask']:require(np.array_equal(g[k],c[k]),'alignment '+k)
  z[i]=g.logit;require(np.isfinite(z[i]).all(),'nonfinite logit')
  require(np.max(abs(expit(z[i])-g.probability))<1e-7,'logitprobability')
 return c,z,hashes
def point_metrics(y,z,w=None,diagnostics=True):
 y=np.asarray(y,float);z=np.asarray(z,float);w=np.ones(len(y)) if w is None else np.asarray(w,float)
 out=np.full(10,np.nan)
 if not len(y) or not np.isfinite(z).all() or w.sum()<=0:return out
 p=expit(z);n=w.sum();out[0]=w@y/n;out[1]=w@p/n;out[2]=out[1]-out[0];out[9]=abs(out[2]);m=metric3(y,p,w)[0]
 out[5]=m[2];out[6]=w@(np.logaddexp(0,z)-y*z)/n;out[7:9]=m[[1,0]]
 if diagnostics:
  it=fit_glm(y,z,w,kind='offset');sl=fit_glm(y,z,w,kind='two')
  out[3]=it['alpha'];out[4]=sl['beta']
 return out
def grouped_draws(c,seed,out):
 """Unstratified patient-bootstrap, shared between masks. No subgroup retries."""
 y=c.label.to_numpy(float);sub,inv=np.unique(c.subject_id,return_inverse=True);rng=np.random.default_rng(seed)
 pc=np.lib.format.open_memmap(out,mode='w+',dtype=np.uint16,shape=(REPS,len(sub)));cp=np.bincount(inv,weights=y);cn=np.bincount(inv,weights=1-y)
 both=np.unique(y).size==2;done=rejected=0
 while done<REPS:
  q=np.bincount(rng.integers(len(sub),size=len(sub)),minlength=len(sub))
  if both and (q@cp<=0 or q@cn<=0):rejected+=1;require(rejected<REPS*10,'Excessrejections');continue
  require(q.max()<65536,'countoverflow');pc[done]=q;done+=1
 pc.flush();return sub,inv,pc,rejected
