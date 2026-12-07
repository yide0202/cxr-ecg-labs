"""S07 fixed unregularized logistic recalibration; source assets read-only."""
import os,sys,json,hashlib,warnings
from pathlib import Path
ROOT=Path(r'C:\Users\bjyid\Desktop\Topic1投稿\topic1_final')
D=ROOT/'s07'
Q=ROOT.parent/'Topic1_问题7_概率校准实验'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
 os.environ[k]='1'
sys.dont_write_bytecode=True
sys.path.insert(0,str(Q/'vendor/python'))
import numpy as np,pandas as pd,statsmodels.api as sm
from scipy.special import expit
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning
SEEDS=list(range(20260904,20260909)); COMBS=['001','010','100','011','101','110','111'];R=2000
METRICS=['Mortality','MeanPred','Bias','CITL','Slope','Brier','NLL','AUROC','AUPRC','AbsBias']
READS=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def loadjson(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):
 p=Path(p);assert not p.exists(),('no overwrite',str(p));p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def csv(df,p):
 assert not Path(p).exists(),('no overwrite',str(p));df.to_csv(p,index=False,encoding='utf-8-sig')
def guard(mode):
 def f(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  name=os.fsdecode(args[0])
  if name.lower() in ('nul','nul:','\\\\.\\nul'):return
  p=Path(name).resolve();md=args[1] or '';flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
  writing=any(x in str(md) for x in ('w','a','+','x')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing and not p.is_relative_to(D):raise PermissionError('WRITE OUTSIDE S07 '+str(p))
  if 'internal251' in str(p).lower():raise PermissionError('INTERNAL251 FORBIDDEN '+str(p))
  if mode=='fit' and (p.is_relative_to(Q/'inputs/evaluation') or p.is_relative_to(Q/'statistics')):raise PermissionError('EVALUATION READ BEFORE LOCK '+str(p))
  if mode=='fit' and p.is_relative_to(Path(r'E:\new topic1')) and not p.is_relative_to(Path(r'E:\new topic1\.venv')):raise PermissionError('FIT MAY NOT READ MAINLINE DATA '+str(p))
  if p.is_relative_to(Q) or p.is_relative_to(D):READS.append({'path':str(p),'write':writing})
 sys.addaudithook(f)
def fit_glm(y,z,w=None,kind='two',positive=False):
 y=np.asarray(y,float);z=np.asarray(z,float);w=np.ones_like(y) if w is None else np.asarray(w,float)
 fail={'valid':False,'alpha':np.nan,'beta':np.nan,'se_alpha':np.nan,'se_beta':np.nan,'iterations':0,'converged':False,'warnings':[],'reason':''}
 if not(np.isfinite(z).all() and np.isfinite(w).all() and (w>=0).all()):return dict(fail,reason='nonfinite_input')
 if w@y<=0 or w@(1-y)<=0:return dict(fail,reason='single_class')
 try:
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   x=np.column_stack([np.ones(len(y)),z]) if kind=='two' else np.ones((len(y),1))
   fit=sm.GLM(y,x,family=sm.families.Binomial(),freq_weights=w,offset=None if kind=='two' else z).fit(maxiter=100,tol=1e-10)
  warns=[dict(category=type(v.message).__name__,message=str(v.message)) for v in caught]
  sep=any(issubclass(v.category,PerfectSeparationWarning) for v in caught)
  a=float(fit.params[0]);b=float(fit.params[1]) if kind=='two' else 1.;sa=float(fit.bse[0]);sb=float(fit.bse[1]) if kind=='two' else 0.
  reason='perfect_separation' if sep else 'nonconvergence' if not fit.converged else 'nonfinite_fit' if not np.isfinite(fit.params).all() or not np.isfinite(fit.cov_params()).all() else 'beta_nonpositive' if positive and b<=0 else ''
  return dict(valid=not reason,alpha=a if not reason else np.nan,beta=b if not reason else np.nan,raw_alpha=a,raw_beta=b,se_alpha=sa,se_beta=sb,iterations=int(fit.fit_history['iteration']),converged=bool(fit.converged),warnings=warns,reason=reason)
 except Exception as ex:return dict(fail,reason=type(ex).__name__+': '+str(ex))
def interval(v):
 v=np.asarray(v);ok=np.isfinite(v);q=np.quantile(v[ok],[.025,.975]) if ok.any() else [np.nan,np.nan]
 return dict(ci95_low=float(q[0]),ci95_high=float(q[1]),valid_draws=int(ok.sum()),requested_draws=R)
def implementation_check():
 lock=loadjson(D/'S07_IMPLEMENTATION_LOCK.json')
 for rel,h in lock['code_hashes'].items():assert sha(D/rel)==h,('code changed',rel)
 assert sha(D/'S07_PROTOCOL_LOCK.json')==lock['protocol_sha256']
 return lock
