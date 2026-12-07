"""Frozen U14 statistics functions with defined single-class handling, no source imports."""
from pathlib import Path
import ast,hashlib,json
import numpy as np
import pandas as pd
from scipy.special import expit
D=Path(__file__).resolve().parents[1]
SOURCE=Path(r'E:\new topic1\mainline_retrain_v2\src\u14\statistics.py')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
ns={'np':np,'pd':pd,'expit':expit}
t=ast.parse(SOURCE.read_text(encoding='utf-8'))
names={'require','_ratio','weighted_metrics','patient_cluster_counts'}
exec(compile(ast.Module(body=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(SOURCE),'exec'),ns)
cluster_counts=ns['patient_cluster_counts']
def metrics(y,p,w):
 y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float);w=np.atleast_2d(w).astype(float)
 total=w.sum(1);pos=w@y;valid=(total>0)&(pos>0)&(pos<total)
 out=np.full((len(w),3),np.nan)
 nonempty=total>0;out[nonempty,2]=(w[nonempty]@((p-y)**2))/total[nonempty]
 if valid.any():
  r=ns['weighted_metrics'](y,p,w[valid]);out[valid,:2]=r[:,[1,0]]
 return out
METRICS=['AUPRC','AUROC','Brier']
def summary_rows(point,draws,base):
 rows=[]
 for i,m in enumerate(METRICS):
  a=draws[:,i];finite=np.isfinite(a)
  lo,hi=np.quantile(a[finite],[.025,.975]) if finite.any() else [np.nan,np.nan]
  rows.append(dict(base,metric=m,mean=float(point[:,i].mean()) if np.isfinite(point[:,i]).all() else np.nan,sd=float(point[:,i].std(ddof=1)) if np.isfinite(point[:,i]).all() else np.nan,ci95_low=lo,ci95_high=hi,valid_draws=int(finite.sum()),total_draws=len(a)))
 return rows
