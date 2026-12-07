"""Versioned ranking-only numerical correction. No calibration/model fitting.
Rank AP/AUC by finite decision logits; probability-based losses remain byte-identical.
"""
from pathlib import Path
import argparse,json,hashlib,time,csv,sys,os
import numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score,average_precision_score
import sklearn
R=Path(__file__).resolve().parents[1];S=R/'s07';OLD=S/'evaluation';O=S/'ranking_precision_fix_v1'
CODES=['001','010','100','011','101','110','111'];SEEDS=list(range(20260904,20260909));METRICS=['Mortality','MeanPred','Bias','CITL','Slope','Brier','NLL','AUROC','AUPRC','AbsBias'];METHODS=['A','B','C'];GROUPS=CODES+['all_nonempty','common_estimable_subset'];REPS=2000
sys.dont_write_bytecode=True

def need(b,s):
 if not b:raise RuntimeError(s)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for v in iter(lambda:f.read(8<<20),b''):h.update(v)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):
 with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def sm(a,axis=0):return np.where(np.isfinite(a).all(axis),a.mean(axis),np.nan)
def ci(a):
 good=np.isfinite(a);v=np.quantile(a[good],[.025,.975]) if good.any() else [np.nan,np.nan]
 return dict(ci95_low=float(v[0]),ci95_high=float(v[1]),valid_draws=int(good.sum()),total_draws=len(a))
def rank(y,score,w):
 y=np.asarray(y,float);score=np.asarray(score,float);w=np.atleast_2d(w).astype(float)
 need(y.shape==score.shape and w.shape[1]==len(y),'shape');need(np.isfinite(score).all(),'nonfinite ranking score')
 out=np.full((len(w),2),np.nan)
 if not len(y):return out
 total=w.sum(1);pos=w@y;neg=total-pos;ok=(pos>0)&(neg>0)
 if ok.any():
  order=np.argsort(-score,kind='stable');last=np.r_[np.flatnonzero(np.diff(score[order])),len(y)-1]
  sw=w[ok][:,order];tp=np.cumsum(sw*y[order],1)[:,last];fp=np.cumsum(sw*(1-y[order]),1)[:,last]
  gp=np.diff(tp,axis=1,prepend=0.);gn=np.diff(fp,axis=1,prepend=0.);precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)!=0)
  out[ok,0]=np.sum(gn*(tp-gp/2),1)/(pos[ok]*neg[ok]);out[ok,1]=np.sum(precision*gp,1)/pos[ok]
 return out

def lock():
 need(not O.exists(),'Refuse existing revision directory');O.mkdir()
 rng=np.random.default_rng(98172);err=0.;n=0
 for k in range(150):
  size=12+k%45;y=rng.integers(2,size=size);y[:2]=[0,1];z=np.round(rng.normal(0,3000,size),0) if k%3 else rng.choice([-10000.,-9000.,9000.,10000.],size=size);w=rng.integers(0,5,size=size).astype(float);w[:2]=1
  got=rank(y,z,w)[0];expected=np.array([roc_auc_score(y,z,sample_weight=w),average_precision_score(y,z,sample_weight=w)]);err=max(err,float(abs(got-expected).max()));n+=1
 need(err<1e-12,'Local sklearn algebra mismatch')
 inputs=[S/'S07_COMPLETE.json',S/'calibration/PARAMETER_LOCK.json',S/'calibration/all_parameters.npz',OLD/'all_bootstrap_metrics.npz',OLD/'evaluation_input.npz',R/'statistics/evaluation_patient_counts.npy']+[OLD/p for p in ['per_seed_metrics.csv','Table_A34_summary.csv','Table_A34_paired_differences.csv','A_B_C_actual_predictions.parquet']]
 q=dict(status='LOCKED_BEFORE_NUMERICAL_RECALCULATION',scope='Only AUROC/AUPRC decision-score numerical correction and derived ranking CIs; no new fits',code_sha256=sha(__file__),input_hashes={str(p):sha(p) for p in inputs},score='A=z; B=z+alpha(mask); C=alpha(mask)+beta(mask)*z, using saved finite parameters and same patient weights',singlemask='positive affine map has identical ordering; source logits used for equivalent rank',mixedmask='recalculate actual per-row transformed logits separately for every saved draw; no invariance assumption',all_original_artifacts_preserved=True,refits=0,case_or_validity_changes=False,sklearn_version=sklearn.__version__,synthetic_cases=n,synthetic_max_error=err,references=['https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html','https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html'])
 dump(O/'RANKING_FIX_LOCK.json',q);(O/'RANKING_FIX_LOCK.json.sha256').write_text(sha(O/'RANKING_FIX_LOCK.json')+'\n',encoding='ascii');print('RANKING_FIX_LOCKED',err,flush=True)

def worker(i):
 threadpool_limits(1);start=time.perf_counter();a=np.load(OLD/'all_bootstrap_metrics.npz');ev=np.load(OLD/'evaluation_input.npz');cal=np.load(S/'calibration/all_parameters.npz');pc=np.load(R/'statistics/evaluation_patient_counts.npy',mmap_mode='r');out={};cross=[]
 for group in GROUPS:
  sel=np.ones(len(ev['mask']),bool) if group=='all_nonempty' else ev['common_mask_rows'] if group=='common_estimable_subset' else ev['mask']==group
  y=ev['label'][sel];z=ev['logit'][i,sel];inv=ev['patient_inverse'][sel];mj=ev['mask_index'][sel]
  point=a['point_'+group][i].copy();fixed=a['fixed_'+group][i].copy();two=a['two_source_'+group][i].copy()
  if len(y):
   rawpoint=rank(y,z,np.ones(len(y)))[0];rawboot=np.full((REPS,2),np.nan)
   for lo in range(0,REPS,32):rawboot[lo:lo+32]=rank(y,z,np.asarray(pc[lo:lo+32,inv],float))
   for m in range(3):
    pvalid=np.isfinite(point[m,7:9]);fvalid=np.isfinite(fixed[m,:,7:9]);tvalid=np.isfinite(two[m,:,7:9])
    if m==0 or group in CODES:
     if m>0 and pvalid.any():need(cal['point'][i,np.unique(mj),m-1,1].min()>0,'Nonpositive point slope')
     if m>0:
      take=tvalid.all(1);need((cal['bootstrap'][:,i,mj[0],m-1,1][take]>0).all(),'Nonpositive bootstrap slope')
     point[m,7:9]=np.where(pvalid,rawpoint,np.nan);fixed[m,:,7:9]=np.where(fvalid,rawboot,np.nan);two[m,:,7:9]=np.where(tvalid,rawboot,np.nan)
    else:
     if pvalid.any():
      q=cal['point'][i,mj,m-1];score=q[:,0]+q[:,1]*z;rp=rank(y,score,np.ones(len(y)))[0];point[m,7:9]=np.where(pvalid,rp,np.nan)
      for lo in range(0,REPS,32):fixed[m,lo:lo+32,7:9]=np.where(fvalid[lo:lo+32],rank(y,score,np.asarray(pc[lo:lo+32,inv],float)),np.nan)
     for d in np.flatnonzero(tvalid.all(1)):
      q=cal['bootstrap'][d,i,mj,m-1];score=q[:,0]+q[:,1]*z;w=np.asarray(pc[d,inv],float);rr=rank(y,score,w)[0];two[m,d,7:9]=rr
      if d in [0,465,900,1999]:
       expected=np.array([roc_auc_score(y,score,sample_weight=w),average_precision_score(y,score,sample_weight=w)]);cross.append(float(abs(rr-expected).max()))
   for pre,new in [('point',point),('fixed',fixed),('two_source',two)]:
    old=a[pre+'_'+group][i];need(np.array_equal(np.isnan(new),np.isnan(old)),'Validity changed '+group+pre)
    nr=[0,1,2,3,4,5,6,9];need(np.array_equal(new[...,nr].view(np.uint64),old[...,nr].view(np.uint64)),'Nonranking bytes changed')
  out.update({'point_'+group:point,'fixed_'+group:fixed,'two_source_'+group:two})
 print('RANKING_SEED_DONE',SEEDS[i],round(time.perf_counter()-start,2),flush=True);return i,out,max(cross,default=0.)

def update_csv(filename,new):
 with (OLD/filename).open(encoding='utf-8-sig',newline='') as f:reader=csv.DictReader(f);names=reader.fieldnames;rows=list(reader)
 before=[dict(r) for r in rows]
 for r in rows:
  if r['metric'] not in ['AUROC','AUPRC']:continue
  k=METRICS.index(r['metric']);g=r['mask'];p=new['point_'+g]
  if filename=='per_seed_metrics.csv':
   value=p[SEEDS.index(int(r['seed'])),METHODS.index(r['method']),k];r['value']='' if not np.isfinite(value) else repr(float(value));r['status']='OK' if np.isfinite(value) else 'NE';continue
  b=new[('fixed_' if r['uncertainty']=='fixed_parameters' else 'two_source_')+g]
  if 'contrast' in r:
   u,v=[METHODS.index(t) for t in r['contrast'].split('-')];pv=p[:,u,k]-p[:,v,k];bv=sm(b[:,u,:,k]-b[:,v,:,k])
  else:
   m=METHODS.index(r['method']);pv=p[:,m,k];bv=sm(b[:,m,:,k])
  vals=dict(mean5=float(sm(pv)),sd5=float(pv.std(ddof=1)),**ci(bv))
  for key,v in vals.items():r[key]='' if isinstance(v,float) and not np.isfinite(v) else str(v)
 for x,y in zip(before,rows):
  if x['metric'] not in ['AUROC','AUPRC']:need(x==y,'Nonranking CSV cell changed')
 with (O/filename).open('x',encoding='utf-8-sig',newline='') as f:writer=csv.DictWriter(f,fieldnames=names);writer.writeheader();writer.writerows(rows)

def run():
 start=time.perf_counter();plan=read(O/'RANKING_FIX_LOCK.json');need(sha(__file__)==plan['code_sha256'],'Code changed after lock')
 for path,h in plan['input_hashes'].items():need(sha(path)==h,'Input changed '+path)
 old=np.load(OLD/'all_bootstrap_metrics.npz');new={k:old[k].copy() for k in old.files};cross=0.
 with ProcessPoolExecutor(max_workers=4) as pool:
  fs=[pool.submit(worker,i) for i in range(5)]
  for f in as_completed(fs):
   i,q,e=f.result();cross=max(cross,e)
   for k,v in q.items():new[k][i]=v
 need(cross<1e-12,'Real sklearn score mismatch')
 for label,ks in [('Macro6',CODES[:-1]),('Macro7',CODES)]:
  for prefix in ['point','fixed','two_source']:
   v=sm(np.stack([new[prefix+'_'+k] for k in ks]));new[prefix+'_'+label][...,[7,8]]=v[...,[7,8]]
 changes=[];rawmax=0.;pointmax=0.;fixedmax=0.;within=0.;nr=[0,1,2,3,4,5,6,9]
 for k,v in new.items():
  if not k.startswith(('point_','fixed_','two_source_')):continue
  ov=old[k];need(np.array_equal(np.isnan(v),np.isnan(ov)),'Final validity change '+k);need(np.array_equal(v[...,nr].view(np.uint64),ov[...,nr].view(np.uint64)),'Final nonranking bytes change '+k)
  d=v[...,7:9]-ov[...,7:9];good=np.isfinite(d);mx=float(abs(d[good]).max()) if good.any() else 0.;changes.append(dict(array=k,changed_numeric_cells=int((good&(d!=0)).sum()),changed_above_1e12_cells=int((good&(abs(d)>1e-12)).sum()),max_absolute_change=mx))
  if k.startswith('point_'):pointmax=max(pointmax,mx)
  if k.startswith('fixed_'):fixedmax=max(fixedmax,mx)
  raw=v[:,0,...,7:9]-ov[:,0,...,7:9];g=np.isfinite(raw);rawmax=max(rawmax,float(abs(raw[g]).max()) if g.any() else 0.)
 for mask in CODES:
  for prefix in ['point','fixed','two_source']:
   v=new[prefix+'_'+mask]
   for m in [1,2]:
    d=v[:,m,...,7:9]-v[:,0,...,7:9];g=np.isfinite(d);within=max(within,float(abs(d[g]).max()) if g.any() else 0.)
 need(rawmax<1e-12 and pointmax<1e-12 and fixedmax<1e-12,'Unexpected point/fixed/raw change');need(within<1e-12,'Withinmask monotonicity failure')
 np.savez_compressed(O/'all_bootstrap_metrics.npz',**new)
 for name in ['per_seed_metrics.csv','Table_A34_summary.csv','Table_A34_paired_differences.csv']:update_csv(name,new)
 dump(O/'RANKING_CHANGE_AUDIT.json',dict(arrays=changes,max_point_change=pointmax,max_fixed_parameters_change=fixedmax,max_raw_A_change=rawmax,max_withinmask_corrected_ranking_difference=within,real_sklearndefinition_max_error=cross,nonranking_metrics_bitwise_identical=True,validity_masks_identical=True,parameters_and_predictions_unchanged=True))
 for path,h in plan['input_hashes'].items():need(sha(path)==h,'Input modified '+path)
 files={p.name:sha(p) for p in O.iterdir() if p.is_file()};dump(O/'RANKING_FIX_COMPLETE.json',dict(status='PASS',scope=plan['scope'],seconds=time.perf_counter()-start,lock_sha256=sha(O/'RANKING_FIX_LOCK.json'),artifacts=files,original_S07_complete_sha256=plan['input_hashes'][str(S/'S07_COMPLETE.json')],models_trained=0,calibration_refits=0,GLM_diagnostic_refits=0,bootstrap_redraws=0,corrected_statistics_directory=str(O),unchanged_source_evaluation_directory=str(OLD)))
 print('RANKING_FIX_COMPLETE',time.perf_counter()-start,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['lock','run']);args=p.parse_args();lock() if args.action=='lock' else run()
