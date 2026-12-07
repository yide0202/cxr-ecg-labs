"""Expanded S02/S03 statistics. Frozen formulas, synthetic-only preparation.
No training, calibration fitting, source mutation or internal-test access.
"""
from pathlib import Path
import argparse,ast,json,hashlib,os,sys,time
import numpy as np
import pandas as pd
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1];TOP=R.parent
sys.path.insert(0,str(TOP/'code'))
from frozen_statistics import metrics as reference_metrics,summary_rows,sha
SEEDS=list(range(20260904,20260909));CODES=['001','010','100','011','101','110','111']
METRICS=['AUPRC','AUROC','Brier'];REPS=2000;BOOTSEED=20260904;DEV_RISK=514/5416
BATCH=32

def require(x,msg):
 if not x:raise RuntimeError(msg)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,default=str,allow_nan=False)
def save(rows,name):
 p=R/'statistics'/name;require(not p.exists(),'Refuse overwrite '+str(p))
 pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig')
def guard():
 def hook(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  raw=os.fsdecode(args[0]);p=Path(raw).resolve();mode=args[1] or '';flags=args[2] or 0
  if raw.lower() in ('nul',r'\\.\nul'):return
  writing=any(c in str(mode) for c in 'wax+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
  if writing:require(p.is_relative_to(R),'Write outside independent追加root '+str(p))
  elif any(v.lower()=='test' for v in p.parts) or 'internal251' in str(p).lower():raise PermissionError('Internal251 blocked')
 sys.addaudithook(hook)

def metric3(y,p,w):
 """Original U14 tie-aware AP/AUC/Brier algebra; no unused metrics."""
 y=np.asarray(y,float);p=np.asarray(p,float);w=np.atleast_2d(w).astype(float)
 require(y.shape==p.shape and w.shape[1]==len(y) and len(y)>0,'metric shape')
 require(np.isin(y,[0,1]).all() and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid probabilities')
 require(np.isfinite(w).all() and (w>=0).all(),'Invalid weights')
 total=w.sum(1);pos=w@y;neg=total-pos;ok=(pos>0)&(neg>0);out=np.full((len(w),3),np.nan)
 ne=total>0;out[ne,2]=w[ne]@((p-y)**2)/total[ne]
 if ok.any():
  order=np.argsort(-p,kind='stable');last=np.r_[np.flatnonzero(np.diff(p[order])),len(y)-1]
  sw=w[ok][:,order];tp=np.cumsum(sw*y[order],1)[:,last];fp=np.cumsum(sw*(1-y[order]),1)[:,last]
  gp=np.diff(tp,axis=1,prepend=0.);gn=np.diff(fp,axis=1,prepend=0.)
  precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)!=0)
  out[ok,0]=np.sum(precision*gp,1)/pos[ok]
  out[ok,1]=np.sum(gn*(tp-gp/2),1)/(pos[ok]*neg[ok])
 return out
def interval(v):
 a=np.asarray(v,float);ok=np.isfinite(a);q=np.quantile(a[ok],[.025,.975]) if ok.any() else [np.nan,np.nan]
 return dict(ci95_low=float(q[0]),ci95_high=float(q[1]),valid_draws=int(ok.sum()),total_draws=len(a))
def div(a,b):return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=np.asarray(b)>0)
def strictmean(a):return np.where(np.isfinite(a).all(0),np.mean(a,axis=0),np.nan)
def count(c):
 n=len(c);d=int(c.label.sum())
 return dict(admissions=n,patients=int(c.subject_id.nunique()),deaths=d,mortality=d/n if n else np.nan)

def cluster_draws(c,name):
 """Same RNG, patient sampling and joint single-class rejection as U14.
uint16 counts only after max-count check; admission weights materialized in batches.
"""
 y=c.label.to_numpy(np.int8);sid=c.subject_id.to_numpy()
 patients,inv=np.unique(sid,return_inverse=True);n=len(patients)
 require(n>1,'Insufficient patient clusters')
 pc=np.lib.format.open_memmap(R/'statistics'/f'{name}_patient_counts.npy',mode='w+',dtype=np.uint16,shape=(REPS,n))
 rng=np.random.default_rng(BOOTSEED);cp=np.bincount(inv,weights=y,minlength=n);cn=np.bincount(inv,weights=1-y,minlength=n)
 both=np.unique(y).size==2;done=0;rejected=0
 while done<REPS:
  q=np.bincount(rng.integers(n,size=n),minlength=n)
  if both and (q@cp<=0 or q@cn<=0):
   rejected+=1;require(rejected<=REPS*10,'Excess singleclass draws');continue
  require(q.max()<=np.iinfo(np.uint16).max,'count overflow');pc[done]=q;done+=1
 pc.flush()
 np.savez_compressed(R/'statistics'/f'{name}_patient_mapping.npz',patient_ids=patients,row_patient_inverse=inv,hadm_id=c.hadm_id.to_numpy(),bootstrap_seed=BOOTSEED)
 return pc,inv,dict(scope=name,patients=n,admissions=len(c),replicates=REPS,seed=BOOTSEED,rejected_singleclass=rejected,whole_cohort_singleclass=not both,dtype='uint16; mathematically identical counts')

def weights(pc,inv,select=None):
 ix=inv if select is None else inv[select]
 for start in range(0,REPS,BATCH):yield start,np.asarray(pc[start:start+BATCH,ix],dtype=float)

def normalized(c):
 c=c.copy().sort_values('row_id',kind='stable').reset_index(drop=True)
 c['mask']=c['mask'].astype(str).str.zfill(3)
 require(c.hadm_id.is_unique and c.row_id.is_unique,'duplicate identity')
 require(c['mask'].isin(['000']+CODES).all(),'invalid mask')
 require(c.label.isin([0,1]).all(),'invalid label')
 require((c.eligible_inference==c['mask'].ne('000')).all(),'eligibility mismatch')
 require(c.role.isin(['reserved_calibration','evaluation']).all(),'unknown role')
 return c

def receipt_files(rec,base):
 v=rec.get('files',{})
 out={}
 if isinstance(v,dict):
  for k,x in v.items():
   h=x if isinstance(x,str) else x.get('sha256',x.get('prediction_sha256'))
   p=Path(k);root_relative=bool(p.parts and p.parts[0] in {'data','predictions','inventory','features','statistics','code','s07'})
   out[str((p if p.is_absolute() else R/p if root_relative else base/p).resolve())]=h
 elif isinstance(v,list):
  for x in v:
   p=Path(x['path']);root_relative=bool(p.parts and p.parts[0] in {'data','predictions','inventory','features','statistics','code','s07'})
   out[str((p if p.is_absolute() else R/p if root_relative else base/p).resolve())]=x.get('sha256',x.get('prediction_sha256'))
 return out
def verify_pinned(p,files):
 require(str(Path(p).resolve()) in files,'File not included in receipt '+str(p))
 require(files[str(Path(p).resolve())]==sha(p),'Hash changed '+str(p))

def load_predictions(c,receipt):
 expected=c[c.role.eq('evaluation')&c.eligible_inference].copy();pred={};ph={}
 locked=receipt_files(receipt,R/'predictions')
 for s in SEEDS:
  f=R/'predictions'/f'{s}_actual.parquet';verify_pinned(f,locked);ph[f.name]=sha(f)
  # Predicate ensures calibration probabilities are not used for performance.
  x=pd.read_parquet(f,filters=[('role','==','evaluation')])
  require(x.hadm_id.is_unique and set(x.hadm_id)==set(expected.hadm_id),'prediction case mismatch')
  x=x.set_index('hadm_id').loc[expected.hadm_id].reset_index();x['mask']=x['mask'].astype(str).str.zfill(3)
  for key in ['hadm_id','subject_id','sample_id_hash','label','role','mask']:
   require(np.array_equal(x[key].to_numpy(),expected[key].to_numpy()),str(s)+' '+key+' mismatch')
  require(x.seed.eq(s).all(),'seed mismatch')
  require(np.isfinite(x.probability).all() and x.probability.between(0,1).all(),'probability invalid')
  require(np.isfinite(x.logit).all(),'logit invalid')
  from scipy.special import expit
  require(np.allclose(expit(x.logit.to_numpy(float)),x.probability,rtol=0,atol=1e-7),'logit-probability mismatch')
  pred[s]=x.set_index('hadm_id')
 return pred,ph

def performance(c,pc,inv,pred):
 points=[];summaries=[];cnt=[];refs=[];arrays={}
 for mask in ['all_nonempty']+CODES+['000']:
  sel=c['mask'].ne('000').to_numpy() if mask=='all_nonempty' else c['mask'].eq(mask).to_numpy()
  g=c.loc[sel];co=count(g);y=g.label.to_numpy(float);pt=np.full((5,3),np.nan);bt=np.full((5,REPS,3),np.nan)
  mortality=np.full(REPS,np.nan)
  for start,w in weights(pc,inv,sel):
   mortality[start:start+len(w)]=div(w@y,w.sum(1))
  if len(g) and mask!='000':
   for i,s in enumerate(SEEDS):
    p=pred[s].loc[g.hadm_id,'probability'].to_numpy(float);pt[i]=metric3(y,p,np.ones((1,len(y))))[0]
    for start,w in weights(pc,inv,sel):bt[i,start:start+len(w)]=metric3(y,p,w)
  for i,s in enumerate(SEEDS):
   for k,m in enumerate(METRICS):points.append(dict(scope='evaluation',mask=mask,seed=s,metric=m,value=pt[i,k],status='OK' if np.isfinite(pt[i,k]) else 'NE',**co))
  summaries.extend([dict(z,**co) for z in summary_rows(pt,strictmean(bt),dict(scope='evaluation',mask=mask))])
  cnt.append(dict(scope='evaluation',mask=mask,**co,**interval(mortality)))
  pi=co['mortality'];reference=pi*(1-pi)
  dev=DEV_RISK**2*(1-pi)+(1-DEV_RISK)**2*pi
  refs.append(dict(scope='evaluation',mask=mask,**co,retrospective_constant_Brier=reference,fixed_development_risk=DEV_RISK,fixed_development_Brier=dev,model_Brier_mean=pt[:,2].mean()))
  if len(g) and mask!='000':
   for label,ptref,drawref in [('retrospective_constant',reference,mortality*(1-mortality)),('fixed_development',dev,DEV_RISK**2*(1-mortality)+(1-DEV_RISK)**2*mortality)]:
    d=pt[:,2]-ptref;db=strictmean(bt)[:,2]-drawref
    summaries.append(dict(scope='evaluation',mask=mask,metric='Brier_minus_'+label,mean=float(d.mean()),sd=float(d.std(ddof=1)),**interval(db),**co))
  arrays['point_'+mask]=pt;arrays['bootstrap_'+mask]=bt
  print('PERFORMANCE',mask,len(g),flush=True)
 save(points,'Table_A32_per_seed_actual_mask_metrics.csv');save(summaries,'Table5_actual_mask_results.csv');save(cnt,'Table5_actual_mask_counts.csv');save(refs,'constant_risk_Brier_references.csv')
 np.savez_compressed(R/'statistics/evaluation_bootstrap_metrics.npz',**arrays,seeds=SEEDS,metrics=METRICS)

def variables(c):
 out={'mortality':(c.label.to_numpy(float),'binary','proportion')}
 names={'age':'years','labs_count':'count','cxr_hours':'hours_after_admission','ecg_hours':'hours_after_admission','lab_first_chart_hours':'hours_after_admission','lab_last_chart_hours':'hours_after_admission','lab_first_store_hours':'hours_after_admission','lab_last_store_hours':'hours_after_admission'}
 for name,unit in names.items():
  require(name in c,'Missing promised case-mix field '+name)
  out[name]=(pd.to_numeric(c[name],errors='coerce').to_numpy(float),'continuous',unit)
 for name in ['gender','cxr_view','admission_type']:
  require(name in c,'Missing categorical '+name)
  values=c[name];levels=sorted(values.dropna().astype(str).unique())
  for level in levels:
   x=np.where(values.isna(),np.nan,values.astype(str).eq(level).astype(float))
   out[name+'='+level]=(x,'binary','proportion')
 return out
def case_mix(c,scope,pc=None,inv=None):
 va=variables(c);a=c['mask'].eq('111').to_numpy();b=(c['mask'].ne('111')&c['mask'].ne('000')).to_numpy()
 desc=[];diffs=[];groups={'all_at_risk':np.ones(len(c),bool),'all_nonempty':c['mask'].ne('000').to_numpy(),'111':a,'non111_nonempty':b,**{k:c['mask'].eq(k).to_numpy() for k in ['000']+CODES if k!='111'}}
 for group,sel in groups.items():
  co=count(c.loc[sel])
  for name,(x,typ,unit) in va.items():
   v=x[sel];ok=v[np.isfinite(v)];q=np.quantile(ok,[.25,.5,.75]) if len(ok) else [np.nan]*3
   desc.append(dict(scope=scope,group=group,variable=name,type=typ,unit=unit,known=len(ok),missing=len(v)-len(ok),mean=float(ok.mean()) if len(ok) else np.nan,sd=float(ok.std(ddof=1)) if len(ok)>1 else np.nan,q25=q[0],median=q[1],q75=q[2],positive_count=float(ok.sum()) if typ=='binary' else np.nan,**co))
 if pc is not None:
  def weighted(x,sel,w):
   good=sel&np.isfinite(x);v=np.where(good,x,0.);n=w@good.astype(float);s=w@v;m=div(s,n);var=div(w@(v*v)-div(s*s,n),n-1)
   return m,np.maximum(var,0),n
  for name,(x,typ,unit) in va.items():
   if not a.any() or not b.any():
    na0=int((a&np.isfinite(x)).sum());nb0=int((b&np.isfinite(x)).sum())
    for stat in ['mean_difference','SMD']:
     diffs.append(dict(scope=scope,variable=name,type=typ,unit=unit,direction='111_minus_non111_nonempty',statistic=stat,value=np.nan,n111=na0,n_non111=nb0,**interval(np.full(REPS,np.nan))))
    continue
   vals=np.full((REPS+1,2),np.nan);na0=nb0=0
   batches=[(-1,np.ones((1,len(c))))]
   def iterator():
    yield batches[0]
    yield from weights(pc,inv)
   for start,w in iterator():
    ma,v1,na=weighted(x,a,w);mb,v2,nb=weighted(x,b,w);d=ma-mb
    den=np.sqrt((ma*(1-ma)+mb*(1-mb))/2) if typ=='binary' else np.sqrt((v1+v2)/2)
    smd=div(d,den);smd[(den==0)&(d==0)&(na>0)&(nb>0)]=0
    if start==-1:vals[0]=[d[0],smd[0]];na0=int(na[0]);nb0=int(nb[0])
    else:vals[start+1:start+1+len(w)]=np.column_stack([d,smd])
   for k,stat in enumerate(['mean_difference','SMD']):
    diffs.append(dict(scope=scope,variable=name,type=typ,unit=unit,direction='111_minus_non111_nonempty',statistic=stat,value=vals[0,k],n111=na0,n_non111=nb0,**interval(vals[1:,k])))
 audit=dict(scope=scope,cross_group_patients=len(set(c.loc[a,'subject_id'])&set(c.loc[b,'subject_id'])),shared_patient_sampling=pc is not None,comparison='111 vs non111 nonempty;000 separate',clinical_severity='No verified pre-t0 severity score supplied; no severity score fabricated',old_A24_recomputed=False)
 return desc,diffs,audit

def selftest():
 from scipy.special import expit
 from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
 rng=np.random.default_rng(84692);maxerr=0.;cases=0
 for n in [11,31,100]:
  y=np.r_[0,1,rng.integers(2,size=n-2)];p=expit(np.round(rng.normal(size=n),1));w=rng.integers(0,4,size=(20,n));w[:,0]=w[:,1]=1
  got=metric3(y,p,w);ref=reference_metrics(y,p,w)
  sk=np.array([[average_precision_score(y,p,sample_weight=a),roc_auc_score(y,p,sample_weight=a),brier_score_loss(y,p,sample_weight=a)] for a in w])
  maxerr=max(maxerr,float(abs(got-ref).max()),float(abs(got-sk).max()));cases+=len(w)
 require(maxerr<1e-12,'U14 formula mismatch')
 z=metric3([0,0],[.1,.2],np.ones(2));require(np.isnan(z[0,:2]).all() and abs(z[0,2]-.025)<1e-14,'Singleclass failure')
 z=metric3([0,1],[0.,1.],np.ones(2));require(np.array_equal(z,[[1.,1.,0.]]),'Endpoint failure')
 # Prove batched uint16 cluster counts preserve the registered RNG algorithm.
 ids=np.array([2,2,3,4,4,5]);y=np.array([0,1,0,1,0,0])
 from frozen_statistics import cluster_counts
 sub,inv,pc,ww,rejected=cluster_counts(y,ids,replicates=20,seed=BOOTSEED)
 r=np.random.default_rng(BOOTSEED);rows=[];reject=0
 while len(rows)<20:
  q=np.bincount(r.integers(len(sub),size=len(sub)),minlength=len(sub))
  if q@np.bincount(inv,weights=y)<=0 or q@np.bincount(inv,weights=1-y)<=0:reject+=1;continue
  rows.append(q)
 require(np.array_equal(np.asarray(rows,dtype=np.uint16),pc) and reject==rejected,'Cluster RNG mismatch')
 require(np.array_equal(pc[:,inv],ww),'Cluster expansion mismatch')
 return dict(status='PASS',clinical_data_read=False,metric_cases=cases,max_abs_error=maxerr,cluster_count_and_rng_exact=True,singleclass_and_endpoint_tests=True)

def lock():
 guard();test=selftest();protocol=read(R/'config/EXPANSION_PROTOCOL_LOCK.json')
 require(protocol['bootstrap_seed']==BOOTSEED,'bootstrap seed mismatch')
 plan=dict(status='LOCKED_BEFORE_NEW_MODEL_RESULTS',code_sha256=sha(__file__),frozen_statistics_sha256=sha(TOP/'code/frozen_statistics.py'),u14_statistics_sha256=sha(Path(r'E:\new topic1\mainline_retrain_v2\src\u14\statistics.py')),protocol_sha256=sha(R/'config/EXPANSION_PROTOCOL_LOCK.json'),replicates=REPS,bootstrap_seed=BOOTSEED,model_seeds=SEEDS,performance_scope='evaluation role only;actual one mask per admission;nonempty probability-level mixture',case_mix_scopes=['all_new_eligible','evaluation','reserved_calibration_descriptive_only'],calibration_performance_evaluation=False,sampling='unstratified patient cluster; shared allmask draw matrix; reject whole-cohort singleclass draws jointly; subgroup invalid discrimination retainedNA',risk_reference=DEV_RISK,outputs=['Table5_actual_mask_results.csv','Table_A32_per_seed_actual_mask_metrics.csv','Table_A33_case_mix_descriptive.csv','Table_A33_case_mix_differences.csv'],synthetic_preflight=test)
 dump(R/'inventory/EXPANDED_STATISTICS_PLAN.json',plan);print(json.dumps(test),flush=True)

def run(args):
 guard()
 from threadpoolctl import threadpool_limits
 threadpool_limits(1);start=time.perf_counter()
 plan=read(R/'inventory/EXPANDED_STATISTICS_PLAN.json')
 require(plan['code_sha256']==sha(__file__),'Statistics code changed')
 require(plan['frozen_statistics_sha256']==sha(TOP/'code/frozen_statistics.py'),'Frozen library changed')
 require(plan['u14_statistics_sha256']==sha(Path(r'E:\new topic1\mainline_retrain_v2\src\u14\statistics.py')),'Mainline library changed')
 require(plan['protocol_sha256']==sha(R/'config/EXPANSION_PROTOCOL_LOCK.json'),'Protocol changed')
 dl=read(args.input_lock);il=read(R/'predictions/INFERENCE_COMPLETE.json')
 require(('LOCK' in dl.get('status','') or 'FROZEN' in dl.get('status','')),'Input not locked')
 require(il.get('status','').startswith('COMPLETE'),'Inference not complete')
 require(not (R/'statistics/STATISTICS_COMPLETE.json').exists(),'Refuse completed overwrite')
 cp=R/'data/cohort_expanded.parquet';verify_pinned(cp,receipt_files(dl,R/'data'))
 c=normalized(pd.read_parquet(cp));base=read(R/'inventory/ADMISSION_BASE_LOCK.json')
 require(len(c)==base['new_base']['admissions'],'Candidate census changed')
 require(c.row_id.tolist()==list(range(len(c))),'Row order changed')
 require(not(set(c.loc[c.role.eq('reserved_calibration'),'subject_id'])&set(c.loc[c.role.eq('evaluation'),'subject_id'])),'Patient overlap')
 pred,ph=load_predictions(c,il);(R/'statistics').mkdir(exist_ok=True)
 dump(R/'inventory/STATISTICS_RUN_START.json',dict(status='STARTED',plan_sha256=sha(R/'inventory/EXPANDED_STATISTICS_PLAN.json'),input_lock_sha256=sha(args.input_lock),inference_lock_sha256=sha(R/'predictions/INFERENCE_COMPLETE.json'),prediction_hashes=ph,internal251_access=False))
 evalc=c[c.role.eq('evaluation')].reset_index(drop=True);pc,inv,ad=cluster_draws(evalc,'evaluation')
 performance(evalc,pc,inv,pred);des,di,au=case_mix(evalc,'evaluation',pc,inv)
 del pc
 allpc,allinv,allad=cluster_draws(c,'all_new_eligible');d2,i2,a2=case_mix(c,'all_new_eligible',allpc,allinv);des+=d2;di+=i2
 cal=c[c.role.eq('reserved_calibration')].reset_index(drop=True);d3,i3,a3=case_mix(cal,'reserved_calibration_descriptive_only');des+=d3
 save(des,'Table_A33_case_mix_descriptive.csv');save(di,'Table_A33_case_mix_differences.csv')
 save([dict(scope=scope,mask=k,**count(g)) for scope,cc in [('all_new_eligible',c),('evaluation',evalc),('reserved_calibration',cal)] for k,g in cc.groupby('mask')],'all_roles_mask_counts.csv')
 out=dict(status='COMPLETE',performance_scope='evaluation only',all_candidate_counts=count(c),evaluation_counts=count(evalc),predicted_evaluation_counts=count(evalc[evalc.eligible_inference]),calibration_counts=count(cal),draws=[ad,allad],case_mix_audits=[au,a2,a3],five_seeds_complete=True,actual_mixture_not_macro=True,internal251_access=False,model_fits=0,old_A24_recomputed=False,source_mainline_readonly=True,elapsed_seconds=time.perf_counter()-start)
 for n,h in ph.items():require(sha(R/'predictions'/n)==h,'Prediction changed')
 out['outputs']={p.name:sha(p) for p in (R/'statistics').iterdir() if p.is_file()}
 dump(R/'statistics/STATISTICS_COMPLETE.json',out)
 dump(R/'inventory/JOINT_VALIDATION_COMPLETE.json',dict(status='COMPLETE',statistics_receipt_sha256=sha(R/'statistics/STATISTICS_COMPLETE.json'),input_lock_sha256=sha(args.input_lock),inference_lock_sha256=sha(R/'predictions/INFERENCE_COMPLETE.json'),next_stage='S07',five_seeds_complete=True,all_requested_masks_reported=True))
 print(json.dumps(out,ensure_ascii=False),flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['lock','run']);parser.add_argument('--input-lock',type=Path,default=R/'inventory/INPUT_COHORT_LOCK.json');a=parser.parse_args()
 lock() if a.action=='lock' else run(a)
