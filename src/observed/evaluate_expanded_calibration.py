"""Evaluate new reserved-calibration A/B/C after parameter lock.
All-raw results remain; unavailable calibrators never silently fall back.
"""
from expanded_calibration_common import *
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from threadpoolctl import threadpool_limits
O=S/'evaluation';METH=['A','B','C']

def basic_batch(y,z,w):
 w=np.atleast_2d(w).astype(float);z=np.asarray(z,float);den=w.sum(1);out=np.full((len(w),10),np.nan)
 if not len(y):return out
 zz=np.broadcast_to(z,(len(w),len(y)));p=expit(zz);ok=np.isfinite(zz).all(1)&(den>0)
 out[ok,0]=(w[ok]@y)/den[ok];out[ok,1]=(w[ok]*p[ok]).sum(1)/den[ok]
 out[ok,2]=out[ok,1]-out[ok,0];out[ok,9]=abs(out[ok,2]);out[ok,5]=(w[ok]*(p[ok]-y)**2).sum(1)/den[ok]
 out[ok,6]=(w[ok]*(np.logaddexp(0,zz[ok])-y*zz[ok])).sum(1)/den[ok]
 if z.ndim==1 and ok.any():
  mm=metric3(y,p[0],w[ok]);out[ok,7:9]=mm[:,[1,0]]
 else:
  for k in np.flatnonzero(ok):out[k,7:9]=metric3(y,p[k],w[k])[0,[1,0]]
 return out

def job(task):
 i,group=task;guard('evaluate');threadpool_limits(1);started=time.perf_counter()
 a=np.load(O/'evaluation_input.npz',allow_pickle=False);cal=np.load(S/'calibration/all_parameters.npz',allow_pickle=False)
 masks=a['mask'];selected=np.ones(len(masks),bool) if group=='all_nonempty' else a['common_mask_rows'] if group=='common_estimable_subset' else masks==group
 y=a['label'][selected];z=a['logit'][i,selected];inv=a['patient_inverse'][selected];mj=a['mask_index'][selected]
 params=cal['point'][i];valid=cal['point_valid'][i];boot=cal['bootstrap'][:,i];bv=cal['bootstrap_valid'][:,i]
 pc=np.load(R/'statistics/evaluation_patient_counts.npy',mmap_mode='r',allow_pickle=False)
 point=np.full((3,10),np.nan);fixed=np.full((3,REPS,10),np.nan);two=np.full_like(fixed,np.nan)
 diagnostics=[];rankerrors=[];fitcalls=0;invaliddiag=0
 pointz=[z]+[params[mj,m,0]+params[mj,m,1]*z for m in [0,1]]
 methodvalid=[bool(len(y))]+[bool(len(y) and valid[np.unique(mj),m].all()) for m in [0,1]]
 for m in range(3):
  if methodvalid[m]:
   point[m]=point_metrics(y,pointz[m]);fitcalls+=2
   if group in CODES and m>0:rankerrors.append(float(np.nanmax(abs(point[m,7:9]-point[0,7:9]))) if np.isfinite(point[0,7:9]).all() else 0.)
 for lo in range(0,REPS,32):
  hi=min(lo+32,REPS);w=np.asarray(pc[lo:hi,inv],float);base=basic_batch(y,z,w) if len(y) else np.full((hi-lo,10),np.nan)
  fixed[0,lo:hi]=base;two[0,lo:hi]=base
  zbs={}
  for m in [1,2]:
   if not methodvalid[m]:continue
   fixed[m,lo:hi]=basic_batch(y,pointz[m],w)
   zbs[m]=boot[lo:hi,mj,m-1,0]+boot[lo:hi,mj,m-1,1]*z
   flags=bv[lo:hi][:,np.unique(mj),m-1].all(1)
   zbs[m][~flags]=np.nan
   two[m,lo:hi]=basic_batch(y,zbs[m],w)
  for rr in range(lo,hi):
   k=rr-lo
   if not len(y):continue
   rawi=fit_glm(y,z,w[k],kind='offset');raws=fit_glm(y,z,w[k],kind='two');fitcalls+=2
   fixed[0,rr,3:5]=[rawi['alpha'],raws['beta']];two[0,rr,3:5]=fixed[0,rr,3:5]
   invaliddiag+=int(not rawi['valid'])+int(not raws['valid'])
   for m in [1,2]:
    if not methodvalid[m]:continue
    for which,zcur,target in [('fixed',pointz[m],fixed),('two_source',zbs[m][k],two)]:
     if not np.isfinite(zcur).all():continue
     if group in CODES:
      if m==1:
       alpha=params[mj[0],0,0] if which=='fixed' else boot[rr,mj[0],0,0]
       target[m,rr,3]=rawi['alpha']-alpha;target[m,rr,4]=raws['beta']
      else:
       q=fit_glm(y,zcur,w[k],kind='offset');fitcalls+=1;invaliddiag+=int(not q['valid'])
       beta=params[mj[0],1,1] if which=='fixed' else boot[rr,mj[0],1,1]
       target[m,rr,3]=q['alpha'];target[m,rr,4]=raws['beta']/beta
       if q['warnings']:diagnostics.append(dict(draw=rr,method=METH[m],uncertainty=which,warnings=q['warnings'],reason=q['reason']))
     else:
      q=fit_glm(y,zcur,w[k],kind='offset');t=fit_glm(y,zcur,w[k],kind='two');fitcalls+=2
      target[m,rr,3:5]=[q['alpha'],t['beta']];invaliddiag+=int(not q['valid'])+int(not t['valid'])
  if (hi%500)==0:print('S07_EVAL_PROGRESS',SEEDS[i],group,hi,flush=True)
 stem=O/'jobs'/f'{SEEDS[i]}_{group}';np.savez_compressed(stem.with_suffix('.npz'),point=point,fixed=fixed,two_source=two)
 out=dict(seed=SEEDS[i],group=group,admissions=len(y),patients=len(np.unique(a['subject_id'][selected])),deaths=int(y.sum()),method_valid=dict(zip(METH,methodvalid)),actual_diagnostic_fit_calls=fitcalls,invalid_diagnostic_fits=invaliddiag,ranking_max_error=max(rankerrors,default=0.),withinmask_ranking_checked=group in CODES,mixedmask_ranking_invariance_not_assumed=True,diagnostic_warnings=diagnostics,seconds=time.perf_counter()-started)
 dump(stem.with_suffix('.json'),out);return out

def prepare():
 guard('evaluate');plan=check_plan();joint=gate_joint();lock=read(S/'calibration/PARAMETER_LOCK.json')
 require(lock['evaluation_may_start'] and lock['status'].startswith('LOCKED'),'Parametersnotfrozen')
 for n,h in lock['artifacts'].items():require(sha(S/'calibration'/n)==h,'Calibrationchanged '+n)
 require(not (O/'EVALUATION_START.json').exists(),'Refuseoverwrite')
 O.mkdir(parents=True,exist_ok=True);(O/'jobs').mkdir(exist_ok=True)
 c,z,ph=role_data('evaluation');a=np.load(S/'calibration/all_parameters.npz',allow_pickle=False)
 mapping=np.load(R/'statistics/evaluation_patient_mapping.npz',allow_pickle=False)
 original_hadm=mapping['hadm_id'];pos=pd.Index(original_hadm).get_indexer(c.hadm_id);require((pos>=0).all(),'Missing sharedbootstrapcase')
 inv=mapping['row_patient_inverse'][pos];require(np.array_equal(mapping['patient_ids'][inv],c.subject_id),'Sharedpatientdrawmismatch')
 good=a['point_valid'].all((0,2));common=c['mask'].isin([k for k,v in zip(CODES,good) if v]).to_numpy()
 mids=np.array([CODES.index(k) for k in c['mask']],dtype=int)
 np.savez_compressed(O/'evaluation_input.npz',subject_id=c.subject_id.to_numpy(),hadm_id=c.hadm_id.to_numpy(),sample_id_hash=c.sample_id_hash.to_numpy(str),label=c.label.to_numpy(float),mask=c['mask'].to_numpy(str),mask_index=mids,logit=z,patient_inverse=inv,common_mask_rows=common)
 # Keep all rawA; every undefined B/C cell kept asNaN with reason and coverage.
 pp=[];risk=[];low=[];coverage=[]
 for i,seed in enumerate(SEEDS):
  for method in range(3):
   if method==0:zz=z[i];valid=np.ones(len(c),bool);alpha=np.zeros(len(c));beta=np.ones(len(c))
   else:
    alpha=a['point'][i,mids,method-1,0];beta=a['point'][i,mids,method-1,1];valid=a['point_valid'][i,mids,method-1];zz=alpha+beta*z[i]
   p=expit(zz);f=c[['subject_id','hadm_id','sample_id_hash','label','role','mask','row_id']].copy()
   f['seed']=seed;f['method']=METH[method];f['raw_logit']=z[i];f['logit']=zz;f['probability']=p;f['calibration_estimable']=valid;f['alpha']=alpha;f['beta']=beta;pp.append(f)
   for code in CODES:
    ix=c['mask'].eq(code).to_numpy();yy=c.label.to_numpy()[ix];pr=p[ix];rawp=expit(z[i,ix]);ids=c.subject_id.to_numpy()[ix];validgroup=bool(len(yy) and valid[ix].all())
    coverage.append(dict(seed=seed,mask=code,method=METH[method],admissions=int(ix.sum()),patients=len(np.unique(ids)),deaths=int(yy.sum()),estimable_admissions=int(valid[ix].sum()),whole_group_estimable=validgroup))
    rawbin=np.minimum((rawp*15).astype(int),14)
    bins=np.minimum((pr*15).astype(int),14) if validgroup else np.full(len(pr),-1)
    for b in range(15):
     take=bins==b
     risk.append(dict(seed=seed,mask=code,method=METH[method],bin=b,lower=b/15,upper=(b+1)/15,estimable=validgroup,admissions=int(take.sum()) if validgroup else np.nan,patients=len(np.unique(ids[take])) if validgroup else np.nan,deaths=int(yy[take].sum()) if validgroup else np.nan,MeanPred=float(pr[take].mean()) if take.any() else np.nan,Mortality=float(yy[take].mean()) if take.any() else np.nan))
    for kind,take in [('fixed_raw_lowest',rawbin==0),('method_rebinned_lowest',bins==0)]:
     low.append(dict(seed=seed,mask=code,method=METH[method],membership=kind,estimable=validgroup,admissions=int(take.sum()),patients=len(np.unique(ids[take])),deaths=int(yy[take].sum()),MeanPred=float(pr[take].mean()) if take.any() and validgroup else np.nan,Mortality=float(yy[take].mean()) if take.any() else np.nan,Brier=float(np.mean((pr[take]-yy[take])**2)) if take.any() and validgroup else np.nan))
 pd.concat(pp,ignore_index=True).to_parquet(O/'A_B_C_actual_predictions.parquet',index=False)
 csv(risk,O/'risk_bins_15.csv');csv(low,O/'low_risk_fixed_and_rebinned.csv');csv(coverage,O/'calibrator_evaluation_coverage.csv')
 dump(O/'EVALUATION_START.json',dict(status='STARTED_AFTER_PARAMETER_LOCK',parameter_lock_sha256=sha(S/'calibration/PARAMETER_LOCK.json'),joint_gate_sha256=joint,source_prediction_hashes=ph,evaluation_admissions=len(c),evaluation_patients=int(c.subject_id.nunique()),evaluation_deaths=int(c.label.sum()),shared_eval_draws=str(R/'statistics/evaluation_patient_counts.npy'),common_estimable_masks=[k for k,v in zip(CODES,good) if v],common_subset_admissions=int(common.sum()),common_subset_patients=int(c.loc[common,'subject_id'].nunique()),common_subset_deaths=int(c.loc[common,'label'].sum()),calibration_labels_from_evaluation=False,diagnostic_eval_GLM_not_used_to_modify_predictions=True))
 return ph

def aggregate():
 groups=CODES+['all_nonempty','common_estimable_subset'];points={};fixed={};two={};meta=[]
 for group in groups:
  points[group]=np.empty((5,3,10));fixed[group]=np.empty((5,3,REPS,10));two[group]=np.empty((5,3,REPS,10))
  for i,s in enumerate(SEEDS):
   f=O/'jobs'/f'{s}_{group}';a=np.load(f.with_suffix('.npz'),allow_pickle=False);points[group][i]=a['point'];fixed[group][i]=a['fixed'];two[group][i]=a['two_source'];meta.append(read(f.with_suffix('.json')))
 for name,ks in [('Macro6',CODES[:-1]),('Macro7',CODES)]:
  points[name]=strictmean(np.stack([points[k] for k in ks]),0);fixed[name]=strictmean(np.stack([fixed[k] for k in ks]),0);two[name]=strictmean(np.stack([two[k] for k in ks]),0)
 rows=[];summaries=[];paired=[]
 for group in groups+['Macro6','Macro7']:
  p=points[group]
  for i,s in enumerate(SEEDS):
   for m,method in enumerate(METH):
    for k,metric in enumerate(METRICS):rows.append(dict(seed=s,mask=group,method=method,metric=metric,value=p[i,m,k],status='OK' if np.isfinite(p[i,m,k]) else 'NE'))
  for uncertainty,b in [('fixed_parameters',fixed[group]),('two_source',two[group])]:
   pm=strictmean(p,0);ps=p.std(0,ddof=1);bm=strictmean(b,0)
   for m,method in enumerate(METH):
    for k,metric in enumerate(METRICS):summaries.append(dict(mask=group,method=method,metric=metric,mean5=pm[m,k],sd5=ps[m,k],uncertainty=uncertainty,**ci(bm[m,:,k])))
   for u,v in [(1,0),(2,0),(2,1)]:
    dp=p[:,u]-p[:,v];db=strictmean(b[:,u]-b[:,v],0);dm=strictmean(dp,0);ds=dp.std(0,ddof=1)
    for k,metric in enumerate(METRICS):paired.append(dict(mask=group,contrast=METH[u]+'-'+METH[v],metric=metric,mean5=dm[k],sd5=ds[k],uncertainty=uncertainty,**ci(db[:,k])))
 csv(rows,O/'per_seed_metrics.csv');csv(summaries,O/'Table_A34_summary.csv');csv(paired,O/'Table_A34_paired_differences.csv')
 np.savez_compressed(O/'all_bootstrap_metrics.npz',**{prefix+'_'+g:v for prefix,d in [('point',points),('fixed',fixed),('two_source',two)] for g,v in d.items()},metrics=METRICS,methods=METH,seeds=SEEDS)
 dump(O/'EVALUATION_COMPLETE.json',dict(status='COMPLETE',jobs=len(meta),diagnostic_fit_calls=sum(x['actual_diagnostic_fit_calls'] for x in meta),diagnostic_invalid=sum(x['invalid_diagnostic_fits'] for x in meta),max_withinmask_rank_error=max(x['ranking_max_error'] for x in meta),allA_retained=True,partial_calibrators_not_imputed=True,strict_macro_no_nanmean=True,common_subset_predefined_by_calibration_only=True,metrics_then_mean5=True,patient_bootstrap_fixed_and_two_source=True,old418_3503_unchanged=True))
 return meta

def main():
 started=time.perf_counter();ph=prepare()
 with ProcessPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(job,(i,g)) for i in range(5) for g in CODES+['all_nonempty','common_estimable_subset']]
  for f in as_completed(futures):
   q=f.result();print('S07_EVAL_DONE',q['seed'],q['group'],round(q['seconds'],2),flush=True)
 audit=aggregate()
 for n,h in ph.items():require(sha(R/'predictions'/n)==h,'Sourcepredictionchanged')
 files={str(p.relative_to(S)):sha(p) for p in S.rglob('*') if p.is_file()}
 dump(S/'S07_COMPLETE.json',dict(status='COMPLETE',scope='new24hactualmask independentcalibration/evaluation branch',old418_3503_preserved=True,internal251_access=False,models_retrained=0,source_mainline_modified=False,parameter_lock_sha256=sha(S/'calibration/PARAMETER_LOCK.json'),evaluation_receipt_sha256=sha(O/'EVALUATION_COMPLETE.json'),artifacts=files,seconds=time.perf_counter()-started))
 print('NEW_S07_COMPLETE',flush=True)
if __name__=='__main__':main()
