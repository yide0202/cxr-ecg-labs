"""S07 A/B/C evaluation on historically exposed supplementary3503, after C freeze."""
from calibration_common import *
import ast,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from threadpoolctl import threadpool_limits
S=D/'statistics';J=S/'jobs';guard('evaluate')
SOURCE=Path(r'E:\new topic1\mainline_retrain_v2\src\u14\statistics.py')
SOURCE_SHA='dcbf0a0de67e2762753223e6b2cf0f96e9554e3cb35418f12129ec185355c521'
def metricfn():
 assert sha(SOURCE)==SOURCE_SHA
 tree=ast.parse(SOURCE.read_text(encoding='utf-8-sig'));nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('require','_ratio','weighted_metrics')]
 scope={'np':np,'expit':expit};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),'exec'),scope);return scope['weighted_metrics']
def basic(y,z,w,fn):
 p=expit(z);w=np.atleast_2d(w);den=w.sum(1);m=fn(y,p,w,logits=z);o=np.full((len(w),10),np.nan)
 o[:,0]=w@y/den;o[:,1]=w@p/den;o[:,2]=o[:,1]-o[:,0];o[:,5]=m[:,5];o[:,6]=m[:,7];o[:,7:9]=m[:,:2];o[:,9]=abs(o[:,2]);return o

def worker(task):
 i,j=task;threadpool_limits(1);started=time.perf_counter();a=np.load(S/'evaluation_input.npz',allow_pickle=False)
 y=a['label'].astype(float);z=a['logits'][i,j];w=a['weights'];ab=float(a['B_alpha'][i,j]);ac,bc=a['C_parameters'][i,j];cb=a['C_boot_parameters'][:,i,j];cv=a['C_boot_valid'][:,i,j]
 old=np.load(Q/'statistics/supplementary3503_all_bootstrap_metrics.npz',allow_pickle=False);oldp=old['point'][i,j];oldb=old['bootstrap'][i,j]
 fn=metricfn();point=np.empty((3,10));point[:2]=oldp
 for index,zz in [(0,z),(1,z+ab)]:
  check=basic(y,zz,np.ones(len(y)),fn)[0];idx=[0,1,2,5,6,7,8,9];assert np.max(abs(check[idx]-point[index,idx]))<1e-12
 zz=ac+bc*z;point[2]=basic(y,zz,np.ones(len(y)),fn)[0];cit=fit_glm(y,zz,kind='offset');slp=fit_glm(y,zz)
 point[2,3]=cit['alpha'];point[2,4]=slp['beta'];assert cit['valid'] and slp['valid']
 slope_identity_error=abs(point[2,4]-point[0,4]/bc);assert slope_identity_error<1e-7
 rank_error=float(np.max(abs(point[2,7:9]-point[0,7:9])));assert rank_error<1e-12
 fixed=np.full((3,R,10),np.nan);two=np.full_like(fixed,np.nan);fixed[:2]=oldb[:2];two[0]=oldb[0];two[1]=oldb[2]
 events=[];ties_recomputed=0;diagnostic_calls=0;offset_invalid=0
 for lo in range(0,R,64):
  hi=min(lo+64,R);ww=w[lo:hi].astype(float);den=ww.sum(1);fixed[2,lo:hi]=basic(y,zz,ww,fn)
  z2=cb[lo:hi,0,None]+cb[lo:hi,1,None]*z[None,:];p2=expit(z2);m=ww@y/den
  two[2,lo:hi,0]=m;two[2,lo:hi,1]=(ww*p2).sum(1)/den;two[2,lo:hi,2]=two[2,lo:hi,1]-m;two[2,lo:hi,9]=abs(two[2,lo:hi,2]);two[2,lo:hi,5]=(ww*(p2-y)**2).sum(1)/den;two[2,lo:hi,6]=(ww*(np.logaddexp(0,z2)-y*z2)).sum(1)/den
  order=np.argsort(z,kind='stable');original_tie=np.diff(expit(z)[order])==0
  for r in range(lo,hi):
   ff=fit_glm(y,zz,w[r],kind='offset');diagnostic_calls+=1;fixed[2,r,3]=ff['alpha'];fixed[2,r,4]=oldb[0,r,4]/bc
   if not ff['valid'] or ff['warnings']:events.append(dict(draw=r,mode='fixed',reason=ff['reason'],warnings=ff['warnings']));offset_invalid+=not ff['valid']
   if cv[r]:
    tt=fit_glm(y,z2[r-lo],w[r],kind='offset');diagnostic_calls+=1;two[2,r,3]=tt['alpha'];two[2,r,4]=oldb[0,r,4]/cb[r,1]
    if not tt['valid'] or tt['warnings']:events.append(dict(draw=r,mode='two_source',reason=tt['reason'],warnings=tt['warnings']));offset_invalid+=not tt['valid']
    if np.array_equal(np.diff(p2[r-lo,order])==0,original_tie) and (np.diff(p2[r-lo,order])>=0).all():two[2,r,7:9]=oldb[0,r,7:9]
    else:two[2,r,7:9]=fn(y,p2[r-lo],w[r],logits=z2[r-lo])[0,:2];ties_recomputed+=1
   else:two[2,r]=np.nan
  rank_error=max(rank_error,float(np.nanmax(abs(fixed[2,lo:hi,7:9]-oldb[0,lo:hi,7:9]))),float(np.nanmax(abs(two[2,lo:hi,7:9]-oldb[0,lo:hi,7:9]))))
  assert rank_error<1e-12,('ranking difference',SEEDS[i],COMBS[j],rank_error)
 stem=J/f'{SEEDS[i]}_{COMBS[j]}';assert not stem.with_suffix('.npz').exists();np.savez_compressed(stem.with_suffix('.npz'),point=point,fixed=fixed,two_source=two)
 info=dict(seed=SEEDS[i],combination=COMBS[j],status='COMPLETE',point_glm_calls=2,C_bootstrap_CITL_fit_calls=diagnostic_calls,C_bootstrap_CITL_invalid=int(offset_invalid),CITL_C_direct_refit=True,slope_affine_identity_verified_error=float(slope_identity_error),rank_max_error=rank_error,ranking_recomputed_due_to_ties=ties_recomputed,invalid_C_calibration_draws=int((~cv).sum()),events=events,seconds=time.perf_counter()-started)
 dump(stem.with_suffix('.json'),info);return info

def prepare():
 implementation_check();lock=loadjson(D/'calibration/C_PARAMETER_LOCK.json');assert lock['status']=='COMPLETE' and lock['evaluation_may_start']
 for name,h in lock['artifacts'].items():assert sha(D/'calibration'/name)==h,('calibration artifact changed',name)
 inp=Q/'inputs/evaluation/supplementary3503.parquet';expected='5e154a7527dcae20066f81612f1d28b8a2b009442e45e80983b2964c962ab487';assert sha(inp)==expected
 f=pd.read_parquet(inp);f['combination']=f.combination.astype(str).str.zfill(3);base=f[(f.seed==SEEDS[0])&(f.combination==COMBS[0])].sort_values('sample_id_hash').reset_index(drop=True)
 assert len(f)==122605 and len(base)==3503 and base.subject_id.nunique()==3295 and base.label.sum()==207
 v=pd.read_parquet(Q/'inputs/calibration/validation.parquet',columns=['subject_id']);assert not(set(v.subject_id)&set(base.subject_id))
 z=np.empty((5,7,3503));keys=['subject_id','hadm_id','sample_id_hash','label']
 for i,s in enumerate(SEEDS):
  for j,c in enumerate(COMBS):
   g=f[(f.seed==s)&(f.combination==c)].sort_values('sample_id_hash').reset_index(drop=True);assert base[keys].equals(g[keys]);z[i,j]=g.logit;assert np.max(abs(expit(z[i,j])-g.probability))<1e-12
 olddraw=Q/'statistics/bootstrap/supplementary3503_draws.npz';dr=np.load(olddraw,allow_pickle=False);w=dr['admission_counts']
 assert w.shape==(R,3503) and np.array_equal(dr['sample_id_hash'],base.sample_id_hash.to_numpy(str)) and np.array_equal(dr['label'],base.label)
 assert np.array_equal(dr['patient_ids'][dr['inverse']],base.subject_id) and np.array_equal(w,dr['patient_counts'][:,dr['inverse']])
 ba=pd.read_csv(Q/'calibration/alpha.csv',dtype={'combination':str});ca=pd.read_csv(D/'calibration/alpha_beta.csv',dtype={'combination':str});ba.combination=ba.combination.str.zfill(3);ca.combination=ca.combination.str.zfill(3)
 B=np.array([[ba[(ba.seed==s)&(ba.combination==c)].alpha.iloc[0] for c in COMBS] for s in SEEDS]);C=np.array([[ca[(ca.seed==s)&(ca.combination==c)][['alpha','beta']].iloc[0].to_numpy(float) for c in COMBS] for s in SEEDS]);cb=np.load(D/'calibration/bootstrap_alpha_beta.npz',allow_pickle=False);bb=np.load(Q/'calibration/bootstrap_alphas.npz',allow_pickle=False)
 assert np.all(C[:,:,1]>0) and cb['parameters'].shape==(R,5,7,2)
 oldm=Q/'statistics/supplementary3503_all_bootstrap_metrics.npz';old=np.load(oldm,allow_pickle=False);assert list(old['seeds'])==SEEDS and list(old['combinations'])==COMBS and list(old['metrics'])==METRICS
 sourcehash={str(p):sha(p) for p in [inp,olddraw,oldm,Q/'calibration/alpha.csv',Q/'calibration/bootstrap_alphas.npz',SOURCE,D/'calibration/C_PARAMETER_LOCK.json']}
 dump(S/'EVALUATION_START.json',dict(status='STARTED_AFTER_C_PARAMETER_FREEZE',parameter_lock_sha256=sha(D/'calibration/C_PARAMETER_LOCK.json'),implementation_sha256=sha(D/'S07_IMPLEMENTATION_LOCK.json'),source_hashes=sourcehash,cohort_admissions=3503,patients=3295,deaths=207,calibration_patient_overlap=0,internal251_read=False,fit_labels_from_evaluation=False,previously_exposed_evaluation=True,reused_A_B_metrics=True,original_shared_patient_draws_reused=True,CITL_C_refit_not_intercept_shift=True))
 np.savez_compressed(S/'evaluation_input.npz',label=base.label.to_numpy(np.int8),logits=z,weights=w,subject_id=base.subject_id.to_numpy(),hadm_id=base.hadm_id.to_numpy(),sample_id_hash=base.sample_id_hash.to_numpy(str),B_alpha=B,B_boot_alpha=bb['alpha'],C_parameters=C,C_boot_parameters=cb['parameters'],C_boot_valid=cb['valid'])
 pred=[]
 for i,s in enumerate(SEEDS):
  for j,c in enumerate(COMBS):
   for mode,az,bz in [('A',0.,1.),('B',B[i,j],1.),('C',C[i,j,0],C[i,j,1])]:
    g=base[keys+['checkpoint_sha256']].copy();g['seed']=s;g['combination']=c;g['method']=mode;g['raw_logit']=z[i,j];g['alpha']=az;g['beta']=bz;g['logit']=az+bz*z[i,j];g['probability']=expit(g.logit)
    sourceg=f[(f.seed==s)&(f.combination==c)].sort_values('sample_id_hash');g['checkpoint_sha256']=sourceg.checkpoint_sha256.to_numpy();pred.append(g)
 pd.concat(pred,ignore_index=True).to_parquet(D/'predictions/A_B_C_supplementary3503.parquet',index=False)
 return sourcehash

def aggregate():
 pts=np.empty((5,7,3,10));fixed=np.empty((5,7,3,R,10));two=np.empty_like(fixed);audit=[]
 for i,s in enumerate(SEEDS):
  for j,c in enumerate(COMBS):
   a=np.load(J/f'{s}_{c}.npz',allow_pickle=False);pts[i,j]=a['point'];fixed[i,j]=a['fixed'];two[i,j]=a['two_source'];audit.append(loadjson(J/f'{s}_{c}.json'))
 rows=[];summary=[];diffs=[];seedci=[]
 for name,inds in [(c,[j]) for j,c in enumerate(COMBS)]+[('Macro6',list(range(6))),('Macro7',list(range(7)))]:
  p=pts[:,inds].mean(1)
  for i,s in enumerate(SEEDS):
   for m,method in enumerate(['A','B','C']):
    for k,metric in enumerate(METRICS):rows.append(dict(seed=s,combination=name,method=method,metric=metric,value=p[i,m,k]))
  for uncertainty,bt in [('fixed_parameters',fixed),('two_source',two)]:
   b=bt[:,inds].mean(1)
   for m,method in enumerate(['A','B','C']):
    pm=p[:,m].mean(0);ps=p[:,m].std(0,ddof=1);bm=b[:,m].mean(0)
    for k,metric in enumerate(METRICS):
     summary.append(dict(combination=name,method=method,metric=metric,mean5=pm[k],sd5=ps[k],uncertainty=uncertainty,**interval(bm[:,k])))
     for i,s in enumerate(SEEDS):seedci.append(dict(seed=s,combination=name,method=method,metric=metric,value=p[i,m,k],uncertainty=uncertainty,**interval(b[i,m,:,k])))
   for u,v in [(1,0),(2,0),(2,1)]:
    delta=p[:,u]-p[:,v];bd=(b[:,u]-b[:,v]).mean(0)
    for k,metric in enumerate(METRICS):diffs.append(dict(combination=name,contrast=['A','B','C'][u]+'-'+['A','B','C'][v],metric=metric,mean5=delta[:,k].mean(),sd5=delta[:,k].std(ddof=1),uncertainty=uncertainty,**interval(bd[:,k])))
 csv(pd.DataFrame(rows),S/'point_metrics.csv');csv(pd.DataFrame(summary),S/'Table_A34_summary.csv');csv(pd.DataFrame(diffs),S/'Table_A34_paired_differences.csv');csv(pd.DataFrame(seedci),S/'per_seed_metrics_ci.csv')
 np.savez_compressed(S/'all_bootstrap_metrics.npz',point=pts,fixed=fixed,two_source=two,seeds=np.array(SEEDS),combinations=np.array(COMBS),methods=np.array(['A','B','C']),metrics=np.array(METRICS))
 receipt=dict(status='PASS',jobs=len(audit),C_point_diagnostic_fits=sum(x['point_glm_calls'] for x in audit),C_bootstrap_CITL_fits=sum(x['C_bootstrap_CITL_fit_calls'] for x in audit),C_bootstrap_CITL_invalid=sum(x['C_bootstrap_CITL_invalid'] for x in audit),max_rank_error=max(x['rank_max_error'] for x in audit),max_slope_identity_error=max(x['slope_affine_identity_verified_error'] for x in audit),CITL_C_all_direct_refits=True,point_mean5_not_prediction_ensemble=True,failed_macro_draw_policy='ordinary mean propagates NaN; no nanmean',source_metrics_reused_for_A_B=True,rows_point=len(rows),rows_summary=len(summary),rows_paired=len(diffs))
 dump(S/'EVALUATION_COMPLETE.json',receipt);return receipt

def main():
 start=time.perf_counter();sources=prepare()
 with ProcessPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(worker,(i,j)) for i in range(5) for j in range(7)]
  for f in as_completed(futures):
   r=f.result();print('C_EVAL_GROUP',r['seed'],r['combination'],'seconds',round(r['seconds'],1),'invalid',r['C_bootstrap_CITL_invalid'],flush=True)
 receipt=aggregate()
 for p,h in sources.items():assert sha(p)==h,('source mutated',p)
 dump(S/'EVALUATION_ACCESS_LOG.json',dict(events=READS,internal251_read=False,writes_restricted_to_s07=True,source_unchanged=True,elapsed_seconds=time.perf_counter()-start))
 print('S07_EVALUATION_COMPLETE',json.dumps(receipt),flush=True)
if __name__=='__main__':main()
