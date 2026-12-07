"""S07 original15 risk bins, fixed original3369, and final artifact receipt."""
from calibration_common import *
S=D/'statistics';guard('evaluate')
def riskidx(p):return np.minimum((np.asarray(p)*15).astype(int),14)
def summarize(p,y,patients,take):
 n=int(take.sum());events=int(y[take].sum());m=float(p[take].mean()) if n else np.nan;o=events/n if n else np.nan
 return dict(n=n,patients=int(np.unique(patients[take]).size),events=events,MeanPred=m,Mortality=o,Bias=m-o,Brier=float(np.mean((p[take]-y[take])**2)) if n else np.nan,empty=n==0)
def main():
 implementation_check();assert loadjson(S/'EVALUATION_COMPLETE.json')['status']=='PASS'
 a=np.load(S/'evaluation_input.npz',allow_pickle=False);y=a['label'];patient=a['subject_id'];z=a['logits'];w=a['weights'];B=a['B_alpha'];C=a['C_parameters'];bb=a['B_boot_alpha'];cb=a['C_boot_parameters'];cv=a['C_boot_valid']
 rows=[];fixedrows=[];regroup=[];cirows=[];focalboot=[];matched=False
 for i,s in enumerate(SEEDS):
  for j,c in enumerate(COMBS):
   ps=[expit(z[i,j]),expit(z[i,j]+B[i,j]),expit(C[i,j,0]+C[i,j,1]*z[i,j])];take=riskidx(ps[0])==0
   for method,p in zip(['A','B','C'],ps):
    idx=riskidx(p)
    for k in range(15):rows.append(dict(seed=s,combination=c,method=method,bin=k,lower=k/15,upper=(k+1)/15,**summarize(p,y,patient,idx==k)))
    fixedrows.append(dict(seed=s,combination=c,method=method,membership='fixed_original_lowest_bin',**summarize(p,y,patient,take)))
    regroup.append(dict(seed=s,combination=c,method=method,membership='method_specific_rebin_lowest',**summarize(p,y,patient,idx==0)))
   if s==20260905 and c=='111':
    assert take.sum()==3369 and y[take].sum()==140
    oldpath=Q/'audit/seed02_complete_lowrisk_3369_cases.csv';assert sha(oldpath)=='f48e4ab19d586bbe817c22b8bb280dde7a9702106318a90e31288aecaf7e0e46';old=pd.read_csv(oldpath)
    assert set(a['sample_id_hash'][take])==set(old.sample_id_hash);matched=True
    cases=pd.DataFrame(dict(subject_id=patient[take],hadm_id=a['hadm_id'][take],sample_id_hash=a['sample_id_hash'][take],label=y[take],raw_logit=z[i,j,take],A=ps[0][take],B=ps[1][take],C=ps[2][take]));csv(cases,D/'predictions/fixed_original_seed02_3369.csv')
    ww=w[:,take].astype(float);den=ww.sum(1);yy=y[take];zz=z[i,j,take];observed=ww@yy/den
    for uncertainty in ['fixed_parameters','two_source']:
     bv=np.full((3,R,4),np.nan);pv=np.empty((3,4))
     for m,pp in enumerate(ps):
      pv[m]=[pp[take].mean(),yy.mean(),pp[take].mean()-yy.mean(),np.mean((pp[take]-yy)**2)]
      if uncertainty=='fixed_parameters' or m==0:
       bv[m,:,0]=ww@pp[take]/den;bv[m,:,1]=observed;bv[m,:,2]=bv[m,:,0]-observed;bv[m,:,3]=ww@((pp[take]-yy)**2)/den
      else:
       for lo in range(0,R,64):
        hi=min(lo+64,R)
        zz2=zz[None,:]+bb[lo:hi,i,j,None] if m==1 else cb[lo:hi,i,j,0,None]+cb[lo:hi,i,j,1,None]*zz[None,:]
        pp2=expit(zz2);bv[m,lo:hi,0]=(ww[lo:hi]*pp2).sum(1)/den[lo:hi];bv[m,lo:hi,1]=observed[lo:hi];bv[m,lo:hi,2]=bv[m,lo:hi,0]-observed[lo:hi];bv[m,lo:hi,3]=(ww[lo:hi]*(pp2-yy)**2).sum(1)/den[lo:hi]
       if m==2:bv[m,~cv[:,i,j]]=np.nan
      for k,name in enumerate(['MeanPred','Mortality','Bias','Brier']):
       cirows.append(dict(seed=s,combination=c,method=['A','B','C'][m],metric=name,uncertainty=uncertainty,value=pv[m,k],membership='fixed_original3369',**interval(bv[m,:,k])))
       focalboot.append(pd.DataFrame(dict(bootstrap_id=np.arange(R),method=['A','B','C'][m],metric=name,uncertainty=uncertainty,value=bv[m,:,k])))
     for u,v in [(1,0),(2,0),(2,1)]:
      for k,name in enumerate(['MeanPred','Mortality','Bias','Brier']):cirows.append(dict(seed=s,combination=c,method=['A','B','C'][u]+'-'+['A','B','C'][v],metric=name,uncertainty=uncertainty,value=pv[u,k]-pv[v,k],membership='fixed_original3369',**interval(bv[u,:,k]-bv[v,:,k])))
 assert matched and len(rows)==1575
 csv(pd.DataFrame(rows),S/'risk_bins_15.csv');csv(pd.DataFrame(fixedrows),S/'fixed_original_lowrisk_all35.csv');csv(pd.DataFrame(regroup),S/'rebin_lowrisk_all35.csv');csv(pd.DataFrame(cirows),S/'fixed_seed02_3369_ci.csv');pd.concat(focalboot,ignore_index=True).to_parquet(S/'fixed_seed02_3369_bootstrap.parquet',index=False)
 # Plot each seed separately; do not pool or average patient predictions across seeds.
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 figdir=D/'figures';figdir.mkdir(exist_ok=True);rr=pd.DataFrame(rows)
 for seed in SEEDS:
  fig,axes=plt.subplots(2,4,figsize=(15,7),sharex=True,sharey=True)
  for j,comb in enumerate(COMBS):
   ax=axes.flat[j];ax.plot([0,1],[0,1],'--',color='gray',linewidth=.8)
   for method,color in [('A','#444444'),('B','#c07c1b'),('C','#2177ad')]:
    sub=rr[(rr.seed==seed)&(rr.combination==comb)&(rr.n>0)&(rr.method==method)].sort_values('bin');ax.plot(sub.MeanPred,sub.Mortality,'o-',ms=3,lw=1,label=method,color=color)
   ax.set_title(comb);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_xlabel('Mean predicted risk');ax.set_ylabel('Observed mortality');ax.grid(alpha=.15)
  axes.flat[7].axis('off');axes.flat[6].legend(loc='best');fig.suptitle(f'S07: original15 bins, seed {seed}; A raw / B intercept / C intercept+slope');fig.tight_layout();fig.savefig(figdir/f'calibration_seed{seed}.png',dpi=180);plt.close(fig)
 receipt=loadjson(S/'EVALUATION_COMPLETE.json');fit=loadjson(D/'calibration/C_PARAMETER_LOCK.json');impl=loadjson(D/'S07_IMPLEMENTATION_LOCK.json');start=loadjson(S/'EVALUATION_START.json')
 for p,h in start['source_hashes'].items():assert sha(p)==h,('source changed',p)
 for p,h in loadjson(D/'S07_PROTOCOL_LOCK.json')['source_hashes'].items():assert sha(p)==h,('original source changed',p)
 files={str(p.relative_to(D)):sha(p) for sub in ['calibration','statistics','predictions','figures','code'] for p in (D/sub).rglob('*') if p.is_file()}
 final=dict(status='COMPLETE',fit_method_count=1,C_point_fits=35,C_bootstrap_fits=70000,C_point_invalid=fit['point_invalid'],C_bootstrap_invalid=fit['bootstrap_invalid'],original_A_B_unchanged=True,cohort='historically exposed supplementary3503 only',admissions=3503,patients=3295,deaths=207,validation_calibration_admissions=418,validation_calibration_patients=416,validation_calibration_deaths=53,calibration_evaluation_patient_overlap=0,new_untouched_independent_validation=False,model_training_runs=0,model_inference_runs=0,internal251_read=False,mainline_modified=False,source_hashes_unchanged=True,fixed_seed02_members=3369,fixed_seed02_events=140,fixed_original_membership_verified=True,all35_risk_bins_retained=True,statistics=receipt,artifacts=files,implementation_lock_sha256=sha(D/'S07_IMPLEMENTATION_LOCK.json'),C_parameter_lock_sha256=sha(D/'calibration/C_PARAMETER_LOCK.json'))
 dump(D/'S07_COMPLETE.json',final);(D/'S07_COMPLETE.sha256').write_text(sha(D/'S07_COMPLETE.json')+'  S07_COMPLETE.json\n',encoding='utf-8');print('S07_COMPLETE',json.dumps({k:final[k] for k in ['status','C_point_fits','C_bootstrap_fits','C_point_invalid','C_bootstrap_invalid','internal251_read']}),flush=True)
if __name__=='__main__':main()
