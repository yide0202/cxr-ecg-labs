"""P1-03 frozen prediction diagnostics. No training, prediction changes, or recalibration output."""
from pathlib import Path
import json, hashlib, time, sys, platform
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit, logit
from scipy.optimize import minimize
sys.stdout.reconfigure(encoding='utf-8')
OUT=Path(__file__).resolve().parent
CFG=json.loads((OUT/'CALIBRATION_DIAGNOSTIC_CONFIG.json').read_text(encoding='utf-8'))
ROOT=Path(CFG['source_root'])
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(OUT/'CALIBRATION_DIAGNOSTIC_CONFIG.json')==(OUT/'CALIBRATION_DIAGNOSTIC_CONFIG.sha256').read_text().strip()
assert all(sha(p)==h for p,h in CFG['input_sha256'].items())
start=time.time()
cohort=pd.read_csv(ROOT/'data/cohort.csv'); cp=pd.read_parquet(ROOT/'data/cohort.parquet')
for col in ['subject_id','hadm_id','hospital_expire_flag','sample_id_hash']:
 assert cohort[col].tolist()==cp[col].tolist(),col
y=cohort.hospital_expire_flag.to_numpy(dtype=float); ids=cohort.subject_id.to_numpy()
assert (len(y),len(np.unique(ids)),int(y.sum()))==(3503,3295,207)
with np.load(ROOT/'results/patient_bootstrap.npz',allow_pickle=False) as f:
 patients=f['patient_ids'];inv=f['admission_patient_index'];counts=f['patient_counts']
assert np.array_equal(patients[inv],ids)
assert counts.shape==(2000,3295) and np.all(counts.sum(axis=1)==3295) and np.all(counts>=0)
weights=counts[:,inv].astype(float); wn=weights/weights.sum(axis=1,keepdims=True)
observed=wn@y
assert np.all((observed>0)&(observed<1))
DLOCK=json.loads((ROOT/'DATA_LOCK.json').read_text());ILOCK=json.loads((ROOT/'INFERENCE_COMPLETE.json').read_text());RLOCK=json.loads((ROOT/'RESULTS_COMPLETE.json').read_text())
normalize=lambda d:{k.replace('\\','/'):v for k,v in d.items()}
assert sha(ROOT/'data/cohort.csv')==normalize(DLOCK['data_files'])['data/cohort.csv']
assert sha(ROOT/'MODEL_LOCK.json')==ILOCK['model_lock_sha256']==RLOCK['model_lock_sha256']
assert sha(ROOT/'DATA_LOCK.json')==RLOCK['data_lock_sha256']
assert sha(ROOT/'results/patient_bootstrap.npz')==normalize(RLOCK['outputs'])['results/patient_bootstrap.npz']
for m in CFG['low_risk_bins']['methods']:
 for s in CFG['seeds']:
  rel=f'predictions/{s}/{m}/logits.npz'; assert sha(ROOT/rel)==normalize(ILOCK['prediction_files'])[rel]

def fit_many(z, weights_in, mode, initial=None):
 """Batch unpenalized weighted-binomial Newton fits with monotone line search."""
 ww=weights_in/weights_in.sum(axis=1,keepdims=True)
 k=1 if mode=='citl' else 2
 X=np.ones((len(z),k))
 if k==2:X[:,1]=z
 offset=z if k==1 else np.zeros_like(z)
 theta=np.tile(np.array([0.] if k==1 else [0.,1.]),(len(ww),1)) if initial is None else np.tile(initial,(len(ww),1))
 status=np.full(len(ww),'iteration_limit',dtype=object); live=np.ones(len(ww),bool);iterations=np.zeros(len(ww),int)
 for it in range(CFG['global_calibration']['solver']['maximum_iterations']):
  ii=np.flatnonzero(live)
  if not len(ii):break
  th=theta[ii]; w=ww[ii];eta=th@X.T+offset;mu=expit(eta);g=(w*(mu-y))@X;v=w*mu*(1-mu)
  H=np.einsum('rn,nj,nk->rjk',v,X,X,optimize=True)
  cond=np.linalg.cond(H)
  bad=(~np.isfinite(cond))|(cond>1e12)|(np.max(np.abs(th),axis=1)>100)|(~np.isfinite(th).all(axis=1))
  status[ii[bad]]='ill_conditioned_or_extreme';live[ii[bad]]=False
  done=(np.max(np.abs(g),axis=1)<=1e-10)&~bad
  status[ii[done]]='converged';live[ii[done]]=False;iterations[ii[done]]=it
  take=~(bad|done)
  if not np.any(take):continue
  jj=ii[take];th=th[take];w=w[take];eta=eta[take];g=g[take];H=H[take]
  delta=np.linalg.solve(H,g[...,None]).squeeze(-1)
  old=np.sum(w*(np.logaddexp(0,eta)-y*eta),axis=1)
  step=np.ones(len(jj));accepted=np.zeros(len(jj),bool)
  proposal=th.copy()
  for _ in range(40):
   trial=th-step[:,None]*delta
   et=trial@X.T+offset
   loss=np.sum(w*(np.logaddexp(0,et)-y*et),axis=1)
   good=np.isfinite(loss)&(loss<=old+1e-14)&(np.max(np.abs(trial),axis=1)<=100)
   new=good&~accepted;proposal[new]=trial[new];accepted|=good
   if accepted.all():break
   step[~accepted]*=.5
  theta[jj[accepted]]=proposal[accepted];iterations[jj[accepted]]=it+1
  status[jj[~accepted]]='line_search_failed';live[jj[~accepted]]=False
 result=theta.copy();result[status!='converged']=np.nan
 return result,status,iterations

refmetrics=pd.read_csv(ROOT/'results/metrics_each_seed.csv')
point_rows=[];long_rows=[];bootstrap_rows=[];solverchecks=[];cliprows=[];max_reference_error=0.
for s in CFG['seeds']:
 with np.load(ROOT/f'predictions/{s}/proposed/logits.npz',allow_pickle=False) as f:original_logits=f['combination_111'].astype(float)
 p=expit(original_logits); eps=1e-6; clipped=np.clip(p,eps,1-eps);z=logit(clipped)
 cliprows.append({'seed':s,'below_epsilon':int((p<eps).sum()),'above_one_minus_epsilon':int((p>1-eps).sum()),'probability_min':float(p.min()),'probability_max':float(p.max())})
 ref=refmetrics[(refmetrics.method=='proposed')&(refmetrics.seed==s)&(refmetrics.condition=='combination_111')].iloc[0]
 assert abs(p.mean()-ref.mean_probability)<1e-12
 assert abs(np.mean((p-y)**2)-ref.Brier)<1e-12
 basec,sc,_=fit_many(z,np.ones((1,len(y))),'citl');basej,sj,_=fit_many(z,np.ones((1,len(y))),'joint')
 assert sc[0]==sj[0]=='converged'
 bc=[];bj=[];cs=[];js=[];ci=[];ji=[]
 for a in range(0,2000,128):
  c,st,its=fit_many(z,weights[a:a+128],'citl',basec[0]);bc.append(c[:,0]);cs.extend(st);ci.extend(its)
  j,st,its=fit_many(z,weights[a:a+128],'joint',basej[0]);bj.append(j);js.extend(st);ji.extend(its)
 bc=np.concatenate(bc);bj=np.concatenate(bj)
 meanboot=wn@p
 estimates={'mean_predicted_risk':float(p.mean()),'observed_mortality':float(y.mean()),'observed_minus_mean_predicted_risk':float(y.mean()-p.mean()),'calibration_in_the_large_intercept':float(basec[0,0]),'joint_intercept':float(basej[0,0]),'joint_slope':float(basej[0,1])}
 bootvalues={'mean_predicted_risk':meanboot,'observed_mortality':observed,'observed_minus_mean_predicted_risk':observed-meanboot,'calibration_in_the_large_intercept':bc,'joint_intercept':bj[:,0],'joint_slope':bj[:,1]}
 row={'method':'proposed','condition':'combination_111','seed':s,'admissions':3503,'patients':3295,'deaths':207}
 for metric,value in estimates.items():
  vals=bootvalues[metric];valid=vals[np.isfinite(vals)];lo,hi=np.quantile(valid,[.025,.975],method='linear')
  row.update({metric:value,metric+'_ci_low':float(lo),metric+'_ci_high':float(hi),metric+'_valid_replicates':len(valid)})
  long_rows.append({'method':'proposed','condition':'combination_111','seed':s,'metric':metric,'estimate':value,'ci_low':lo,'ci_high':hi,'valid_replicates':len(valid),'requested_replicates':2000,'bootstrap_random_seed':20260908})
 point_rows.append(row)
 for b in range(2000):bootstrap_rows.append({'seed':s,'replicate':b,**{k:float(v[b]) for k,v in bootvalues.items()},'citl_status':cs[b],'joint_status':js[b],'citl_iterations':int(ci[b]),'joint_iterations':int(ji[b])})
 # Independent scipy BFGS verification on point estimate and 3 predeclared shared draws.
 for b in [-1,0,999,1999]:
  w=np.ones_like(y)/len(y) if b==-1 else wn[b]
  for mode in ['citl','joint']:
   X=np.ones((len(y),1 if mode=='citl' else 2));offset=z if mode=='citl' else np.zeros_like(z)
   if mode=='joint':X[:,1]=z
   def fun(theta):
    et=X@theta+offset
    return np.dot(w,np.logaddexp(0,et)-y*et)
   def jac(theta):return X.T@(w*(expit(X@theta+offset)-y))
   res=minimize(fun,np.zeros(X.shape[1]),jac=jac,method='BFGS',options={'gtol':1e-9,'maxiter':1000})
   expect=(basec[0] if mode=='citl' else basej[0]) if b==-1 else (np.array([bc[b]]) if mode=='citl' else bj[b])
   err=float(np.max(np.abs(res.x-expect)));score=float(np.max(np.abs(jac(res.x))))
   max_reference_error=max(max_reference_error,err)
   assert score<1e-7 and err<1e-5,(s,b,mode,res.message,err,score)
   solverchecks.append({'seed':s,'replicate':b,'model':mode,'scipy_success':bool(res.success),'max_parameter_difference':err,'normalized_score':score})
 print(json.dumps({'seed_completed':s,'estimates':estimates,'valid_citl':sum(x=='converged' for x in cs),'valid_joint':sum(x=='converged' for x in js)},ensure_ascii=False),flush=True)

# Fixed 5-way subdivision inside the original lowest 15-bin interval.
figsource=pd.read_csv(Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'] + '/figures/figS1_all_methods_bin_data.csv'))
labels={'proposed':'Our model','combination_specific':'Separate models','zerofill_weighted':'Zero-filled weighted fusion'}
inputlabels={'combination_111':'CXR + ECG + Labs','combination_110':'CXR + ECG','combination_010':'ECG only'}
low=[];original_bin_checks=0;max_bin_error=0.
edges=np.array(CFG['low_risk_bins']['fixed_edges'])
for method in CFG['low_risk_bins']['methods']:
 for s in CFG['seeds']:
  with np.load(ROOT/f'predictions/{s}/{method}/logits.npz',allow_pickle=False) as f:
   for cond in CFG['low_risk_bins']['conditions']:
    p=expit(f[cond].astype(float));original_idx=np.minimum((p*15).astype(int),14)
    for b in range(15):
     take=original_idx==b;ref=figsource[(figsource.method==method)&(figsource.seed==s)&(figsource.condition==cond)&(figsource.bin==b)].iloc[0]
     assert int(take.sum())==int(ref['count'])
     if take.any():
      err=max(abs(p[take].mean()-ref.mean_probability),abs(y[take].mean()-ref.observed_mortality));max_bin_error=max(max_bin_error,float(err));assert err<1e-12
     original_bin_checks+=1
    idx=np.searchsorted(edges,p,side='right')-1
    for b in range(5):
     take=(idx==b)&(p<edges[-1]);n=int(take.sum());deaths=int(y[take].sum())
     low.append({'method':method,'method_label':labels[method],'condition':cond,'available_inputs':inputlabels[cond],'seed':s,'seed_label':'S'+str(s-20260903),'sub_bin':b+1,'lower_inclusive':float(edges[b]),'upper_exclusive':float(edges[b+1]),'admissions':n,'patients':int(len(np.unique(ids[take]))),'deaths':deaths,'mean_predicted_risk':float(p[take].mean()) if n else np.nan,'observed_mortality':deaths/n if n else np.nan})
    rs=low[-5:];assert sum(a['admissions'] for a in rs)==int((original_idx==0).sum());assert sum(a['deaths'] for a in rs)==int(y[original_idx==0].sum())

pd.DataFrame(point_rows).to_csv(OUT/'calibration_complete_input_per_seed.csv',index=False)
pd.DataFrame(long_rows).to_csv(OUT/'calibration_complete_input_intervals_long.csv',index=False)
pd.DataFrame(bootstrap_rows).to_csv(OUT/'calibration_bootstrap_replicates.csv',index=False)
pd.DataFrame(low).to_csv(OUT/'low_risk_five_subbins_all_methods_three_conditions.csv',index=False)
pd.DataFrame(low).query("condition == 'combination_111'").to_csv(OUT/'low_risk_five_subbins_complete_input.csv',index=False)
pd.DataFrame(cliprows).to_csv(OUT/'diagnostic_logit_clipping_counts.csv',index=False)
post={p:sha(p) for p in CFG['input_sha256']};assert post==CFG['input_sha256']
summary={'status':'PASS','configuration_sha256':sha(OUT/'CALIBRATION_DIAGNOSTIC_CONFIG.json'),'script_sha256':sha(__file__),'admissions':3503,'patients':3295,'deaths':207,'original_bootstrap_file_sha256':sha(ROOT/'results/patient_bootstrap.npz'),'bootstrap_draws_reused':2000,'bootstrap_seed':20260908,'new_random_draws':False,'original_bin_rows_verified':original_bin_checks,'max_original_bin_numeric_error':max_bin_error,'low_risk_rows':len(low),'full_input_low_risk_rows':sum(a['condition']=='combination_111' for a in low),'max_independent_scipy_parameter_difference':max_reference_error,'independent_solver_checks':solverchecks,'clipping':cliprows,'all_inputs_unchanged':True,'outputs_contain_no_patient_identifiers':True,'regression_scope':'diagnostic estimates only; original frozen probabilities unchanged; no recalibrated risk scores generated','runtime':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__},'elapsed_seconds':time.time()-start}
(OUT/'calibration_verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
files=[f for f in OUT.iterdir() if f.is_file() and f.name!='output_sha256.json']
(OUT/'output_sha256.json').write_text(json.dumps({f.name:sha(f) for f in files},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ['independent_solver_checks','clipping']},ensure_ascii=False),flush=True)
