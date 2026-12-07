"""One saved diagnostic CITL draw only; never replace calibration/predictions/results."""
from pathlib import Path
import os,sys,json,hashlib,ast,warnings,time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1]; TOP=R.parent
sys.path.insert(0,str(TOP.parent/'Topic1_问题7_概率校准实验'/'vendor/python'))
import numpy as np
import statsmodels.api as sm
import scipy
from scipy.special import expit
from scipy.optimize import brentq
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning
from threadpoolctl import threadpool_limits
OUT=R/'inventory/S07_CITL_NUMERICAL_DIAGNOSTIC.json'
SOURCE=TOP/'s07/code/s07_common.py'

def require(x,msg):
 if not x: raise RuntimeError(msg)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def guard(event,args):
 if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
 raw=os.fsdecode(args[0]); p=Path(raw).resolve(); mode=args[1] or ''; flags=args[2] or 0
 if raw.lower() in ('nul',r'\\.\nul'):return
 writing=any(x in str(mode) for x in 'wax+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
 require(not any(x.lower()=='test' for x in p.parts) and 'internal251' not in str(p).lower(),'Internal251 forbidden')
 if writing:require(p.is_relative_to(R),'Writes restricted to mounted recheck root')

def clean(v):
 if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [clean(x) for x in v]
 if isinstance(v,np.generic):return clean(v.item())
 if isinstance(v,float) and not np.isfinite(v):return None
 return v

def run():
 sys.addaudithook(guard);threadpool_limits(1);started=time.perf_counter()
 require(not OUT.exists(),'Refuse overwrite diagnostic')
 gate=R/'s07/S07_COMPLETE.json';require(json.loads(gate.read_text(encoding='utf-8-sig'))['status']=='COMPLETE','S07 not complete')
 jobs=[R/f's07/evaluation/jobs/{seed}_common_estimable_subset.npz' for seed in range(20260904,20260909)]
 ep=R/'s07/evaluation/evaluation_input.npz';cp=R/'s07/calibration/all_parameters.npz';wp=R/'statistics/evaluation_patient_counts.npy'
 sources=[SOURCE,R/'code/expanded_s07_common.py',R/'code/evaluate_expanded_s07.py',gate,ep,cp,wp]+jobs
 before={str(p):sha(p) for p in sources}
 extrema=[];chosen=None
 for i,p in enumerate(jobs):
  with np.load(p,allow_pickle=False) as a:
   v=a['two_source'][2,:,3];k=int(np.nanargmax(np.abs(v)))
   row=dict(seed=20260904+i,seed_index=i,draw_index_zero_based=k,stored_CITL=float(v[k]),finite_CITL=int(np.isfinite(v).sum()),abs_CITL_gt100=int((np.abs(v)>100).sum()))
  extrema.append(row)
  if chosen is None or abs(row['stored_CITL'])>abs(chosen['stored_CITL']):chosen=row
 i=chosen['seed_index'];b=chosen['draw_index_zero_based']
 with np.load(ep,allow_pickle=False) as e,np.load(cp,allow_pickle=False) as c:
  selected=e['common_mask_rows'];y=e['label'][selected];zr=e['logit'][i,selected];mi=e['mask_index'][selected];inv=e['patient_inverse'][selected]
  pars=c['bootstrap'][b,i,:,1];flags=c['bootstrap_valid'][b,i,:,1]
  require(flags[np.unique(mi)].all(),'Chosen C calibrator draw invalid')
  z=pars[mi,0]+pars[mi,1]*zr
  patients=e['subject_id'][selected];masks=e['mask'][selected]
  codes=c['masks'].tolist()
 weights=np.load(wp,mmap_mode='r',allow_pickle=False);w=np.asarray(weights[b,inv],float);active=w>0
 require(np.isfinite(z).all(),'Nonfinite calibrated logits')
 tree=ast.parse(SOURCE.read_text(encoding='utf-8-sig'));nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='fit_glm'];require(len(nodes)==1,'GLM source missing')
 scope=dict(np=np,sm=sm,warnings=warnings,PerfectSeparationWarning=PerfectSeparationWarning)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),'exec'),scope)
 original=scope['fit_glm'](y,z,w,kind='offset') # Exactly one original diagnostic GLM fit.
 denom=float(w.sum());deaths=float(w@y);eventrate=deaths/denom
 def score(alpha):return float(w@(y-expit(z+alpha)))
 alpha=float(original['alpha']);p_returned=expit(z+alpha)
 lower=-1.;upper=1.;expansions=0
 while score(lower)<=0:lower*=2;expansions+=1;require(expansions<100,'Failed lower bracket')
 while score(upper)>=0:upper*=2;expansions+=1;require(expansions<100,'Failed upper bracket')
 root,result=brentq(score,lower,upper,xtol=1e-12,rtol=4*np.finfo(float).eps,full_output=True,disp=True)
 p_root=expit(z+root);score_orig=score(alpha);score_root=score(root)
 fisher=float(w@(p_root*(1-p_root)))
 def weighted_nll(a):return float(w@(np.logaddexp(0,z+a)-y*(z+a))/denom)
 for p in sources:require(sha(p)==before[str(p)],'Read-only source changed '+str(p))
 discrepancy=abs(alpha-chosen['stored_CITL'])
 valid_score=abs(score_orig)/denom<1e-8
 out=dict(status='ORIGINAL_DIAGNOSTIC_IRLS_FALSE_CONVERGENCE' if original['converged'] and not valid_score else 'DIAGNOSTIC_REVIEW',
  scope='One existing evaluation diagnostic CITL GLM; no calibration refit, no new model fit, no probabilities or statistics overwritten',
  chosen=chosen,all_seed_saved_extrema=extrema,
  reproduction=dict(original_glm_return=original,stored_alpha=chosen['stored_CITL'],absolute_alpha_difference=discrepancy,exact_stored_alpha_reproduced=bool(alpha==chosen['stored_CITL'])),
  input=dict(group='common_estimable_subset',method='C',uncertainty='two_source',admissions=len(y),patients=len(np.unique(patients)),nonzero_weight_admissions=int(active.sum()),weighted_admissions=denom,weighted_deaths=deaths,weighted_nondeaths=denom-deaths,weighted_event_rate=eventrate,
   calibrated_logit_min=float(z.min()),calibrated_logit_max=float(z.max()),active_calibrated_logit_min=float(z[active].min()),active_calibrated_logit_max=float(z[active].max()),
   calibration_parameters_used=[dict(mask=codes[j],alpha=float(pars[j,0]),beta=float(pars[j,1]),valid=bool(flags[j]),evaluation_rows=int((mi==j).sum())) for j in np.unique(mi)]),
  mle_equation=dict(equation='sum_i w_i [y_i - sigmoid(z_i + alpha)] = 0',normalization='same original patient cluster multiplicities; no class or sample reweighting',score_at_returned_alpha=score_orig,normalized_score_at_returned_alpha=score_orig/denom,weighted_mean_probability_at_returned_alpha=float(w@p_returned/denom),score_tolerance_normalized=1e-8,returned_alpha_satisfies_score=valid_score,
   returned_probability_zero_active=int((p_returned[active]==0).sum()),returned_probability_one_active=int((p_returned[active]==1).sum())),
  scalar_diagnostic=dict(method='scipy.optimize.brentq on the same single diagnostic score equation',used_to_replace_anything=False,bracket=[lower,upper],bracket_scores=[score(lower),score(upper)],alpha=float(root),converged=bool(result.converged),iterations=int(result.iterations),function_calls=int(result.function_calls),normalized_score=score_root/denom,weighted_mean_probability=float(w@p_root/denom),fisher_information=fisher,weighted_nll_at_original_alpha=weighted_nll(alpha),weighted_nll_at_scalar_root=weighted_nll(root)),
  conclusion=('Saved IRLS returned converged=True and finite alpha, but its weighted score is not zero; a finite unique intercept MLE exists and the bracketed scalar solution satisfies the same score equation. This extreme saved CITL is a numerical diagnostic failure, not a true finite extreme MLE.' if original['converged'] and not valid_score and abs(score_root)/denom<1e-10 and fisher>0 else 'See diagnostics; no blanket validity conclusion.'),
  limitations='Only this one most-extreme saved seed/draw was refitted for diagnosis; other saved extremes are counted but not re-solved. Existing confidence intervals and probabilities remain unchanged.',
  actual_original_diagnostic_GLM_calls=1,actual_scalar_score_solves=1,calibration_parameter_refits=0,model_training=0,model_inference=0,source_before_after_unchanged=True,source_files=[dict(path=p,sha256=h) for p,h in before.items()],
  source_locations=['s07/code/s07_common.py:38-54 fit_glm checks convergence/finite covariance but not score residual','mounted_raw_recheck_v1/code/evaluate_expanded_s07.py:25-30 saved input and draw mapping','mounted_raw_recheck_v1/code/evaluate_expanded_s07.py:45 C calibrated logit construction','mounted_raw_recheck_v1/code/evaluate_expanded_s07.py:69-70 common subset diagnostic fits'],
  versions=dict(numpy=np.__version__,scipy=scipy.__version__,statsmodels=sm.__version__),script_sha256=sha(Path(__file__)),seconds=time.perf_counter()-started)
 with OUT.open('x',encoding='utf-8') as f:json.dump(clean(out),f,ensure_ascii=False,indent=2,allow_nan=False)
 print(json.dumps(clean({k:out[k] for k in ['status','chosen','reproduction','mle_equation','scalar_diagnostic','seconds']}),ensure_ascii=False,indent=2))
if __name__=='__main__':run()