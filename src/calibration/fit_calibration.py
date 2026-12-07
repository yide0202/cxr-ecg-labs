"""35 point plus 70,000 shared patient-bootstrap C fits; no evaluation access."""
from calibration_common import *
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from threadpoolctl import threadpool_limits
import statsmodels,scipy
OUT=D/'calibration';guard('fit')
def job(task):
 i,j=task;threadpool_limits(1);start=time.perf_counter();arr=np.load(OUT/'fit_input.npz',allow_pickle=False)
 y=arr['label'];z=arr['logit'][i,j];w=arr['admission_counts'];point=fit_glm(y,z,positive=True)
 rows=[];events=[];pars=np.full((R,2),np.nan);valid=np.zeros(R,bool)
 for r in range(R):
  q=fit_glm(y,z,w[r],positive=True);pars[r]=[q['alpha'],q['beta']];valid[r]=q['valid']
  rows.append(dict(bootstrap_id=r,seed=SEEDS[i],combination=COMBS[j],**{k:q.get(k,np.nan) for k in ['valid','alpha','beta','raw_alpha','raw_beta','se_alpha','se_beta','iterations','converged','reason']}))
  if q['warnings'] or not q['valid']:events.append(dict(bootstrap_id=r,reason=q['reason'],warnings=q['warnings']))
 stem=OUT/f'job_{SEEDS[i]}_{COMBS[j]}'
 assert not stem.with_suffix('.npz').exists();np.savez_compressed(stem.with_suffix('.npz'),parameters=pars,valid=valid)
 pd.DataFrame(rows).to_parquet(stem.with_suffix('.parquet'),index=False)
 result=dict(seed=SEEDS[i],combination=COMBS[j],point=point,point_fit_calls=1,bootstrap_fit_calls=R,invalid_bootstrap=int((~valid).sum()),events=events,seconds=time.perf_counter()-start)
 # Point invalid values retained in CSV; JSON uses explicit null instead of nonstandard NaN.
 clean={**result,'point':{k:(None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v) for k,v in point.items()}}
 dump(stem.with_suffix('.json'),clean);return i,j,result

def main():
 start=time.perf_counter();implementation=implementation_check()
 gate=ROOT/'s04_s02_s03/JOINT_VALIDATION_COMPLETE.json';assert gate.exists(),'joint validation gate not passed'
 gateinfo=loadjson(gate);assert gateinfo.get('status') in ['PASS','COMPLETE','PASSED'],gateinfo
 protocol=loadjson(D/'S07_PROTOCOL_LOCK.json')
 for path,h in protocol['source_hashes'].items():assert sha(path)==h,('source changed',path)
 inp=Q/'inputs/calibration/validation.parquet';f=pd.read_parquet(inp);f['combination']=f.combination.astype(str).str.zfill(3)
 base=f[(f.seed==SEEDS[0])&(f.combination==COMBS[0])].sort_values('sample_id_hash').reset_index(drop=True)
 assert len(f)==14630 and len(base)==418 and base.subject_id.nunique()==416 and base.label.sum()==53 and set(f.cohort)=={'validation'}
 keys=['subject_id','hadm_id','sample_id_hash','label'];z=np.empty((5,7,418))
 for i,s in enumerate(SEEDS):
  for j,c in enumerate(COMBS):
   g=f[(f.seed==s)&(f.combination==c)].sort_values('sample_id_hash').reset_index(drop=True)
   assert base[keys].equals(g[keys]);z[i,j]=g.logit
   assert np.max(np.abs(expit(z[i,j])-g.probability))<1e-12
 draws=np.load(Q/'calibration/calibration_cluster_draws.npz',allow_pickle=False)
 assert np.array_equal(draws['sample_id_hash'],base.sample_id_hash.to_numpy(str)) and np.array_equal(draws['labels'],base.label)
 weights=draws['admission_counts'];assert weights.shape==(R,418)
 assert np.array_equal(draws['patient_ids'][draws['row_patient_inverse']],base.subject_id)
 assert np.array_equal(weights,draws['patient_counts'][:,draws['row_patient_inverse']])
 dump(OUT/'FIT_START.json',dict(status='STARTED_AFTER_JOINT_GATE',gate_sha256=sha(gate),implementation_sha256=sha(D/'S07_IMPLEMENTATION_LOCK.json'),input_sha256=sha(inp),source_hashes=protocol['source_hashes'],point_fit_count=35,bootstrap_fit_count=R*35,versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,statsmodels=statsmodels.__version__),evaluation_read=False,workers=4))
 np.savez_compressed(OUT/'fit_input.npz',label=base.label.to_numpy(float),logit=z,admission_counts=weights,sample_id_hash=base.sample_id_hash.to_numpy(str),subject_id=base.subject_id.to_numpy())
 point=[];pars=np.full((R,5,7,2),np.nan);valid=np.zeros((R,5,7),bool);events=[];allrows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(job,(i,j)) for i in range(5) for j in range(7)]
  for fut in as_completed(futures):
   i,j,result=fut.result();q=result['point'];qrow=dict(seed=SEEDS[i],combination=COMBS[j],n=418,patients=416,deaths=53,**{k:q.get(k,np.nan) for k in ['valid','alpha','beta','raw_alpha','raw_beta','se_alpha','se_beta','iterations','converged','reason']})
   stem=OUT/f'job_{SEEDS[i]}_{COMBS[j]}';a=np.load(stem.with_suffix('.npz'),allow_pickle=False);pars[:,i,j]=a['parameters'];valid[:,i,j]=a['valid']
   for k,name in enumerate(['alpha','beta']):
    ci=interval(pars[:,i,j,k]);qrow.update({name+'_'+a:b for a,b in ci.items()});qrow[name+'_wald_low']=q[name]-1.959963984540054*q['se_'+name];qrow[name+'_wald_high']=q[name]+1.959963984540054*q['se_'+name]
   if q['valid']:
    pred=expit(q['alpha']+q['beta']*z[i,j]);qrow['calibration_mean_risk']=float(pred.mean());qrow['calibration_mortality']=float(base.label.mean())
    assert abs(pred.mean()-base.label.mean())<1e-8
   point.append(qrow);allrows.append(pd.read_parquet(stem.with_suffix('.parquet')));events.append(dict(seed=SEEDS[i],combination=COMBS[j],point_warnings=q['warnings'],point_valid=q['valid'],point_reason=q['reason'],bootstrap_invalid=result['invalid_bootstrap'],bootstrap_events=result['events']))
   print('C_FIT_GROUP',SEEDS[i],COMBS[j],'point_valid',q['valid'],'beta',q['beta'],'bootstrap_invalid',result['invalid_bootstrap'],flush=True)
 point=pd.DataFrame(point).sort_values(['seed','combination']);csv(point,OUT/'alpha_beta.csv');pd.concat(allrows,ignore_index=True).to_parquet(OUT/'bootstrap_alpha_beta_long.parquet',index=False)
 np.savez_compressed(OUT/'bootstrap_alpha_beta.npz',parameters=pars,valid=valid,seeds=np.array(SEEDS),combinations=np.array(COMBS),bootstrap_id=np.arange(R))
 dump(OUT/'FIT_EVENTS.json',dict(point_invalid=int((~point.valid).sum()),bootstrap_invalid=int((~valid).sum()),point_fit_calls=35,bootstrap_fit_calls=70000,failed_fits_retained=True,fallback_used=False,events=events))
 dump(OUT/'FIT_ACCESS_LOG.json',dict(mode='fit',events=READS,worker_read_assets=['fit_input.npz','Q7 vendor statsmodels libraries'],evaluation_read=False,internal251_read=False,source_write=False))
 for path,h in protocol['source_hashes'].items():assert sha(path)==h
 artifacts={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}
 lock=dict(status='COMPLETE' if point.valid.all() else 'FAILED_POINT_FITS',method='unpenalized intercept+slope logistic recalibration',positive_beta_required=True,point_fit_calls=35,bootstrap_fit_calls=70000,point_invalid=int((~point.valid).sum()),bootstrap_invalid=int((~valid).sum()),input_sha256=sha(inp),implementation_sha256=sha(D/'S07_IMPLEMENTATION_LOCK.json'),code_hashes=implementation['code_hashes'],artifacts=artifacts,evaluation_read=False,evaluation_may_start=bool(point.valid.all()),original_sources_unchanged=True,elapsed_seconds=time.perf_counter()-start)
 dump(OUT/'C_PARAMETER_LOCK.json',lock);(OUT/'C_PARAMETER_LOCK.sha256').write_text(sha(OUT/'C_PARAMETER_LOCK.json')+'  C_PARAMETER_LOCK.json\n',encoding='utf-8');print('C_LOCK',lock['status'],lock['elapsed_seconds'],flush=True)
if __name__=='__main__':main()

