"""Fit B/C on independent reserved calibration patients after S02 gate.
Attempts all5x7 cells; invalid fits remainNE and never fall back to old418 parameters.
"""
from expanded_calibration_common import *
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from threadpoolctl import threadpool_limits
O=S/'calibration'

def job(task):
 i,j=task;threadpool_limits(1);guard('fit');start=time.perf_counter()
 a=np.load(O/'calibration_input.npz',allow_pickle=False);sel=a['mask']==CODES[j];y=a['label'][sel];z=a['logit'][i,sel];inv=a['patient_inverse'][sel]
 pc=np.load(O/'patient_counts.npy',mmap_mode='r',allow_pickle=False)
 point=np.full((2,2),np.nan);pointvalid=np.zeros(2,bool);boot=np.full((REPS,2,2),np.nan);valid=np.zeros((REPS,2),bool)
 pointrows=[];drawrows=[];warnings_log=[];calls=0
 for m,(method,kind) in enumerate([('B','offset'),('C','two')]):
  q=fit_glm(y,z,kind=kind,positive=(method=='C'))
  point[m]=[q['alpha'],q['beta']];pointvalid[m]=q['valid'];calls+=1
  pointrows.append(dict(seed=SEEDS[i],mask=CODES[j],method=method,admissions=len(y),patients=int(len(np.unique(a['subject_id'][sel]))),deaths=int(y.sum()),**{k:q.get(k,np.nan) for k in ['valid','alpha','beta','raw_alpha','raw_beta','se_alpha','se_beta','iterations','converged','reason']}))
  warnings_log.append(dict(method=method,point_warnings=q['warnings'],point_reason=q['reason']))
  for b in range(REPS):
   if q['valid']:
    w=np.asarray(pc[b,inv],float);v=fit_glm(y,z,w,kind=kind,positive=(method=='C'));calls+=1
   else:v=dict(valid=False,alpha=np.nan,beta=np.nan,reason='not_refit_after_invalid_point:'+q['reason'],iterations=0,converged=False,warnings=[])
   boot[b,m]=[v['alpha'],v['beta']];valid[b,m]=v['valid']
   drawrows.append(dict(bootstrap_id=b,seed=SEEDS[i],mask=CODES[j],method=method,**{k:v.get(k,np.nan) for k in ['valid','alpha','beta','raw_alpha','raw_beta','iterations','converged','reason']}))
   if v['warnings']:warnings_log.append(dict(method=method,bootstrap_id=b,warnings=v['warnings'],reason=v['reason']))
 stem=O/'jobs'/f'{SEEDS[i]}_{CODES[j]}';np.savez_compressed(stem.with_suffix('.npz'),point_parameters=point,point_valid=pointvalid,bootstrap_parameters=boot,bootstrap_valid=valid)
 pd.DataFrame(drawrows).to_parquet(stem.with_suffix('.parquet'),index=False)
 result=dict(seed=SEEDS[i],mask=CODES[j],point_rows=pointrows,warnings=warnings_log,fit_calls=calls,bootstrap_refit_calls=calls-2,point_invalid=int((~pointvalid).sum()),bootstrap_invalid_by_method=(~valid).sum(0).tolist(),seconds=time.perf_counter()-start)
 dump(stem.with_suffix('.json'),result);return i,j,result

def main():
 guard('fit');threadpool_limits(1);started=time.perf_counter();plan=check_plan();gate=gate_joint()
 require(not (O/'PARAMETER_LOCK.json').exists(),'Alreadyfrozen')
 O.mkdir(parents=True,exist_ok=True);(O/'jobs').mkdir(exist_ok=True)
 c,z,hashes=role_data('reserved_calibration')
 partition=pd.read_csv(R/'data/patient_partition.csv',usecols=['subject_id','role'])
 require(not(set(partition[partition.role.eq('reserved_calibration')].subject_id)&set(partition[partition.role.eq('evaluation')].subject_id)),'cal/evalpatientoverlap')
 sub,inv,pc,rejected=grouped_draws(c,2026120107,O/'patient_counts.npy')
 np.savez_compressed(O/'calibration_input.npz',subject_id=c.subject_id.to_numpy(),hadm_id=c.hadm_id.to_numpy(),sample_id_hash=c.sample_id_hash.to_numpy(str),label=c.label.to_numpy(float),mask=c['mask'].to_numpy(str),logit=z,patient_inverse=inv,patient_ids=sub)
 dump(O/'FIT_START.json',dict(status='STARTED_AFTER_JOINT_GATE',joint_gate_sha256=gate,implementation_lock_sha256=sha(R/'inventory/EXPANDED_S07_IMPLEMENTATION_LOCK.json'),calibration_admissions=len(c),calibration_patients=len(sub),calibration_events=int(c.label.sum()),prediction_hashes=hashes,calibration_bootstrap_seed=2026120107,bootstrap_joint_singleclass_rejected=rejected,evaluation_predictions_used=False,prelocked_model_seeds=SEEDS,workers=4,per_cell_methods=['Boffset','Cintercept+slope'],all35_cells_attempted=True,point_fit_calls_planned=70))
 pars=np.full((5,7,2,2),np.nan);pv=np.zeros((5,7,2),bool);bp=np.full((REPS,5,7,2,2),np.nan);bv=np.zeros((REPS,5,7,2),bool);rows=[];events=[];calls=0
 with ProcessPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(job,(i,j)) for i in range(5) for j in range(7)]
  for f in as_completed(futures):
   i,j,q=f.result();stem=O/'jobs'/f'{SEEDS[i]}_{CODES[j]}';a=np.load(stem.with_suffix('.npz'),allow_pickle=False)
   pars[i,j]=a['point_parameters'];pv[i,j]=a['point_valid'];bp[:,i,j]=a['bootstrap_parameters'];bv[:,i,j]=a['bootstrap_valid']
   for m,row in enumerate(q['point_rows']):
    for k,name in enumerate(['alpha','beta']):
     row.update({name+'_'+kk:vv for kk,vv in ci(bp[:,i,j,m,k]).items()})
     value=row[name];se=row['se_'+name];row[name+'_wald_low']=value-1.959963984540054*se;row[name+'_wald_high']=value+1.959963984540054*se
    rows.append(row)
   calls+=q['fit_calls'];events.append(dict(seed=SEEDS[i],mask=CODES[j],point_invalid=q['point_invalid'],bootstrap_invalid_by_method=q['bootstrap_invalid_by_method']))
   print('CALIBRATION_CELL',SEEDS[i],CODES[j],'invalid',q['point_invalid'],flush=True)
 csv(rows,O/'calibration_parameters.csv')
 np.savez_compressed(O/'all_parameters.npz',point=pars,point_valid=pv,bootstrap=bp,bootstrap_valid=bv,seeds=SEEDS,masks=CODES,methods=['B','C'])
 for name,h in hashes.items():require(sha(R/'predictions'/name)==h,'Source changedduringfit')
 artifacts={str(p.relative_to(O)):sha(p) for p in O.rglob('*') if p.is_file()}
 lock=dict(status='LOCKED_WITH_FAILURES' if not pv.all() else 'LOCKED_ALL_VALID',evaluation_may_start=True,point_cells=35,point_fit_calls=70,actual_total_glm_fit_calls=calls,actual_bootstrap_fit_calls=calls-70,requested_bootstrap_per_valid_point=REPS,point_invalid_by_method=(~pv).sum((0,1)).tolist(),invalid_cells_retained=True,invalid_fallback=False,calibration_admissions=len(c),calibration_patients=len(sub),calibration_events=int(c.label.sum()),evaluation_used_for_parameter_fit=False,all_rawA_evaluation_retained=True,full_mixed_B_C_requires_all_present_masks_estimable_for_each_seed=True,partial_common_subset_separately_labelled=True,macro_requires_all_prespecified_components=True,point_sources='new reserved_calibration actualmasks only;no old418param reuse',source_prediction_hashes=hashes,implementation_sha256=sha(R/'inventory/EXPANDED_S07_IMPLEMENTATION_LOCK.json'),artifacts=artifacts,cell_status=events,seconds=time.perf_counter()-started)
 dump(O/'PARAMETER_LOCK.json',lock);(O/'PARAMETER_LOCK.sha256').write_text(sha(O/'PARAMETER_LOCK.json')+'  PARAMETER_LOCK.json\n',encoding='utf8')
 print('PARAMETERS_FROZEN',lock['status'],flush=True)
if __name__=='__main__':main()
