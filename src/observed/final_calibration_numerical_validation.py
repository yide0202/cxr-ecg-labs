"""Final receipt: hash/bitwise/coverage acceptance of S07 plus two numerical-only revisions."""
from pathlib import Path
import json,hashlib,csv,time
import numpy as np
R=Path(__file__).resolve().parents[1];S=R/'s07';E=S/'evaluation';K=S/'ranking_precision_fix_v1';D=S/'diagnostic_precision_fix_v1';I=R/'inventory'
def need(b,s):
 if not b:raise RuntimeError(s)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def verify_receipt(base,r,key):
 for n,h in r[key].items():need(sha(base/n)==h,'Receipt changed '+str(base/n))
def main():
 outpath=I/'S07_FINAL_NUMERICAL_ACCEPTANCE.json';need(not outpath.exists(),'Refuse overwrite')
 original=read(S/'S07_COMPLETE.json');rank=read(K/'RANKING_FIX_COMPLETE.json');diag=read(D/'DIAGNOSTIC_FIX_COMPLETE.json');params=read(S/'calibration/PARAMETER_LOCK.json')
 need(original['status']=='COMPLETE' and rank['status']=='PASS' and diag['status']=='PASS','Incomplete prerequisite')
 verify_receipt(S,original,'artifacts');verify_receipt(K,rank,'artifacts');verify_receipt(D,diag,'files');verify_receipt(S/'calibration',params,'artifacts')
 for p,h in diag['ranking_sources'].items():need(sha(p)==h,'Rank input changed')
 a=np.load(E/'all_bootstrap_metrics.npz');k=np.load(K/'all_bootstrap_metrics.npz');d=np.load(D/'all_bootstrap_metrics.npz');cp=np.load(S/'calibration/all_parameters.npz');nr=[0,1,2,4,5,6,9]
 need(set(a.files)==set(k.files)==set(d.files),'Array schema mismatch')
 for name in a.files:
  if name.startswith(('point_','fixed_','two_source_')):
   need(d[name][...,nr].tobytes()==a[name][...,nr].tobytes(),'Original non-corrected metrics changed '+name)
   need(d[name][...,[7,8]].tobytes()==k[name][...,[7,8]].tobytes(),'Corrected ranking changed '+name)
   need(np.array_equal(np.isnan(d[name][...,np.arange(10)!=3]),np.isnan(a[name][...,np.arange(10)!=3])),'Non-CITL eligibility changed')
  else:need(d[name].tobytes()==a[name].tobytes(),'Metadata changed')
 for name in ['per_seed_metrics.csv','Table_A34_summary.csv','Table_A34_paired_differences.csv']:
  old=rows(E/name);rankrows=rows(K/name);final=rows(D/name)
  need(len(old)==len(final),'CSV count changed')
  for x,y,z in zip(old,rankrows,final):
   if x['metric'] not in ['CITL','AUROC','AUPRC']:need(x==z,'Unrelated CSV metric changed')
   if x['metric'] in ['AUROC','AUPRC']:need(y==z,'Final CSV ranking changed')
 effective=rows(D/'Table_A34_summary.csv');paired=rows(D/'Table_A34_paired_differences.csv')
 for n in ['Macro7','all_nonempty']:
  p=d['point_'+n]
  need(np.isnan(p).all() if n=='Macro7' else np.isnan(p[:,1:]).all(),'Unavailable whole-population calibration silently restricted')
 need(np.isnan(d['point_Macro6'][:,1:]).all(),'Incomplete macro hidden')
 for mask in ['001','010','100','011','101','110','111']:
  for prefix in ['point','fixed','two_source']:
   v=d[prefix+'_'+mask]
   for m in [1,2]:
    diff=v[:,m,...,7:9]-v[:,0,...,7:9];g=np.isfinite(diff);need(not g.any() or abs(diff[g]).max()<1e-12,'Corrected monotonicity changed')
 calcounts={}
 for m,name in enumerate(['B','C']):
  valid=int(cp['point_valid'][:,:,m].sum());success=int(cp['bootstrap_valid'][:,:,:,m].sum())
  calcounts[name]=dict(point_attempts=35,point_valid=valid,point_invalid=35-valid,bootstrap_attempts=valid*2000,bootstrap_success=success,bootstrap_failed=valid*2000-success,bootstrap_not_attempted_due_invalid_point=(35-valid)*2000)
 rootcalls=0
 for p in (D/'jobs').glob('*.npz'):
  z=np.load(p)
  rootcalls+=int(np.nansum(z['point_root_calls'])+np.nansum(z['fixed_root_calls'])+np.nansum(z['two_source_root_calls'][1:]))
 change=read(K/'RANKING_CHANGE_AUDIT.json');meta=read(E/'EVALUATION_START.json');fitaccept=read(I/'S07_PARAMETER_ACCEPTANCE.json')
 filenames=['all_bootstrap_metrics.npz','per_seed_metrics.csv','Table_A34_summary.csv','Table_A34_paired_differences.csv'];hashes={n:sha(D/n) for n in filenames}
 model_summary=[x for x in effective if x['mask']=='common_estimable_subset' and x['metric'] in ['Brier','NLL','CITL','Slope','Bias','AbsBias','AUROC','AUPRC']]
 output=dict(status='PASS_WITH_LIMITATIONS',scope='Numerical precision, provenance, immutable data/calibrators/predictions, exact metric isolation and prelocked missing-cell rules; does not certify universal clinical utility',final_statistics_directory=str(D),final_statistics_files={n:str(D/n) for n in filenames},final_statistics_sha256=hashes,source_receipts={str(p):sha(p) for p in [S/'S07_COMPLETE.json',K/'RANKING_FIX_COMPLETE.json',D/'DIAGNOSTIC_FIX_COMPLETE.json',S/'calibration/PARAMETER_LOCK.json',I/'JOINT_VALIDATION_COMPLETE.json']},original_outputs_preserved=True,unchanged=dict(model_weights=True,calibration_point_and_bootstrap_parameters=True,patient_roles_labels_and_ids=True,patient_resampling_weights=True,raw_and_calibrated_probabilities=True,Brier_NLL_Slope_MeanPred_Bias_Mortality_AbsBias_bitwise=True,ranking_after_rankfix_bitwise=True,non_CITL_validity_masks=True),actual_corrections=dict(ranking=change,diagnostic_CITL_saved_cell_counts=diag['diagnostic_CITL_counts'],diagnostic_CITL_actual_brentq_calls=rootcalls,diagnostic_CITL_normalized_score_max=diag['maximum_new_abs_normalized_score'],diagnostic_solver_is_not_probability_recalibration=True),calibration_attempt_counts=calcounts,point_fit_attempts=params['point_fit_calls'],bootstrap_fit_attempts=params['actual_bootstrap_fit_calls'],new_model_training=0,new_calibrator_refitting_during_repairs=0,new_bootstrap_draws_during_repairs=0,independent_evaluation=dict(admissions=meta['evaluation_admissions'],patients=meta['evaluation_patients'],deaths=meta['evaluation_deaths']),common_estimable_subset=dict(admissions=meta['common_subset_admissions'],patients=meta['common_subset_patients'],deaths=meta['common_subset_deaths'],masks=meta['common_estimable_masks']),remaining_limits=['111 has no admissions; 110 calibration has no deaths. B/C whole65,331 estimates remain NE; report common65,189 separately.','All prespecified macro components are required; Macro7 and B/C Macro6 remain NE, not available-cell averages.','Cal010 has only3 events and cal100 only4 events. Failed two-source fits are not resampled or replaced. Exact valid counts are attached per metric and contrast.','Extreme finite calibration bootstrap coefficients are retained under the original rules; solver correction changes diagnostic estimates only, not predictions or probability-correction parameters.','Only one largest-absolute common-subset slope was independently re-solved; this is not an exhaustive guarantee for every slope.','Diagnostic CITL with numerically zero/nonfinite Fisher remains NE under the independently locked precision rule; report actual valid draws, not a full2000 assumption.'],final_common_metric_uncertainty=model_summary,all_valid_draw_counts_path=str(D/'Table_A34_summary.csv'),all_paired_valid_draw_counts_path=str(D/'Table_A34_paired_differences.csv'),slope_check=diag['slope_diagnostic'],timing_seconds=dict(original_calibration=params.get('seconds'),original_evaluation=original['seconds'],ranking_correction=rank['seconds'],CITL_diagnostic_correction=diag['seconds']),script_sha256=sha(__file__))
 with outpath.open('x',encoding='utf8') as f:json.dump(output,f,ensure_ascii=False,indent=2)
 outpath.with_suffix('.json.sha256').write_text(sha(outpath)+'\n',encoding='ascii');print(json.dumps(dict(status=output['status'],path=str(outpath),sha256=sha(outpath),final_statistics_directory=str(D),calibration_attempt_counts=calcounts,CITL_brentq_calls=rootcalls),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
