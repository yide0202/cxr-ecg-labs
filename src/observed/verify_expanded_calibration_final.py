"""Post-completion arithmetic/coverage verification without new model runs or fits."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];S=R/'s07';E=S/'evaluation'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def require(b,s):
 if not b:raise RuntimeError(s)
def main():
 gate=json.loads((S/'S07_COMPLETE.json').read_text());require(gate['status']=='COMPLETE','S07 incomplete')
 fix=S/'ranking_precision_fix_v1';fr=json.loads((fix/'RANKING_FIX_COMPLETE.json').read_text());require(fr['status']=='PASS','Ranking fix incomplete')
 for n,h in fr['artifacts'].items():require(sha(fix/n)==h,'Ranking revision changed '+n)
 for n,h in gate['artifacts'].items():require(sha(S/n)==h,'ChangedS07artifact '+n)
 c=np.load(S/'calibration/all_parameters.npz',allow_pickle=False);a=np.load(fix/'all_bootstrap_metrics.npz',allow_pickle=False);old=np.load(R/'statistics/evaluation_bootstrap_metrics.npz',allow_pickle=False)
 masks=list(a['masks']) if 'masks' in a else ['001','010','100','011','101','110','111']
 maxraw=0.;maxrank=0.;diagnostic_point_invalid=0
 for mask in masks+['all_nonempty']:
  point=a['point_'+mask][:,0][:,[8,7,5]];op=old['point_'+mask]
  require(np.array_equal(np.isnan(point),np.isnan(op)),'Rawpoint validitychanged '+mask)
  good=np.isfinite(point);maxraw=max(maxraw,float(np.max(abs(point[good]-op[good]))) if good.any() else 0.)
  bt=a['fixed_'+mask][:,0][:,:,[8,7,5]];ob=old['bootstrap_'+mask]
  require(np.array_equal(np.isnan(bt),np.isnan(ob)),'Rawbootstrap validitychanged '+mask)
  good=np.isfinite(bt);maxraw=max(maxraw,float(np.max(abs(bt[good]-ob[good]))) if good.any() else 0.)
 for mask in masks:
  for u in ['fixed','two_source']:
   v=a[u+'_'+mask]
   for m in [1,2]:
    d=v[:,m,:,:][:,:,[7,8]]-v[:,0,:,:][:,:,[7,8]]
    good=np.isfinite(d)
    if good.any():maxrank=max(maxrank,float(abs(d[good]).max()))
 for f in (E/'jobs').glob('*.json'):
  info=json.loads(f.read_text());p=np.load(f.with_suffix('.npz'),allow_pickle=False)['point']
  for m,method in enumerate(['A','B','C']):
   if info['method_valid'][method]:diagnostic_point_invalid+=int((~np.isfinite(p[m,3:5])).sum())
 require(maxraw<1e-12,'Rawstat mismatch')
 require(maxrank<1e-12,'Withinmask ranking changed beyondnumericaltolerance')
 for group in ['Macro6','Macro7','all_nonempty']:
  p=a['point_'+group]
  if group=='Macro6':require(np.isnan(p[:,1:]).all(),'InvalidcalMacro6 partiallyaveraged')
  if group=='Macro7':require(np.isnan(p).all(),'Empty111 Macro7 partiallyaveraged')
  if group=='all_nonempty':require(np.isnan(p[:,1:]).all(),'Invalidfullcalpopulation silentlyrestricted')
 meta=json.loads((E/'EVALUATION_START.json').read_text())
 require(meta['common_estimable_masks']==['001','010','100','011','101'],'Unexpectedcommonmask definition')
 require(meta['common_subset_admissions']==65189,'Unexpectedcommoncasecount')
 ps=pd.read_csv(fix/'per_seed_metrics.csv',dtype={'mask':str});su=pd.read_csv(fix/'Table_A34_summary.csv',dtype={'mask':str})
 for (mask,method,metric),g in ps.groupby(['mask','method','metric']):
  vals=g.sort_values('seed').value.to_numpy();require(len(vals)==5,'Missingseed')
  for _,r in su[(su['mask']==mask)&(su.method==method)&(su.metric==metric)].iterrows():
   if np.isfinite(vals).all():require(abs(vals.mean()-r.mean5)<1e-11 and abs(vals.std(ddof=1)-r.sd5)<1e-11,'Five-seedaggregation')
   else:require(np.isnan(r.mean5),'Invalidseed silentlyexcluded')
 risk=pd.read_csv(E/'risk_bins_15.csv',dtype={'mask':str});coverage=pd.read_csv(E/'calibrator_evaluation_coverage.csv',dtype={'mask':str})
 for _,r in coverage.iterrows():
  rows=risk[(risk.seed==r.seed)&(risk['mask']==r['mask'])&(risk.method==r.method)]
  if r.whole_group_estimable:require(rows.admissions.sum()==r.admissions and rows.deaths.sum()==r.deaths,'Riskbinscensus')
 report=json.loads((E/'EVALUATION_COMPLETE.json').read_text())
 out={'status':'PASS','scope':'Arithmetic, case coverage, hashes, unchanged raw statistics and corrected ranking; not a claim that extreme diagnostic GLM estimates are reliable','ranking_fix_complete_sha256':sha(fix/'RANKING_FIX_COMPLETE.json'),'ranking_statistics_directory':str(fix),'old_numerical_ranking_failure_preserved':True,'S07_complete_sha256':sha(S/'S07_COMPLETE.json'),'raw_A_point_and_bootstrap_max_error_vs_joint':maxraw,'withinmask_fixed_and_two_source_ranking_max_error':maxrank,'full_cohort_B_C_NE_preserved':True,'strict_macro_missing_cells_preserved':True,'common_subset_admissions':meta['common_subset_admissions'],'common_subset_patients':meta['common_subset_patients'],'common_subset_deaths':meta['common_subset_deaths'],'diagnostic_bootstrap_invalid_reported':report['diagnostic_invalid'],'diagnostic_point_invalid_additional':diagnostic_point_invalid,'diagnostic_invalid_total':report['diagnostic_invalid']+diagnostic_point_invalid,'diagnostic_count_note':'EVALUATION_COMPLETE diagnostic_invalid counts bootstrap diagnostics; point invalids separately counted here from actual attempted methods. Diagnostic fits never alter predictions.','five_seed_mean_sampleSD_verified':True,'risk_bin_counts_closed':True,'all_old418_3503_preserved':True,'new_fitting_in_this_verification':False}
 with (R/'inventory/S07_FINAL_ACCEPTANCE.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
 print(json.dumps(out,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
