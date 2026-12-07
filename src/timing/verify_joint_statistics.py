from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
D=Path(r'C:\Users\bjyid\Desktop\Topic1投稿\topic1_final\s04_s02_s03')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
complete=json.loads((D/'statistics/STATISTICS_COMPLETE.json').read_text(encoding='utf-8'))
plan=json.loads((D/'STATISTICS_PLAN.json').read_text(encoding='utf-8'))
assert sha(D/'code/joint_statistics.py')==plan['code_sha256']
assert sha(D/'STATISTICS_PLAN.json')==complete['statistics_plan_sha256']
assert sha(D/'data/COHORT_INPUT_LOCK.json')==complete['data_lock_sha256']
assert sha(D/'predictions/INFERENCE_COMPLETE.json')==complete['inference_complete_sha256']
for name,digest in complete['outputs'].items():assert sha(D/'statistics'/name)==digest,name
c=pd.read_parquet(D/'data/cohort_4345.parquet').sort_values('candidate_row').reset_index(drop=True)
base=c[c.eligible_t24].reset_index(drop=True)
draws=np.load(D/'statistics/fixed24_patient_draws.npz')
assert np.array_equal(draws['hadm_id'],base.hadm_id)
assert np.array_equal(draws['admission_counts'],draws['patient_counts'][:,draws['row_patient_inverse']])
assert (draws['patient_counts'].sum(1)==3674).all()
assert np.array_equal(draws['admission_counts'],np.load(D/'statistics/common_patient_draws.npz')['admission_counts'])
metrics=np.load(D/'statistics/fixed24_bootstrap_metrics.npz')
point=metrics['point_all_nonempty'];bt=metrics['bootstrap_all_nonempty'];maxerr=0.
for i,s in enumerate(range(20260904,20260909)):
 p=pd.read_parquet(D/f'predictions/{s}_t24.parquet').set_index('hadm_id').loc[base.hadm_id]
 y=p.label.to_numpy();prob=p.probability.to_numpy()
 expect=np.array([average_precision_score(y,prob),roc_auc_score(y,prob),brier_score_loss(y,prob)])
 maxerr=max(maxerr,float(np.max(np.abs(expect-point[i]))))
 for r in [0,1,2,3,4,19,99,199,999,1999]:
  w=draws['admission_counts'][r]
  v=np.array([average_precision_score(y,prob,sample_weight=w),roc_auc_score(y,prob,sample_weight=w),brier_score_loss(y,prob,sample_weight=w)])
  maxerr=max(maxerr,float(np.max(np.abs(v-bt[i,r]))))
assert maxerr<1e-12,maxerr
summary=pd.read_csv(D/'statistics/Table5_actual_mask_results.csv',dtype={'mask':str})
for k,m in enumerate(['AUPRC','AUROC','Brier']):
 row=summary[(summary['mask']=='all_nonempty')&(summary.metric==m)].iloc[0]
 assert abs(row['mean']-point[:,k].mean())<1e-14
 assert abs(row['sd']-point[:,k].std(ddof=1))<1e-14
 assert np.allclose([row.ci95_low,row.ci95_high],np.quantile(bt[:,:,k].mean(0),[.025,.975]),atol=1e-14)
for code in ['101','110']:
 rows=summary[summary['mask']==code]
 assert rows.loc[rows.metric.isin(['AUPRC','AUROC']),'mean'].isna().all()
 assert rows.loc[rows.metric=='Brier','mean'].notna().all()
assert len(base)==3917 and int(base.label.sum())==168 and len(c)==4345
assert len(c[~c.eligible_t24])==428
assert int(c.death_at_or_before_t24.sum())==57
assert int(c.loc[~c.eligible_t24,'label'].sum())==58
result={'status':'PASS','saved_output_hashes_checked':len(complete['outputs']),'point_metrics_checked':15,'weighted_bootstrap_metrics_independently_checked':150,'max_absolute_metric_error_vs_sklearn':maxerr,'five_seed_mean_sampleSD_CI_verified':True,'shared_patient_cluster_draws_verified':True,'NA_singleclass_rules_verified':True,'counts_closed':True,'source_code_sha256':sha(D/'code/joint_statistics.py'),'statistics_complete_sha256':sha(D/'statistics/STATISTICS_COMPLETE.json'),'clarifications':['428 excluded at24 include58 final inhospital deaths;57 occurred by24h, these are distinct fields.','Zero-event subgroups have undefined discrimination and degenerate nonparametric mortality CI; this is not evidence of truezero population mortality.'],'mainline_writes':False,'new_model_fits':0}
with (D/'JOINT_STATISTICS_VERIFICATION.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result))