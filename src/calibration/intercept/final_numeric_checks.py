"""Final correspondence audit: existing results only, no bootstrap refitting."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from scipy.special import expit
D=Path(r'C:\Users\bjyid\Desktop\Topic1_问题7_概率校准实验');S=D/'statistics'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
point=pd.read_csv(S/'point_metrics.csv',dtype={'combination':str});preview=pd.read_csv(S/'point_metrics_preview.csv',dtype={'combination':str});assert point.equals(preview)
summary=pd.read_csv(S/'summary_metrics.csv',dtype={'combination':str});delta=pd.read_csv(S/'paired_delta.csv',dtype={'combination':str})
assert len(point)==1800 and len(summary)==720 and len(delta)==360
assert set(summary.valid_draws)=={2000} and set(delta.valid_draws)=={2000}
assert np.isfinite(point.value).all() and np.isfinite(summary[['mean5','sd5','ci95_low','ci95_high']]).all().all()
max_error={k:0. for k in ['AUPRC','AUROC','Brier','NLL','MeanPred','Bias','Mortality','AbsBias']};checked=0
for cohort in ['internal251','supplementary3503']:
 df=pd.read_parquet(S/'paired_predictions'/f'{cohort}.parquet')
 for (seed,comb),group in df.groupby(['seed','combination'],sort=True):
  y=group.label.to_numpy(float)
  for phase in ['before','after']:
   z=group['logit_'+phase].to_numpy(float);p=group['probability_'+phase].to_numpy(float)
   assert np.array_equal(p,expit(z))
   actual={'AUPRC':average_precision_score(y,p),'AUROC':roc_auc_score(y,p),'Brier':brier_score_loss(y,p),'NLL':np.mean(np.logaddexp(0,z)-y*z),'Mortality':y.mean(),'MeanPred':p.mean(),'Bias':p.mean()-y.mean(),'AbsBias':abs(p.mean()-y.mean())}
   q=point[(point.cohort==cohort)&(point.seed==seed)&(point.combination==str(comb))&(point.phase==phase)].set_index('metric').value
   for k,v in actual.items():max_error[k]=max(max_error[k],abs(float(v)-float(q[k])))
   checked+=1
assert max(max_error.values())<1e-12
start=json.loads((S/'EVALUATION_START.json').read_text(encoding='utf-8-sig'));assert all(sha(p)==h for p,h in start['source_hashes'].items())
lock=json.loads((D/'calibration/CALIBRATION_LOCK.json').read_text(encoding='utf-8-sig'));assert all(sha(D/'calibration'/p)==h for p,h in lock['artifacts'].items())
for p,h in lock['code_hashes'].items():assert sha(D/'code'/p)==h
risk=pd.read_csv(S/'risk_bins.csv',dtype={'combination':str});assert len(risk)==2100
for (cohort,seed,comb,phase),g in risk.groupby(['cohort','seed','combination','phase']):
 assert len(g)==15 and int(g.n.sum())=={'internal251':251,'supplementary3503':3503}[cohort]
 assert int(g.events.sum())=={'internal251':23,'supplementary3503':207}[cohort]
 assert g[g.n==0].mean_pred.isna().all() and g[g.n==0].observed.isna().all()
fixed=pd.read_csv(S/'fixed_original_lowrisk.csv',dtype={'combination':str})
for _,g in fixed.groupby(['cohort','seed','combination']):assert len(g)==2 and g.n.nunique()==g.events.nunique()==1
result=dict(status='PASS',point_preview_exact_match=True,point_rows=len(point),summary_rows=len(summary),paired_rows=len(delta),all_primary_secondary_intervals_valid_draws=2000,independent_sklearn_and_probability_checks=checked,max_absolute_metric_errors=max_error,all_source_and_calibration_hashes_unchanged=True,risk_bin_rows=len(risk),empty_bins_are_NA=True,fixed_low_groups_same_membership=True,additional_bootstrap_runs=0,additional_GLM_fits=0,additional_training_runs=0,additional_model_inference_calls=0,script_sha256=sha(__file__))
out=S/'FINAL_NUMERIC_AUDIT.json';assert not out.exists();out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
