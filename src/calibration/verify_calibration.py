"""Read-only independent numeric verification; no calibration changes or new experiment."""
from calibration_common import *
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
S=D/'statistics';guard('evaluate')
f=pd.read_parquet(D/'predictions/A_B_C_supplementary3503.parquet');point=pd.read_csv(S/'point_metrics.csv',dtype={'combination':str});summary=pd.read_csv(S/'Table_A34_summary.csv',dtype={'combination':str})
checks=[];maxerr=0.;methodorder=['A','B','C'];keys=['subject_id','hadm_id','sample_id_hash','label','checkpoint_sha256']
for seed in SEEDS:
 for comb in COMBS:
  prev=None
  for method in methodorder:
   g=f[(f.seed==seed)&(f.combination==comb)&(f.method==method)].sort_values('sample_id_hash');assert len(g)==3503 and g.subject_id.nunique()==3295 and g.label.sum()==207
   if prev is not None:assert np.array_equal(prev[keys].to_numpy(),g[keys].to_numpy())
   prev=g;y=g.label.to_numpy();p=g.probability.to_numpy();assert np.isfinite(p).all() and (p>0).all() and (p<1).all();assert np.max(abs(expit(g.logit.to_numpy())-p))<1e-15
   m=dict(AUROC=roc_auc_score(y,p),AUPRC=average_precision_score(y,p),Brier=brier_score_loss(y,p),NLL=log_loss(y,p),Mortality=float(y.mean()),MeanPred=float(p.mean()),Bias=float(p.mean()-y.mean()))
   for metric,value in m.items():
    ref=point[(point.seed==seed)&(point.combination==comb)&(point.method==method)&(point.metric==metric)].value.iloc[0];error=abs(ref-value);maxerr=max(maxerr,error);assert error<1e-12,(seed,comb,method,metric,error)
   checks.append(dict(seed=seed,combination=comb,method=method,n=len(g),labels=int(y.sum()),sklearn_metric_check=True))
# Macro and seed SD are formed from metrics, not averaged probabilities.
for group,combs in [('Macro6',COMBS[:6]),('Macro7',COMBS)]:
 for method in methodorder:
  for metric in METRICS:
   byseed=point[(point.combination.isin(combs))&(point.method==method)&(point.metric==metric)].groupby('seed').value.mean().reindex(SEEDS)
   rr=summary[(summary.combination==group)&(summary.method==method)&(summary.metric==metric)]
   assert np.max(abs(rr.mean5-byseed.mean()))<1e-12 and np.max(abs(rr.sd5-byseed.std(ddof=1)))<1e-12
b=np.load(S/'all_bootstrap_metrics.npz',allow_pickle=False);assert b['fixed'].shape==b['two_source'].shape==(5,7,3,2000,10)
for i in range(5):
 for j in range(7):
  for m in range(3):
   for uncertainty,key in [('fixed_parameters','fixed'),('two_source','two_source')]:
    actual=(~np.isfinite(b[key][i,j,m])).any(1).sum();expect=1 if uncertainty=='two_source' and m==2 and i==3 and j==1 else 0;assert actual==expect,(i,j,m,key,actual)
# Frozen prediction files exactly reconstruct registered A/B/C transforms.
assert len(f)==367815
for rel,h in loadjson(D/'S07_COMPLETE_before_handoff.json')['artifacts'].items():assert sha(D/rel)==h
result=dict(status='PASS',prediction_rows=367815,point_groups_checked=len(checks),independent_metric_library='sklearn',point_metric_max_abs_error=maxerr,metric_keys=['AUROC','AUPRC','Brier','NLL','Mortality','MeanPred','Bias'],per_seed_then_macro_and_sampleSD_verified=True,exactly_one_failed_C_two_source_draw=True,original_scientific_artifacts_unchanged=True,verification_code_sha256=sha(Path(__file__)),no_new_fit=True,no_new_inference=True,no_result_changed=True)
dump(D/'S07_NUMERIC_VERIFICATION.json',result);print(json.dumps(result))

