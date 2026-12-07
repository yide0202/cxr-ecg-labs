"""Verify completed pressure output integrity and summarize requested actual results."""
from pathlib import Path
import json,hashlib
import pandas as pd
import pyarrow.parquet as pq
D=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
complete=json.loads((D/'PRESSURE_COMPLETE.json').read_text(encoding='utf-8'));assert complete['status']=='COMPLETE'
for rel,h in complete['outputs'].items():assert sha(D/rel)==h,rel
bindings=json.loads((D/'results/PREDICTION_BINDINGS.json').read_text(encoding='utf-8'))
for r in bindings:assert sha(r['path'])==r['prediction_sha256'],r['path']
root=D.parents[1];frozen=root/'s05/W2_ALL5_FROZEN.json'
assert sha(frozen)==complete['gate_hashes']['w2']
for r in json.loads(frozen.read_text(encoding='utf-8'))['runs']:assert sha(r['checkpoint'])==r['best_checkpoint_sha256']
per=pd.read_csv(D/'statistics/Table_A35_each_model_seed.csv');by=pd.read_csv(D/'statistics/Table_A35_each_allocation.csv');var=pd.read_csv(D/'statistics/Table_A35_mask_variability.csv');pair=pd.read_csv(D/'statistics/Table_A35_paired_differences.csv')
assert len(per)==4950 and len(by)==990 and len(var)==90 and len(pair)==825
assert not per.duplicated(['model','mask_seed','rate','seed','metric']).any()
assert per.groupby(['model','mask_seed','rate','metric']).size().eq(5).all()
for row in by.itertuples(index=False):
 x=per[(per.model==row.model)&(per.mask_seed==row.mask_seed)&(per.rate==row.rate)&(per.metric==row.metric)].value
 assert abs(x.mean()-row.mean)<1e-14 and abs(x.std(ddof=1)-row.sd)<1e-14
for row in var.itertuples(index=False):
 x=by[(by.model==row.model)&(by.rate==row.rate)&(by.metric==row.metric)&(by.mask_seed!=20260904)]['mean']
 assert len(x)==10 and abs(x.mean()-row.mask_mean)<1e-14 and abs(x.std(ddof=1)-row.mask_sd)<1e-14
files=list((D/'predictions').glob('*.parquet'));assert len(files)==30
rows=sum(pq.read_metadata(p).num_rows for p in files);assert rows==5779950
assert pq.read_metadata(D/'results/allocations_with_case_index.parquet').num_rows==192665
c=pd.read_csv(D/'results/mask_composition.csv',dtype={'mask':str});assert len(c)==385
assert c.groupby(['mask_seed','rate']).admissions.sum().eq(3503).all() and c.groupby(['mask_seed','rate']).deaths.sum().eq(207).all()
expected={.1:350,.3:1051,.5:1752,.7:2452,.9:3153}
for rate,n in expected.items():assert c[(c.rate==rate)&(c['mask']!='111')].groupby('mask_seed').admissions.sum().eq(n).all()
result={'status':'PASS','output_hashes_checked':len(complete['outputs']),'per_seed_metric_rows':len(per),'per_allocation_metric_rows':len(by),'ten_mask_summary_rows':len(var),'paired_difference_rows':len(pair),'prediction_rows':rows,'patient_allocation_rows':192665,'new_mask_generation':0,'source_results_changed':False,'original_Figure4_max_error':complete['original_Figure4_max_error'],'clinical_numeric_spotcheck_max_error':complete['metric_algebra_max_error'],'point_aggregation_and_sampleSD_verified':True}
with (D/'PRESSURE_VERIFICATION.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
var.to_csv(D/'results/report_full_pressure_summary.csv',index=False,encoding='utf-8-sig')
directions=[]
for (model,rate,m),g in pair[pair.mask_seed!=20260904].groupby(['comparator','rate','metric']):
 assert len(g)==10
 old=pair[(pair.comparator==model)&(pair.rate==rate)&(pair.metric==m)&(pair.mask_seed==20260904)].iloc[0]
 directions.append(dict(comparator=model,rate=rate,metric=m,direction='Comparator minus Our',ten_mask_mean_difference=float(g.difference.mean()),ten_mask_min_difference=float(g.difference.min()),ten_mask_max_difference=float(g.difference.max()),positive_difference_count=int((g.difference>0).sum()),negative_difference_count=int((g.difference<0).sum()),CI_entirely_positive_count=int((g.ci95_low>0).sum()),CI_entirely_negative_count=int((g.ci95_high<0).sum()),CI_crosses_zero_count=int(((g.ci95_low<=0)&(g.ci95_high>=0)).sum()),original_difference=float(old.difference),original_ci95_low=float(old.ci95_low),original_ci95_high=float(old.ci95_high)))
pd.DataFrame(directions).to_csv(D/'results/report_paired_direction_all_rates.csv',index=False,encoding='utf-8-sig')
with (D/'results/REPORT_TABLES_MANIFEST.json').open('x',encoding='utf-8') as f:json.dump({'verification_code_sha256':sha(__file__),'source_paired_sha256':sha(D/'statistics/Table_A35_paired_differences.csv'),'source_variability_sha256':sha(D/'statistics/Table_A35_mask_variability.csv'),'summary_sha256':sha(D/'results/report_full_pressure_summary.csv'),'direction_table_sha256':sha(D/'results/report_paired_direction_all_rates.csv'),'scope':'Presentation only; all prespecified rates and comparisons retained; no new models/tests/fits'},f,indent=2)
print(json.dumps(result))
print(var[(var.rate==.9)&var.metric.isin(['AUPRC','Brier'])][['model','metric','mask_mean','mask_sd','mask_min','mask_max','original_mean','original_patient_ci_low','original_patient_ci_high']].to_string(index=False))