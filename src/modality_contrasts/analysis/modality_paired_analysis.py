"""P1-11 descriptive within-model modality contrasts, using original frozen outputs.
No source imports with side effects, no training/inference, no source writes.
Run with bundled Python; all new files remain beside this script.
"""
from pathlib import Path
import hashlib,json,platform,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent/'_deps'))
import numpy as np
import pandas as pd
import scipy,sklearn
from scipy.special import expit
from sklearn.metrics import average_precision_score,brier_score_loss
from threadpoolctl import threadpool_limits
from docx import Document

OUT=Path(__file__).resolve().parent
SOURCE=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'] + '/supplementary_validation_cxr_early_v1')
PAPER=Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT'] + '/论文1.docx')
SEEDS=list(range(20260904,20260909));CODES=['001','010','100','011','101','110','111']
LABELS={'001':'Labs only','010':'ECG only','100':'CXR only','011':'ECG + Labs','101':'CXR + Labs','110':'CXR + ECG','111':'CXR + ECG + Labs'}
METRICS=['AUPRC','Brier'];IX=[1,5];CHECK_REPS=[0,1,499,999,1999]
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()
def readjson(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def outjson(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def weighted_ap_brier(y,p,w):
 # Independent vectorized AP with explicit tied-score groups, for cache verification.
 order=np.argsort(-p,kind='stable');s=p[order]
 ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
 sy=y[order];sw=w[:,order]
 pos=np.cumsum(sw*sy,axis=1)[:,ends];allw=np.cumsum(sw,axis=1)[:,ends]
 positive_in_group=np.diff(pos,axis=1,prepend=0)
 precision=np.divide(pos,allw,out=np.zeros_like(pos),where=allw!=0)
 ap=(precision*positive_in_group).sum(axis=1)/pos[:,-1]
 brier=(w@((p-y)**2))/w.sum(axis=1)
 return np.column_stack([ap,brier])

def main():
 started=time.perf_counter()
 assert OUT.is_relative_to(Path(__import__('os').environ['TOPIC1_PAPER_WORK_ROOT']))
 config={'analysis':'P1-11 within-unified-model descriptive modality contrasts','date':'2026-11-02','source_root':str(SOURCE),'model':'proposed (registered unified model)','seeds':SEEDS,'combinations':CODES,'primary_contrasts_complete_minus':['101','011','110','001'],'extra_rows_for_table_completeness':['010','100'],'metrics':METRICS,'AP_definition':'sklearn average_precision_score (non-interpolated AP)','Brier_definition':'mean squared probability error','point_statistic':'mean of five separately scored seeds; no probability ensemble','bootstrap':'reuse original patient-cluster counts and five-seed-mean metric cache','bootstrap_replicates':2000,'bootstrap_rng':'numpy.random.default_rng(20260908)','cluster':'subject_id; all admissions retained with patient multiplicity','seed_resampling':False,'ci':'percentile [0.025, 0.975], numpy quantile method linear','inferential_status':'new descriptive paired contrasts, unadjusted; no p-values or new confirmatory testing','primary_direction':'complete input minus available input','favourable_direction':{'AUPRC':'positive favours complete input','Brier':'negative favours complete input'},'training':False,'inference':False,'model_selection':False,'threshold_selection':False,'new_bootstrap_sampling':False,'cache_verification':'all 2000 draws recomputed from raw frozen logits; independent sklearn check at five fixed replicates','sklearn_check_replicates_zero_based':CHECK_REPS,'source_imports_executed':False}
 outjson('analysis_config.json',config)
 required=['DATA_LOCK.json','MODEL_LOCK.json','INFERENCE_COMPLETE.json','RESULTS_COMPLETE.json','data/cohort.parquet','prediction_index.csv','statistics_report.py','common.py','results/patient_bootstrap.npz','results/metrics_each_seed.csv','results/metrics_mean_and_patient_ci.csv','results/paired_differences.csv']
 required += [f'predictions/{seed}/proposed/logits.npz'for seed in SEEDS]
 required += [f'results/bootstrap_cache/proposed__combination_{code}.npz'for code in CODES]
 paths=[SOURCE/name for name in required]+[SOURCE.parent/'mainline_retrain_v2/src/u14/statistics.py',SOURCE.parent/'mainline_retrain_v2/src/evaluator.py']
 hashes={str(p):digest(p)for p in paths}
 data_lock=readjson(SOURCE/'DATA_LOCK.json');model_lock=readjson(SOURCE/'MODEL_LOCK.json');infer=readjson(SOURCE/'INFERENCE_COMPLETE.json');complete=readjson(SOURCE/'RESULTS_COMPLETE.json')
 assert hashes[str(SOURCE/'data/cohort.parquet')]==data_lock['data_files']['data/cohort.parquet']
 assert digest(SOURCE/'DATA_LOCK.json')==model_lock['data_lock_sha256']==complete['data_lock_sha256']
 assert digest(SOURCE/'MODEL_LOCK.json')==infer['model_lock_sha256']==complete['model_lock_sha256']
 assert digest(SOURCE/'statistics_report.py')==complete['statistics_code_sha256']
 for seed in SEEDS:
  key=f'predictions\\{seed}\\proposed\\logits.npz';assert digest(SOURCE/key)==infer['prediction_files'][key]
 for key in ['results\\patient_bootstrap.npz','results\\metrics_each_seed.csv','results\\metrics_mean_and_patient_ci.csv','results\\paired_differences.csv']:
  assert digest(SOURCE/key)==complete['outputs'][key]
 c=pd.read_parquet(SOURCE/'data/cohort.parquet');y=c.hospital_expire_flag.to_numpy(dtype='int64')
 assert len(c)==3503 and c.subject_id.nunique()==3295 and c.hadm_id.nunique()==3503 and y.sum()==207
 assert c.sample_id_hash.nunique()==3503
 z=np.load(SOURCE/'results/patient_bootstrap.npz',allow_pickle=False)
 patients,inverse=np.unique(c.subject_id.to_numpy(),return_inverse=True)
 assert np.array_equal(patients,z['patient_ids']) and np.array_equal(inverse,z['admission_patient_index'])
 counts=z['patient_counts'];assert counts.shape==(2000,3295) and np.all(counts.sum(1)==3295)
 rng=np.random.default_rng(20260908);rejected=0;row=0
 pos=np.bincount(inverse,weights=y,minlength=len(patients));neg=np.bincount(inverse,weights=1-y,minlength=len(patients))
 while row<2000:
  draw=np.bincount(rng.integers(0,len(patients),size=len(patients)),minlength=len(patients))
  if draw@pos<=0 or draw@neg<=0:rejected+=1;continue
  assert np.array_equal(draw,counts[row]),row
  row+=1
 assert rejected==complete['bootstrap_single_class_rejected']==0
 index=pd.read_csv(SOURCE/'prediction_index.csv');g=index[(index.method=='proposed')&index.condition.str.startswith('combination_')]
 assert len(g)==35 and sorted(g.seed.unique())==SEEDS
 oldper=pd.read_csv(SOURCE/'results/metrics_each_seed.csv');oldsummary=pd.read_csv(SOURCE/'results/metrics_mean_and_patient_ci.csv')
 scores=np.zeros((5,7,2));probs=np.zeros((5,7,3503));rows=[];maxpoint=0.
 for si,seed in enumerate(SEEDS):
  f=np.load(SOURCE/f'predictions/{seed}/proposed/logits.npz',allow_pickle=False)
  for ci,code in enumerate(CODES):
   condition='combination_'+code
   task=g[(g.seed==seed)&(g.condition==condition)];assert len(task)==1
   assert Path(task.iloc[0]['file']).as_posix()==f'predictions/{seed}/proposed/logits.npz'
   logits=f[condition].astype('float64');assert logits.shape==(3503,)and np.isfinite(logits).all()
   p=expit(logits);probs[si,ci]=p
   a=average_precision_score(y,p);b=brier_score_loss(y,p);scores[si,ci]=[a,b]
   prev=oldper[(oldper.method=='proposed')&(oldper.condition==condition)&(oldper.seed==seed)].iloc[0]
   maxpoint=max(maxpoint,abs(a-prev.AUPRC),abs(b-prev.Brier));assert maxpoint<1e-12
   rows.append({'seed':seed,'available_inputs':LABELS[code],'combination':code,'admissions':3503,'patients':3295,'deaths':207,'AUPRC':a,'Brier':b,'complete_minus_available_AUPRC':None,'complete_minus_available_Brier':None})
 for si in range(5):
  for ci in range(7):
   for mi,m in enumerate(METRICS):rows[si*7+ci]['complete_minus_available_'+m]=scores[si,6,mi]-scores[si,ci,mi]
 pd.DataFrame(rows).to_csv(OUT/'per_seed_metrics_and_contrasts.csv',index=False)
 means=scores.mean(0);boot=np.zeros((2000,7,2));recalculated=np.zeros_like(boot);max_sklearn=0.
 for ci,code in enumerate(CODES):
  cached=np.load(SOURCE/f'results/bootstrap_cache/proposed__combination_{code}.npz',allow_pickle=False)
  assert str(cached['model_lock_sha256'].item())==digest(SOURCE/'MODEL_LOCK.json')
  boot[:,ci,:]=cached['bootstrap'][:,IX]
  for si in range(5):
   for start in range(0,2000,64):
    w=counts[start:start+64,inverse].astype(float)
    recalculated[start:start+64,ci,:]+=weighted_ap_brier(y,probs[si,ci],w)/5
  for rep in CHECK_REPS:
   w=counts[rep,inverse]
   values=np.array([[average_precision_score(y,probs[si,ci],sample_weight=w),brier_score_loss(y,probs[si,ci],sample_weight=w)]for si in range(5)]).mean(0)
   max_sklearn=max(max_sklearn,float(np.max(abs(values-boot[rep,ci,:]))))
  print('Verified combination',code,flush=True)
 maxcache=float(np.max(abs(recalculated-boot)));assert maxcache<1e-12 and max_sklearn<1e-12
 summary=[];maxsummary=0.
 for ci,code in enumerate(CODES):
  for mi,m in enumerate(METRICS):
   lo,hi=np.quantile(boot[:,ci,mi],[.025,.975],method='linear')
   prior=oldsummary[(oldsummary.method=='proposed')&(oldsummary.condition=='combination_'+code)&(oldsummary.metric==m)].iloc[0]
   err=max(abs(means[ci,mi]-prior.mean_5_seeds),abs(lo-prior.ci_low),abs(hi-prior.ci_high));maxsummary=max(maxsummary,err);assert err<1e-12
   summary.append({'combination':code,'available_inputs':LABELS[code],'metric':m,'mean':means[ci,mi],'seed_sample_SD':scores[:,ci,mi].std(ddof=1),'ci_low':lo,'ci_high':hi})
 pd.DataFrame(summary).to_csv(OUT/'absolute_model_metrics.csv',index=False)
 # Original Table 3 point estimates and absolute AUPRC intervals must remain unchanged.
 paper_rows=readjson(OUT/'original_table3_reference.json')['rows']
 for ci,code in enumerate(CODES):
  r=paper_rows[ci+1];assert r[0]==LABELS[code]
  lo,hi=np.quantile(boot[:,ci,0],[.025,.975]);assert r[1]==f'{means[ci,0]:.4f} [{lo:.4f}, {hi:.4f}]'
  assert r[3]==f'{means[ci,1]:.4f}'
 contrasts=[];delta_draws=boot[:,6:7,:]-boot[:,:6,:]
 for ci,code in enumerate(CODES[:-1]):
  for sign,direction in [(1,'complete_minus_available'),(-1,'available_minus_complete')]:
   for mi,m in enumerate(METRICS):
    diff=sign*(means[6,mi]-means[ci,mi]);draws=sign*delta_draws[:,ci,mi];lo,hi=np.quantile(draws,[.025,.975],method='linear')
    contrasts.append({'available_inputs':LABELS[code],'combination':code,'direction':direction,'metric':m,'estimate':diff,'ci_low':lo,'ci_high':hi,'bootstrap_replicates':2000,'admissions':3503,'patients':3295,'deaths':207,'fits':5,'descriptive_unadjusted':True,'interval_contains_zero':bool(lo<=0<=hi)})
 pd.DataFrame(contrasts).to_csv(OUT/'paired_contrasts_both_directions.csv',index=False)
 main=[v for v in contrasts if v['direction']=='complete_minus_available'];pd.DataFrame(main).to_csv(OUT/'paired_contrasts_complete_minus_available.csv',index=False)
 np.savez_compressed(OUT/'paired_bootstrap_values.npz',combinations=np.array(CODES[:-1]),metrics=np.array(METRICS),complete_minus_available=delta_draws)
 # Rehash every read source: source experiment content must not change.
 assert all(digest(Path(p))==h for p,h in hashes.items())
 outjson('source_manifest.json',{'source_files_sha256':hashes,'analysis_script_sha256':digest(Path(__file__)),'software':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__},'sources_unchanged_after_analysis':True})
 checks={'status':'PASS','admissions':3503,'patients':3295,'deaths':207,'seed_count':5,'raw_seed_combination_tasks_recomputed':35,'bootstrap_replicates':2000,'all_cached_bootstrap_metrics_recomputed':2000*7*2,'independent_sklearn_bootstrap_checks':len(CHECK_REPS)*7*5*2,'bootstrap_counts_reproduced_exactly':True,'rejected_one_class_draws':rejected,'max_raw_point_error':float(maxpoint),'max_cache_recompute_error':maxcache,'max_sklearn_bootstrap_error':max_sklearn,'max_original_absolute_summary_error':float(maxsummary),'original_table3_absolute_cells_unchanged':True,'all_predictions_and_cohort_match_original_manifest':True,'new_contrasts':6,'metrics_per_contrast':2,'both_directions_saved':True,'new_training_runs':0,'new_inference_runs':0,'source_files_unchanged':True,'no_patient_rows_exported':True,'elapsed_seconds':time.perf_counter()-started}
 outjson('verification_summary.json',checks)
 outjson('results_for_report.json',{'config':config,'checks':checks,'absolute_metrics':summary,'complete_minus_available':main})
 print(pd.DataFrame(main)[['available_inputs','metric','estimate','ci_low','ci_high']].to_string(index=False),flush=True)
 print(json.dumps(checks,indent=2),flush=True)

if __name__=='__main__':
 with threadpool_limits(limits=1):main()
