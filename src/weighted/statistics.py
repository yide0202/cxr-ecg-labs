"""S05 3503-cohort paired statistics, original U14 estimator and shared 2000 draws."""
import json,time
from pathlib import Path
import model_bridge as b
from weighted_w2_common import BASE,save_json
from infer import OUT,SUP,PLAN,gate
from frozen_statistics import ns
import numpy as np,pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
METRICS=('AUROC','AUPRC','F1','Sensitivity','Specificity','Brier','ECE','loss')
METHODS=('w0','w1','w2','proposed','proposed_no_consistency')
CONTRASTS=(('w1','w0'),('w2','w1'),('proposed','w2'),('proposed_no_consistency','w2'),('w1','proposed'),('w2','proposed'),('w2','proposed_no_consistency'))

def main():
 gate();started=time.monotonic();done=b.read(OUT/'INFERENCE_COMPLETE.json');b.check(done['status']=='COMPLETE' and done['W2_frozen_lock_sha256']==b.sha(BASE/'W2_ALL5_FROZEN.json'),'Inference freeze mismatch')
 for r in done['files']:b.check(b.sha(r['path'])==r['sha256'],'Prediction changed')
 c=pd.read_parquet(done['cohort_path']);b.check(b.sha(done['cohort_path'])==done['cohort_sha256'],'Cohort changed')
 y=c.hospital_expire_flag.to_numpy(dtype=int);pid=c.subject_id.to_numpy();out=OUT/'statistics';out.mkdir(parents=True,exist_ok=True)
 pids,inverse,counts,weights,rejected=ns['patient_cluster_counts'](y,pid,replicates=2000,seed=20260908)
 old_boot=SUP/'results/patient_bootstrap.npz'
 with np.load(old_boot,allow_pickle=False) as z:
  b.check(np.array_equal(z['patient_ids'],pids) and np.array_equal(z['admission_patient_index'],inverse) and np.array_equal(z['patient_counts'],counts),'Shared original patient bootstrap differs')
 np.savez_compressed(out/'shared_patient_bootstrap.npz',patient_ids=pids,admission_patient_index=inverse,patient_counts=counts,hadm_id=c.hadm_id.to_numpy(),seed=20260908)
 paths={(r['model_id'],r['seed']):r for r in done['files']};points={};boots={};per_seed=[];distributions=[];bins=[];cache_provenance=[]
 for method in METHODS:
  tables={}
  for seed in b.SEEDS:
   tab=pd.read_parquet(paths[(method,seed)]['path']);b.check(len(tab)==3503*7,'Coverage differs');tables[seed]=tab
  for code in b.COMBINATIONS:
   point=[];boot=np.zeros((2000,8),float);cache=None
   old_name={'w0':'zerofill_weighted','proposed':'proposed','proposed_no_consistency':'proposed_no_consistency'}.get(method)
   if old_name:
    path=SUP/f'results/bootstrap_cache/{old_name}__combination_{code}.npz'
    if path.is_file():
     with np.load(path,allow_pickle=False) as z:
      b.check(str(z['model_lock_sha256'].item())==b.sha(SUP/'MODEL_LOCK.json'),'Old bootstrap cache model binding differs');boot=np.array(z['bootstrap'],copy=True)
     b.check(boot.shape==(2000,8),'Old bootstrap dimension mismatch');cache=path
   for seed in b.SEEDS:
    tab=tables[seed];f=tab[tab.modality_mask.eq(code)].set_index('sample_id_hash').loc[c.sample_id_hash]
    b.check(np.array_equal(f.hadm_id,c.hadm_id) and np.array_equal(f.subject_id,c.subject_id) and np.array_equal(f.label,y),'Pairing/label mismatch')
    p=f.probability.to_numpy(float);z=f.logit.to_numpy(float);r=ns['weighted_metrics'](y,p,np.ones(len(y)),logits=z)[0];point.append(r)
    per_seed.append({'model_id':method,'condition':code,'seed':seed,**dict(zip(METRICS,r)),'admissions':3503,'patients':3295,'deaths':207})
    if cache is None:
     for start in range(0,2000,128):boot[start:start+128]+=ns['weighted_metrics'](y,p,weights[start:start+128],logits=z)/5
    distributions.append({'model_id':method,'condition':code,'seed':seed,'without_CXR':code[0]=='0','n':len(y),'prevalence':float(y.mean()),'mean_probability':float(p.mean()),'probability_sd':float(p.std(ddof=1)),'min':float(p.min()),'q01':float(np.quantile(p,.01)),'q05':float(np.quantile(p,.05)),'q25':float(np.quantile(p,.25)),'median':float(np.median(p)),'q75':float(np.quantile(p,.75)),'q95':float(np.quantile(p,.95)),'q99':float(np.quantile(p,.99)),'max':float(p.max()),'fraction_probability_lt_0p01':float(np.mean(p<.01)),'fraction_probability_gt_0p99':float(np.mean(p>.99)),'fraction_probability_ge_0p5':float(np.mean(p>=.5)),'AUPRC':r[1],'AUROC':r[0],'Brier':r[5]})
    bi=np.minimum((p*15).astype(int),14)
    for j in range(15):
     flag=bi==j;bins.append({'model_id':method,'condition':code,'seed':seed,'bin':j,'lower':j/15,'upper':(j+1)/15,'n':int(flag.sum()),'deaths':int(y[flag].sum()),'mean_probability':float(p[flag].mean()) if flag.any() else None,'observed_mortality':float(y[flag].mean()) if flag.any() else None})
   points[(method,code)]=np.asarray(point);boots[(method,code)]=boot
   if cache:cache_provenance.append({'model_id':method,'code':code,'source':str(cache),'sha256':b.sha(cache),'original_draws_verified_identical':True})
   np.savez_compressed(out/f'bootstrap_{method}_{code}.npz',mean5_bootstrap=boot,points_per_seed=np.asarray(point),metrics=np.asarray(METRICS),seeds=np.asarray(b.SEEDS))
   print(json.dumps({'S05_statistics':method,'condition':code}),flush=True)
  for view,codes in [('macro6_missing',b.COMBINATIONS[:-1]),('macro7',b.COMBINATIONS)]:
   points[(method,view)]=np.mean([points[(method,c)] for c in codes],axis=0);boots[(method,view)]=np.mean([boots[(method,c)] for c in codes],axis=0)
   for i,seed in enumerate(b.SEEDS):per_seed.append({'model_id':method,'condition':view,'seed':seed,**dict(zip(METRICS,points[(method,view)][i])),'admissions':3503,'patients':3295,'deaths':207})
 summary=[];paired=[]
 for (method,code),point in points.items():
  ci=np.quantile(boots[(method,code)],[.025,.975],axis=0)
  for j,key in enumerate(METRICS):summary.append({'model_id':method,'condition':code,'metric':key,'mean_5_seeds':float(point[:,j].mean()),'sample_SD':float(point[:,j].std(ddof=1)),'ci95_low':float(ci[0,j]),'ci95_high':float(ci[1,j]),'bootstrap_replicates':2000})
 for a,c in CONTRASTS:
  for code in (*b.COMBINATIONS,'macro6_missing','macro7'):
   d=points[(a,code)]-points[(c,code)];bd=boots[(a,code)]-boots[(c,code)];ci=np.quantile(bd,[.025,.975],axis=0)
   for j,key in enumerate(METRICS):paired.append({'contrast':a+' minus '+c,'condition':code,'metric':key,'mean_difference':float(d[:,j].mean()),'sample_SD_seed_difference':float(d[:,j].std(ddof=1)),'ci95_low':float(ci[0,j]),'ci95_high':float(ci[1,j]),'bootstrap_replicates':2000})
 pd.DataFrame(per_seed).to_csv(out/'metrics_each_seed.csv',index=False);pd.DataFrame(summary).to_csv(out/'metrics_mean_sd_patient_ci.csv',index=False);pd.DataFrame(paired).to_csv(out/'paired_differences.csv',index=False)
 dist=pd.DataFrame(distributions);dist.to_csv(out/'probability_distribution_each_seed.csv',index=False);dist[dist.without_CXR].to_csv(out/'no_CXR_probability_distribution_each_seed.csv',index=False);pd.DataFrame(bins).to_csv(out/'risk_bins_15_each_seed.csv',index=False)
 save_json(out/'reused_bootstrap_cache_provenance.json',cache_provenance)
 save_json(out/'STATISTICS_COMPLETE.json',{'status':'COMPLETE','new_model_fits':5,'models':list(METHODS),'seeds':list(b.SEEDS),'combinations':list(b.COMBINATIONS),'admissions':3503,'patients':3295,'deaths':207,'bootstrap_replicates':2000,'bootstrap_seed':20260908,'single_class_rejected':rejected,'shared_draws_exactly_match_original':True,'original_patient_draws_sha256':b.sha(old_boot),'seed_aggregation':'compute each seed metric then mean5 and sampleSD; no probability ensemble','macro_aggregation':'equal metric mean across combinations; not mixed population metric','paired_differences':'explicit first method minus second method; shared cases/seeds/patient resamples','no_new_Holm_tests':True,'test251_read':False,'W2_frozen_lock_sha256':b.sha(BASE/'W2_ALL5_FROZEN.json'),'elapsed_seconds':time.monotonic()-started,'files':[{ 'path':str(p),'sha256':b.sha(p)} for p in out.iterdir() if p.is_file()]},exclusive=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()