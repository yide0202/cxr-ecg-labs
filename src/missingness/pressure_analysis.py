"""S05 fixed-allocation pressure statistics; held-out values load only after gates.
No training, mask generation, calibration, selection, or original writes.
"""
from pathlib import Path
import argparse,json,hashlib,os,sys,time
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parents[1];TOP=D.parents[1]
for key,sub in [('MPLCONFIGDIR','mpl'),('TEMP','tmp'),('TMP','tmp'),('XDG_CACHE_HOME','cache')]:
 p=D/'runtime'/sub;p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
import numpy as np,pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(TOP/'code'))
from frozen_statistics import sha,metrics as original_metrics
SEEDS=list(range(20260904,20260909));MASK_SEEDS=[20260904]+list(range(1001,1011));RATES=[.1,.3,.5,.7,.9]
CODES=['001','010','100','011','101','110','111'];METRICS=['AUPRC','AUROC','Brier']
MODELS=['proposed','combination_specific','drfuse_restored','w1','w2','flex_restored']
LABELS={'proposed':'Our model','combination_specific':'Separate models','drfuse_restored':'DrFuse (restored)','w1':'Weighted available-slot','w2':'Weighted missing-trained','flex_restored':'Flex-MoE (restored)'}
def require(b,s):
 if not b:raise RuntimeError(s)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def guard():
 def hook(event,args):
  if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
   raw=os.fsdecode(args[0]);p=Path(raw).resolve();mode=args[1] or '';flags=args[2] or 0
   if raw.lower() in ('nul',r'\\.\nul'):return
   writing=any(c in str(mode) for c in 'wax+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
   if writing:require(p.is_relative_to(D),'Write outside pressure directory '+str(p))
   elif any(t.lower()=='test' for t in p.parts) or 'internal251' in str(p).lower():raise PermissionError('Internal251 blocked')
 sys.addaudithook(hook)
def metric3(y,p,w):
 """Exact original U14 AP/AUC/Brier algebra, omitting five unused metrics."""
 y=np.asarray(y,float);p=np.asarray(p,float);w=np.atleast_2d(w).astype(float)
 require(y.shape==p.shape and w.shape[1]==len(y) and len(y)>0,'metric shape')
 require(np.isin(y,[0,1]).all() and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid probabilities')
 require(np.isfinite(w).all() and (w>=0).all(),'Invalid weights')
 total=w.sum(1);pos=w@y;neg=total-pos;ok=(pos>0)&(neg>0);out=np.full((len(w),3),np.nan)
 ne=total>0;out[ne,2]=w[ne]@((p-y)**2)/total[ne]
 if ok.any():
  order=np.argsort(-p,kind='stable');last=np.r_[np.flatnonzero(np.diff(p[order])),len(y)-1]
  sw=w[ok][:,order];tp=np.cumsum(sw*y[order],1)[:,last];fp=np.cumsum(sw*(1-y[order]),1)[:,last]
  gp=np.diff(tp,axis=1,prepend=0.);gn=np.diff(fp,axis=1,prepend=0.)
  precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)!=0)
  out[ok,0]=np.sum(precision*gp,1)/pos[ok]
  out[ok,1]=np.sum(gn*(tp-gp/2),1)/(pos[ok]*neg[ok])
 return out

def selftest():
 from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
 rng=np.random.default_rng(84692);maxerr=0.;cases=0
 for n in [11,31,100]:
  y=np.r_[0,1,rng.integers(2,size=n-2)];p=expit(np.round(rng.normal(size=n),1));w=rng.integers(0,4,size=(20,n));w[:,0]=w[:,1]=1
  got=metric3(y,p,w);ref=original_metrics(y,p,w)
  check=np.array([[average_precision_score(y,p,sample_weight=a),roc_auc_score(y,p,sample_weight=a),brier_score_loss(y,p,sample_weight=a)] for a in w])
  maxerr=max(maxerr,float(np.max(abs(got-ref))),float(np.max(abs(got-check))));cases+=len(w)
 require(maxerr<1e-12,'Accelerated metrics mismatch')
 z=metric3(np.array([0,0]),np.array([.1,.2]),np.ones(2));require(np.isnan(z[0,:2]).all() and abs(z[0,2]-.025)<1e-14,'Singleclass handling')
 z=metric3(np.array([0,1]),np.array([0.,1.]),np.ones(2));require(np.array_equal(z,np.array([[1.,1.,0.]])),'Endpoint formula')
 dump(D/'runtime/SYNTHETIC_PREFLIGHT.json',{'status':'PASS','clinical_data_read':False,'cases':cases,'max_error':maxerr,'tie_and_zero_weight_tests':True,'metric_order':METRICS})
 print('SYNTHETIC_PASS',maxerr,flush=True)

def gates(plan):
 s07=TOP/'s07/S07_COMPLETE.json';w2=TOP/'s05/W2_ALL5_FROZEN.json';inf=TOP/'s05/evaluation/INFERENCE_COMPLETE.json'
 for p in [s07,w2,inf]:require(p.is_file(),'Waiting for mandatory execution gate '+str(p))
 a,b,c=read(s07),read(w2),read(inf)
 require(a.get('status') in ['COMPLETE','PASS','PASS_COMPLETE'],'S07 not complete')
 require(b.get('status') in ['COMPLETE','FROZEN','PASS','PASS_COMPLETE'],'W2 not frozen')
 require(c.get('status') in ['COMPLETE','PASS','PASS_COMPLETE'],'W1/W2 inference not complete')
 require(sha(w2)==w2.with_suffix('.sha256').read_text().split()[0],'W2 final lock checksum')
 require(sorted(r['seed'] for r in b['runs'])==SEEDS and all(r['status']=='COMPLETE' for r in b['runs']),'Five W2 fits incomplete')
 for r in b['runs']:require(sha(r['checkpoint'])==r['best_checkpoint_sha256'],'W2 frozen checkpoint changed')
 require(c['W2_frozen_lock_sha256']==sha(w2),'Inference uses other W2 lock')
 return {'s07':sha(s07),'w2':sha(w2),'inference':sha(inf)},c

def verify_sources(plan):
 for r in plan['immutable_sources']:
  require(sha(r['path'])==r['sha256'],'Frozen source changed '+r['path'])
 for r in plan['masks']:
  require(sha(D/r['local'])==r['sha256'],'Frozen mask changed '+r['local'])
 for rel,h in plan['code_sha256'].items():require(sha(D/rel)==h,'Pressure code changed '+rel)
 require(sha(TOP/'code/frozen_statistics.py')==plan['statistic_wrapper_sha256'],'Original wrapper changed')

def loads(plan,inf):
 cohort=pd.read_parquet(plan['cohort']);require(len(cohort)==3503 and cohort.subject_id.nunique()==3295 and cohort.hadm_id.is_unique,'Cohort identity')
 y=cohort.hospital_expire_flag.to_numpy(np.int64);require(y.sum()==207 and set(y)=={0,1},'Outcome identity')
 keys=cohort.sample_id_hash.astype(str).to_numpy();arrays={};assign=[];composition=[]
 for rec in plan['masks']:
  with np.load(D/rec['local'],allow_pickle=False) as z:
   require(np.array_equal(z['sample_id_hash'].astype(str),keys),'Mask row identity')
   old=None
   for rate in RATES:
    mask=z[f'rate_{rate:.1f}'];require(mask.shape==(3503,3) and np.isin(mask,[0,1]).all() and mask.any(1).all(),'Invalid mask')
    codes=np.array([''.join(str(int(t)) for t in row) for row in mask]);changed=codes!='111'
    require(int(changed.sum())==int(np.floor(3503*rate+.5)),'Affected count')
    if old is not None:require(np.array_equal(codes[old!='111'],old[old!='111']),'Nested allocation changed')
    old=codes;arrays[rec['mask_seed'],rate]=np.array([CODES.index(c) for c in codes],dtype=np.int8)
    x=cohort[['subject_id','hadm_id','sample_id_hash']].copy();x['label']=y;x['mask_seed']=rec['mask_seed'];x['rate']=rate;x['mask']=codes;x['allocation_file_sha256']=rec['sha256'];assign.append(x)
    for code in CODES:
     s=codes==code;composition.append(dict(mask_seed=rec['mask_seed'],rate=rate,mask=code,admissions=int(s.sum()),patients=int(cohort.loc[s,'subject_id'].nunique()),deaths=int(y[s].sum()),affected_admissions=int(changed.sum()),fraction=float(s.mean())))
 with np.load(plan['patient_bootstrap'],allow_pickle=False) as z:
  patient_ids=z['patient_ids'];inverse=z['admission_patient_index'];pc=z['patient_counts']
  require(pc.shape==(2000,3295) and np.array_equal(patient_ids[inverse],cohort.subject_id.to_numpy()),'Patient bootstrap identity')
  require((pc.sum(1)==3295).all(),'Patient bootstrap multiplicities');weights=pc[:,inverse]
 require(((weights@y)>0).all() and ((weights@(1-y))>0).all(),'Singleclass original draw')
 mats={};bindings=[]
 for model in MODELS:
  for seed in SEEDS:
   source=next((r for r in plan['predictions'] if r['model']==model and r['seed']==seed),None)
   if source is None:
    path=TOP/f's05/evaluation/predictions/{model}/{seed}.parquet';manifest=path.with_suffix('.json')
    require(manifest.exists(),'Missing W1/W2 perfile manifest');meta=read(manifest)
    digest=meta.get('prediction_sha256') or meta.get('file_sha256');require(digest and sha(path)==digest,'New prediction hash')
    records=[r for r in inf['files'] if Path(r['path']).resolve()==path.resolve()]
    require(len(records)==1 and records[0]['sha256']==digest,'Prediction absent from frozen inference receipt')
   else:path=Path(source['path']);meta=read(source['manifest']);digest=source['sha256'];require(sha(path)==digest,'Existing prediction changed')
   if path.suffix=='.npz':
    with np.load(path,allow_pickle=False) as z:
     zmat=np.stack([np.asarray(z['combination_'+c],float) for c in CODES])
     for rate in RATES:
      mixed=zmat[arrays[20260904,rate],np.arange(len(y))]
      require(np.array_equal(mixed,np.asarray(z[f'rate_{rate:.1f}'],float)),'Original pressure gather mismatch '+model)
    pmat=expit(zmat)
   else:
    f=pd.read_parquet(path);mc='mask' if 'mask' in f else 'modality_mask';f[mc]=f[mc].astype(str).str.zfill(3)
    require(len(f)==3503*7 and set(f[mc])==set(CODES),'Seven-combination rows')
    pp=[]
    for code in CODES:
     g=f[f[mc]==code];require(g.hadm_id.is_unique and set(g.hadm_id)==set(cohort.hadm_id),'Prediction ID mapping')
     g=g.set_index('hadm_id').loc[cohort.hadm_id]
     require(np.array_equal(g.subject_id,cohort.subject_id) and np.array_equal(g.label,y) and np.array_equal(g.sample_id_hash.astype(str),keys),'Patient/label/hash mismatch')
     require(g.seed.eq(seed).all(),'Prediction seed mismatch')
     require(np.allclose(expit(g.logit.to_numpy(float)),g.probability.to_numpy(float),rtol=0,atol=2e-14),'Logit probability mismatch')
     pp.append(g.probability.to_numpy(float))
    pmat=np.stack(pp)
   require(pmat.shape==(7,3503) and np.isfinite(pmat).all() and ((pmat>=0)&(pmat<=1)).all(),'Invalid probability matrix')
   mats[model,seed]=pmat;bindings.append(dict(model=model,seed=seed,path=str(path),prediction_sha256=digest,manifest_sha256=sha(manifest if source is None else source['manifest'])))
 pd.concat(assign,ignore_index=True).to_parquet(D/'results/allocations_with_case_index.parquet',index=False)
 pd.DataFrame(composition).to_csv(D/'results/mask_composition.csv',index=False,encoding='utf-8-sig')
 dump(D/'results/PREDICTION_BINDINGS.json',bindings)
 return cohort,y,arrays,weights,mats

def plots(summary,variability):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
 colors=plt.get_cmap('tab10').colors
 for mode in ['new_masks','original_fixed_mask']:
  fig,axs=plt.subplots(1,3,figsize=(13,3.8))
  for mi,m in enumerate(METRICS):
   ax=axs[mi]
   for i,model in enumerate(MODELS):
    if mode=='new_masks':
     p=variability[(variability.model==model)&(variability.metric==m)].sort_values('rate');mean=p.mask_mean.to_numpy();low=p.mask_min.to_numpy();high=p.mask_max.to_numpy()
    else:
     p=summary[(summary.model==model)&(summary.metric==m)&(summary.mask_seed==20260904)].sort_values('rate');mean=p['mean'].to_numpy();low=p.ci95_low.to_numpy();high=p.ci95_high.to_numpy()
    x=p.rate.to_numpy()*100;ax.plot(x,mean,'o-',lw=1.2,ms=3,color=colors[i],label=LABELS[model]);ax.fill_between(x,low,high,color=colors[i],alpha=.10)
   ax.set(xlabel='Admissions with missing modalities (%)',ylabel=m,xticks=[10,30,50,70,90]);ax.grid(alpha=.2)
  fig.suptitle('Ten saved allocations: mean and observed min-max (not CI)' if mode=='new_masks' else 'Original saved allocation: patient-cluster 95% CI',fontsize=11)
  handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.01),frameon=False)
  fig.tight_layout(rect=[0,.13,1,.95]);fig.savefig(D/f'figures/pressure_{mode}.png');fig.savefig(D/f'figures/pressure_{mode}.pdf');plt.close(fig)

def run():
 guard();plan=read(D/'PRESSURE_PLAN_LOCK_v3.json');require(not (D/'PRESSURE_COMPLETE.json').exists(),'Completed result retained')
 gatehash,inf=gates(plan);verify_sources(plan)
 for p in ['results','statistics','predictions','figures']: (D/p).mkdir(exist_ok=True)
 dump(D/'runtime/RUN_START.json',dict(status='STARTED',gate_hashes=gatehash,plan_sha256=sha(D/'PRESSURE_PLAN_LOCK_v3.json'),training_runs=0))
 c,y,alloc,w,mats=loads(plan,inf);n=len(y);pointrows=[];sumrows=[];allboot={};starttime=time.perf_counter();maxeq=0.
 ones=np.ones((1,n));tasks=[(ms,r) for ms in MASK_SEEDS for r in RATES]
 for model in MODELS:
  points=np.empty((55,5,3));boots=np.empty((55,5,2000,3))
  for si,seed in enumerate(SEEDS):
   preds=[]
   for ti,(ms,rate) in enumerate(tasks):
    p=mats[model,seed][alloc[ms,rate],np.arange(n)]
    points[ti,si]=metric3(y,p,ones)[0]
    for st in range(0,2000,128):boots[ti,si,st:st+128]=metric3(y,p,w[st:st+128])
    if ti==0:
     from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
     ref=np.array([[average_precision_score(y,p,sample_weight=ww),roc_auc_score(y,p,sample_weight=ww),brier_score_loss(y,p,sample_weight=ww)] for ww in w[:4]])
     maxeq=max(maxeq,float(np.max(abs(ref-boots[ti,si,:4]))));require(maxeq<1e-12,'Clinical formula equivalence failure')
    x=c[['subject_id','hadm_id','sample_id_hash']].copy();x['label']=y;x['model']=model;x['model_seed']=seed;x['mask_seed']=ms;x['rate']=rate;x['mask']=np.array(CODES)[alloc[ms,rate]];x['probability']=p;preds.append(x)
    for mi,m in enumerate(METRICS):pointrows.append(dict(model=model,mask_seed=ms,rate=rate,seed=seed,metric=m,value=points[ti,si,mi]))
   pd.concat(preds,ignore_index=True).to_parquet(D/f'predictions/{model}_{seed}.parquet',index=False)
   print(json.dumps(dict(stage='seed_complete',model=model,seed=seed,tasks=55,elapsed_seconds=time.perf_counter()-starttime)),flush=True)
  for ti,(ms,rate) in enumerate(tasks):
   meanboot=boots[ti].mean(0)
   for mi,m in enumerate(METRICS):
    low,high=np.quantile(meanboot[:,mi],[.025,.975]);sumrows.append(dict(model=model,mask_seed=ms,rate=rate,metric=m,mean=float(points[ti,:,mi].mean()),sd=float(points[ti,:,mi].std(ddof=1)),ci95_low=low,ci95_high=high,patient_draws=2000,ci_scope='patients conditional on this fixed allocation and five frozen models'))
  np.savez_compressed(D/f'statistics/{model}_bootstrap.npz',points=points,bootstrap=boots,model_seeds=SEEDS,mask_seeds=MASK_SEEDS,rates=RATES,metrics=METRICS)
  allboot[model]=(points,boots)
 summary=pd.DataFrame(sumrows)
 old=pd.read_csv(plan['original_reference'])
 max_original_error=0.
 for row in summary[(summary.model=='proposed')&(summary.mask_seed==20260904)].itertuples(index=False):
  ref=old[(old.rate==row.rate)&(old.metric==row.metric)]
  require(len(ref)==1,'Original Figure4 reference row')
  ref=ref.iloc[0];err=max(abs(row.mean-ref.mean_5_models),abs(row.ci95_low-ref.ci_low),abs(row.ci95_high-ref.ci_high));max_original_error=max(max_original_error,float(err))
 require(max_original_error<1e-12,'Original Figure4 point/CI not exactly reproduced')
 composition=pd.read_csv(D/'results/mask_composition.csv',dtype={'mask':str})
 cv=[]
 for (r,code),g in composition[composition.mask_seed!=20260904].groupby(['rate','mask']):
  original=composition[(composition.mask_seed==20260904)&(composition.rate==r)&(composition['mask']==code)].iloc[0]
  item=dict(rate=r,mask=code)
  for field in ['admissions','patients','deaths']:
   v=g[field];item.update({field+'_original':int(original[field]),field+'_mean':float(v.mean()),field+'_sd':float(v.std(ddof=1)),field+'_min':int(v.min()),field+'_max':int(v.max())})
  cv.append(item)
 pd.DataFrame(cv).to_csv(D/'statistics/mask_composition_variability.csv',index=False,encoding='utf-8-sig')
 summary.to_csv(D/'statistics/Table_A35_each_allocation.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(pointrows).to_csv(D/'statistics/Table_A35_each_model_seed.csv',index=False,encoding='utf-8-sig')
 variation=[]
 for (model,rate,m),g in summary[summary.mask_seed!=20260904].groupby(['model','rate','metric']):
  require(len(g)==10,'Ten allocations incomplete');v=g['mean'].to_numpy();old=summary[(summary.model==model)&(summary.rate==rate)&(summary.metric==m)&(summary.mask_seed==20260904)].iloc[0]
  variation.append(dict(model=model,rate=rate,metric=m,mask_mean=float(v.mean()),mask_sd=float(v.std(ddof=1)),mask_min=float(v.min()),mask_max=float(v.max()),original_mean=old['mean'],original_patient_ci_low=old.ci95_low,original_patient_ci_high=old.ci95_high,original_minus_ten_mean=float(old['mean']-v.mean()),original_above_count=int((old['mean']>v).sum()),range_is_not_CI=True))
 variability=pd.DataFrame(variation);variability.to_csv(D/'statistics/Table_A35_mask_variability.csv',index=False,encoding='utf-8-sig')
 paired=[]
 pp,pb=allboot['proposed']
 for model in MODELS[1:]:
  cp,cb=allboot[model]
  for ti,(ms,rate) in enumerate(tasks):
   delta=cp[ti]-pp[ti];dboot=(cb[ti]-pb[ti]).mean(0)
   for mi,m in enumerate(METRICS):
    lo,hi=np.quantile(dboot[:,mi],[.025,.975]);paired.append(dict(comparator=model,reference='proposed',direction='Comparator minus Our',mask_seed=ms,rate=rate,metric=m,difference=float(delta[:,mi].mean()),seed_sd=float(delta[:,mi].std(ddof=1)),ci95_low=lo,ci95_high=hi,patient_draws=2000))
 pd.DataFrame(paired).to_csv(D/'statistics/Table_A35_paired_differences.csv',index=False,encoding='utf-8-sig')
 plots(summary,variability);verify_sources(plan)
 outputs={str(p.relative_to(D)):sha(p) for folder in ['results','statistics','predictions','figures'] for p in (D/folder).rglob('*') if p.is_file()}
 dump(D/'PRESSURE_COMPLETE.json',dict(status='COMPLETE',models=MODELS,model_seeds=SEEDS,mask_seeds=MASK_SEEDS,rates=RATES,admissions=3503,patients=3295,deaths=207,metric_tasks=1650,prediction_rows=3503*1650,new_mask_generations=0,new_model_inference=0,training_runs=0,bootstrap_replicates=2000,bootstrap_source=plan['patient_bootstrap'],gate_hashes=gatehash,metric_algebra_max_error=maxeq,original_Figure4_max_error=max_original_error,internal251_access=False,elapsed_seconds=time.perf_counter()-starttime,plan_sha256=sha(D/'PRESSURE_PLAN_LOCK_v3.json'),outputs=outputs))
 print('PRESSURE_COMPLETE',flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--selftest',action='store_true');a.add_argument('--run',action='store_true');args=a.parse_args()
 with threadpool_limits(limits=1):
  if args.selftest:selftest()
  elif args.run:run()
  else:a.error('choose --selftest or --run')