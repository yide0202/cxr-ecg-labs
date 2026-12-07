"""S04-S02-S03 locked retrospective statistics; no training/calibration/test access."""
from pathlib import Path
import os,sys,json,hashlib,time
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parents[1]; TOP=D.parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(TOP/'code'))
from frozen_statistics import metrics,cluster_counts,summary_rows,METRICS,sha
R=2000; RNG_SEED=20260908;SEEDS=list(range(20260904,20260909));CODES=['001','010','100','011','101','110','111'];DEV_RISK=514/5416

def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,default=str,allow_nan=False)
def save(rows,name):
 pd.DataFrame(rows).to_csv(D/'statistics'/name,index=False,encoding='utf-8-sig')
def check(cond,msg):
 if not cond:raise AssertionError(msg)
def interval(v):
 v=np.asarray(v,float);ok=np.isfinite(v)
 q=np.quantile(v[ok],[.025,.975]) if ok.any() else [np.nan,np.nan]
 return dict(ci95_low=float(q[0]),ci95_high=float(q[1]),valid_draws=int(ok.sum()),total_draws=len(v))
def safe_div(a,b):
 return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=np.asarray(b)>0)
def strict_mean(v,axis=0):
 return np.where(np.isfinite(v).all(axis),np.mean(v,axis),np.nan)
def guards():
 def audit(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  raw=os.fsdecode(args[0]);p=Path(raw).resolve();mode=args[1] or '';flags=args[2] or 0
  if raw.lower() in ('nul','\\.\nul'):return
  write=any(t in str(mode) for t in 'wax+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
  if write and not p.is_relative_to(TOP):raise PermissionError('Write outside independent root: '+str(p))
  if not write and (any(x.lower()=='test' for x in p.parts) or 'internal251' in str(p).lower()):raise PermissionError('Internal test blocked: '+str(p))
 sys.addaudithook(audit)
def draws(c,name):
 y=c.label.to_numpy(np.int8);sid=c.subject_id.to_numpy()
 if len(c)==0:raise ValueError('No whole-cohort evaluation cases')
 if np.unique(y).size==2:
  subjects,inverse,pc,w,rejected=cluster_counts(y,sid,replicates=R,seed=RNG_SEED)
 else:
  subjects,inverse=np.unique(sid,return_inverse=True);rng=np.random.default_rng(RNG_SEED)
  pc=np.stack([np.bincount(rng.integers(len(subjects),size=len(subjects)),minlength=len(subjects)) for _ in range(R)]).astype(np.int32)
  w=pc[:,inverse];rejected=0
 np.savez_compressed(D/'statistics'/f'{name}_patient_draws.npz',patient_ids=subjects,row_patient_inverse=inverse,patient_counts=pc,admission_counts=w,hadm_id=c.hadm_id.to_numpy(),seed=RNG_SEED)
 return w,dict(name=name,patient_clusters=len(subjects),admissions=len(c),replicates=R,single_class_draws_rejected=int(rejected),whole_cohort_single_class=bool(np.unique(y).size<2))
def group_count(c):
 n=len(c);d=int(c.label.sum());return dict(admissions=n,patients=int(c.subject_id.nunique()),deaths=d,mortality=d/n if n else np.nan)
def load_predictions(c,receipt):
 pred={};hashes={}
 for seed in SEEDS:
  for tag,eligible in [('t24','eligible_t24'),('original','eligible_original')]:
   name=f'{seed}_{tag}.parquet';f=D/'predictions'/name
   check(name in receipt['files'],'Prediction missing from lock '+name);hashes[name]=sha(f);check(hashes[name]==receipt['files'][name],'Prediction hash changed '+name)
   x=pd.read_parquet(f);x['mask']=x['mask'].astype(str).str.zfill(3)
   expected=c[c[eligible]].copy()
   check(x.hadm_id.is_unique and set(x.hadm_id)==set(expected.hadm_id),'Prediction eligibility mismatch '+name)
   x=x.set_index('hadm_id').loc[expected.hadm_id].reset_index()
   for key in ['hadm_id','subject_id','sample_id_hash','label']:
    check(np.array_equal(x[key].to_numpy(),expected[key].to_numpy()),name+' '+key+' mismatch')
   check(x.seed.eq(seed).all() and x['mask'].tolist()==expected[f'mask_{tag}'].tolist(),'Seed/mask mismatch '+name)
   check(np.isfinite(x.probability).all() and x.probability.between(0,1).all(),'Invalid probability '+name)
   pred[seed,tag]=x.set_index('hadm_id')
 return pred,hashes

def group_metrics(c,w,pred,tag):
 points=[];summaries=[];counts=[];refs=[];arrays={};bootarrays={}
 for code in ['all_nonempty']+CODES+['000']:
  sel=c[f'mask_{tag}'].ne('000').to_numpy() if code=='all_nonempty' else c[f'mask_{tag}'].eq(code).to_numpy()
  g=c.loc[sel];wg=w[:,sel];co=group_count(g);y=g.label.to_numpy(float);counts.append(dict(anchor=tag,mask=code,**co))
  totals=wg.sum(1);mort=safe_div(wg@y,totals)
  point=np.full((5,3),np.nan);bt=np.full((5,R,3),np.nan)
  if len(g) and code!='000':
   for i,seed in enumerate(SEEDS):
    p=pred[seed,tag].loc[g.hadm_id,'probability'].to_numpy(float)
    point[i]=metrics(y,p,np.ones((1,len(y))))[0]
    for start in range(0,R,64):bt[i,start:start+64]=metrics(y,p,wg[start:start+64])
  arrays[code]=point;bootarrays[code]=bt
  meanboot=strict_mean(bt,0)
  for i,seed in enumerate(SEEDS):
   for k,m in enumerate(METRICS):points.append(dict(anchor=tag,mask=code,seed=seed,metric=m,value=point[i,k],status='OK' if np.isfinite(point[i,k]) else 'NE',**co))
  summaries.extend([dict(z,**co) for z in summary_rows(point,meanboot,dict(anchor=tag,mask=code))])
  refs.append(dict(anchor=tag,mask=code,**co,retrospective_constant_Brier=co['mortality']*(1-co['mortality']) if len(g) else np.nan,development_risk=DEV_RISK,fixed_development_Brier=DEV_RISK**2*(1-co['mortality'])+(1-DEV_RISK)**2*co['mortality'] if len(g) else np.nan,model_Brier_mean=float(point[:,2].mean()) if np.isfinite(point[:,2]).all() else np.nan))
  summaries.append(dict(anchor=tag,mask=code,metric='mortality',mean=co['mortality'],sd=0. if len(g) else np.nan,**interval(mort),**{k:v for k,v in co.items() if k!='mortality'}))
  if code!='000' and len(g):
   references={'retrospective_constant':mort*(1-mort),'fixed_development':DEV_RISK**2*(1-mort)+(1-DEV_RISK)**2*mort}
   for name,drawref in references.items():
    pp=co['mortality']*(1-co['mortality']) if name=='retrospective_constant' else DEV_RISK**2*(1-co['mortality'])+(1-DEV_RISK)**2*co['mortality']
    delta=point[:,2]-pp
    summaries.append(dict(anchor=tag,mask=code,metric='Brier_minus_'+name,mean=float(delta.mean()),sd=float(delta.std(ddof=1)),**interval(meanboot[:,2]-drawref),**co))
  print('GROUP',tag,code,len(g),int(g.label.sum()),flush=True)
 return points,summaries,counts,refs,arrays,bootarrays

def common_compare(c,pred):
 w,audit=draws(c,'common');pointrows=[];summary=[];out={}
 trans=c.mask_original+'->'+c.mask_t24
 for label in ['all_common']+sorted(trans.unique().tolist()):
  sel=np.ones(len(c),bool) if label=='all_common' else trans.eq(label).to_numpy();g=c.loc[sel];wg=w[:,sel];y=g.label.to_numpy(float);co=group_count(g)
  pts=np.empty((2,5,3));bt=np.empty((2,5,R,3))
  for t,tag in enumerate(['original','t24']):
   for i,seed in enumerate(SEEDS):
    p=pred[seed,tag].loc[g.hadm_id,'probability'].to_numpy(float);pts[t,i]=metrics(y,p,np.ones((1,len(g))))[0]
    for start in range(0,R,64):bt[t,i,start:start+64]=metrics(y,p,wg[start:start+64])
    for k,m in enumerate(METRICS):pointrows.append(dict(group=label,anchor=tag,seed=seed,metric=m,value=pts[t,i,k],**co))
   summary.extend([dict(z,**co) for z in summary_rows(pts[t],strict_mean(bt[t],0),dict(group=label,anchor=tag))])
  d=pts[1]-pts[0];db=strict_mean(bt[1]-bt[0],0)
  summary.extend([dict(z,**co) for z in summary_rows(d,db,dict(group=label,anchor='t24_minus_original'))])
  out[label]={'point':pts,'bootstrap':bt}
  print('COMMON',label,len(g),flush=True)
 save(pointrows,'common_per_seed_metrics.csv');save(summary,'common_paired_comparison.csv')
 np.savez_compressed(D/'statistics/common_bootstrap_metrics.npz',**{f'{k}_{v}':a[v] for k,a in out.items() for v in ['point','bootstrap']})
 return audit

def case_mix(c,w):
 g111=c.mask_t24.eq('111').to_numpy();gnon=(c.mask_t24.ne('111')&c.mask_t24.ne('000')).to_numpy()
 overlap=set(c.loc[g111,'subject_id'])&set(c.loc[gnon,'subject_id'])
 vars={};types={};units={}
 def add(name,value,typ,unit):vars[name]=pd.to_numeric(value,errors='coerce').to_numpy(float);types[name]=typ;units[name]=unit
 for name in ['age','labs_count_t24','cxr_hours','ecg_hours']:
  add(name,c[name],'continuous','years' if name=='age' else 'count' if name=='labs_count_t24' else 'hours_after_admission')
 selected=pd.read_parquet(D/'data/labs_selected_t24.parquet')
 for key,how in [('charttime','min'),('charttime','max'),('storetime','min'),('storetime','max')]:
  times=pd.to_datetime(c.hadm_id.map(selected.groupby('hadm_id')[key].agg(how)))
  add(f'Labs_{key}_{how}_hours',(times-c.admittime).dt.total_seconds()/3600,'continuous','hours_after_admission')
 categorical={}
 for name in ['gender','cxr_view','admission_type']:
  if name not in c:continue
  values=c[name];categorical[name]=values
  for level in sorted(values.dropna().astype(str).unique()):
   x=pd.Series(np.where(values.isna(),np.nan,values.astype(str).eq(level).astype(float)),index=c.index)
   add(name+'='+level,x,'binary','proportion')
 descript=[];groups={'all_nonempty':c.mask_t24.ne('000').to_numpy(),'111':g111,'non111_nonempty':gnon,**{k:c.mask_t24.eq(k).to_numpy() for k in ['000']+CODES if k!='111'}}
 for gn,sel in groups.items():
  counts=group_count(c.loc[sel])
  for name,x in vars.items():
   xx=x[sel];good=xx[np.isfinite(xx)];q=np.quantile(good,[.25,.5,.75]) if len(good) else [np.nan]*3
   descript.append(dict(group=gn,variable=name,type=types[name],unit=units[name],known=int(len(good)),missing=int(len(xx)-len(good)),mean=float(good.mean()) if len(good) else np.nan,sd=float(good.std(ddof=1)) if len(good)>1 else np.nan,q25=q[0],median=q[1],q75=q[2],positive_count=int(good.sum()) if types[name]=='binary' else np.nan,**counts))
 diffs=[]
 def weighted_stats(x,sel,ww):
  good=sel&np.isfinite(x);v=np.where(good,x,0.);n=ww@good.astype(float);s=ww@v;m=safe_div(s,n)
  ss=ww@(v*v);var=safe_div(ss-safe_div(s*s,n),n-1);return m,np.maximum(var,0.),n
 for name,x in vars.items():
  allweights=np.concatenate([np.ones((1,len(c))),w.astype(float)],axis=0)
  ma,va,na=weighted_stats(x,g111,allweights);mb,vb,nb=weighted_stats(x,gnon,allweights);diff=ma-mb
  if types[name]=='binary':den=np.sqrt((ma*(1-ma)+mb*(1-mb))/2)
  else:den=np.sqrt((va+vb)/2)
  smd=np.divide(diff,den,out=np.full_like(diff,np.nan),where=den>0);smd[(den==0)&(diff==0)&(na>0)&(nb>0)]=0.
  for stat,val in [('mean_difference',diff),('SMD',smd)]:
   diffs.append(dict(variable=name,type=types[name],direction='111_minus_non111_nonempty',statistic=stat,value=val[0],**interval(val[1:]),n111=int(na[0]),n_non111=int(nb[0])))
 save(descript,'Table_A33_case_mix_descriptive.csv');save(diffs,'Table_A33_case_mix_differences.csv')
 dump(D/'statistics/CASE_MIX_SCOPE.json',dict(comparison='111 vs non111 nonempty;000 separately described',cross_group_patients=len(overlap),patient_cluster_sampling='all at-risk patients drawn jointly; all admissions retained including cross-group admissions',variables=list(vars),unavailable=['No separately verified pre-t0 disease severity score supplied; no invented severity score.'],admission_type_source_note='Existing4345 linked raw ID/date verification only; unlabelled release is not evidence of a new cohort release.',old_Table_A24_recomputed=False))
 return len(overlap)

def main():
 guards();started=time.perf_counter();O=D/'statistics';O.mkdir(exist_ok=True)
 from threadpoolctl import threadpool_limits
 threadpool_limits(1)
 planpath=D/'STATISTICS_PLAN.json';plan=json.loads(planpath.read_text(encoding='utf-8'))
 check(plan['code_sha256']==sha(__file__) and plan['statistics_library_sha256']==sha(TOP/'code/frozen_statistics.py'),'Statistics code differs from prelocked plan')
 lockpath=D/'data/COHORT_INPUT_LOCK.json';lock=json.loads(lockpath.read_text(encoding='utf-8'));check(lock['status']=='FROZEN_BEFORE_INFERENCE','Data not frozen')
 ipath=D/'predictions/INFERENCE_COMPLETE.json';receipt=json.loads(ipath.read_text(encoding='utf-8'))
 check(receipt['status'].startswith('COMPLETE'),'Inference not complete')
 check(not (O/'STATISTICS_COMPLETE.json').exists(),'Refusing overwrite')
 for name in ['cohort_4345.parquet','labs_selected_t24.parquet','flow_counts.csv','actual_mask_counts.csv','common_mask_transition.csv']:
  check(sha(D/'data'/name)==lock['files'][name],'Frozen data changed '+name)
 c=pd.read_parquet(D/'data/cohort_4345.parquet').sort_values('candidate_row',kind='stable').reset_index(drop=True)
 check(len(c)==4345 and c.hadm_id.is_unique and c.candidate_row.tolist()==list(range(4345)),'Candidate ordering')
 check(c.label.equals(c.hospital_expire_flag.astype(int)),'Outcome mismatch')
 pred,ph=load_predictions(c,receipt)
 flow=pd.read_csv(D/'data/flow_counts.csv');flow.to_csv(O/'Table_A31_flow_counts.csv',index=False,encoding='utf-8-sig')
 ex=[dict(reason=k,**group_count(g)) for k,g in c.groupby('exclusion_reason',sort=True)]
 save(ex,'Table_A31_exclusion_reasons.csv')
 flags=[]
 for flag in ['death_at_or_before_t24','discharge_at_or_before_t24','mask_changed','labs_raw_values_changed','labs_model_inputs_changed']:
  flags.append(dict(flag=flag,counting='nonexclusive' if flag in ['death_at_or_before_t24','discharge_at_or_before_t24'] else 'within_common_eligible',**group_count(c[c[flag]] if flag in ['death_at_or_before_t24','discharge_at_or_before_t24'] else c[c[flag]&c.common_eligible])))
 save(flags,'Table_A31_timing_input_flags.csv')
 transition=pd.read_csv(D/'data/common_mask_transition.csv',dtype={'mask_original':str,'mask_t24':str});transition.to_csv(O/'Table_A31_common_input_transitions.csv',index=False,encoding='utf-8-sig')
 base=c[c.at_risk_t24&c.label_known].copy().reset_index(drop=True);common=c[c.common_eligible].copy().reset_index(drop=True)
 check(set(base.loc[base.mask_t24.ne('000'),'hadm_id'])==set(c.loc[c.eligible_t24,'hadm_id']),'Eligibility mismatch')
 dump(O/'RUN_START.json',dict(status='STARTED',statistics_plan_sha256=sha(planpath),data_lock_sha256=sha(lockpath),inference_complete_sha256=sha(ipath),prediction_hashes=ph,internal251_access=False,model_fitting=0))
 w,da=draws(base,'fixed24');pt,su,ct,rf,ar,br=group_metrics(base,w,pred,'t24')
 save(pt,'Table_A32_per_seed_actual_mask_metrics.csv');save(su,'Table5_actual_mask_results.csv');save(ct,'Table5_actual_mask_counts.csv');save(rf,'constant_risk_Brier_references.csv')
 np.savez_compressed(O/'fixed24_bootstrap_metrics.npz',**{f'point_{k}':v for k,v in ar.items()},**{f'bootstrap_{k}':v for k,v in br.items()},seeds=np.array(SEEDS),metrics=np.array(METRICS))
 common_audit=common_compare(common,pred);cross=case_mix(base,w)
 summary=dict(status='COMPLETE',statistics_plan_sha256=sha(planpath),data_lock_sha256=sha(lockpath),inference_complete_sha256=sha(ipath),candidate_counts=group_count(c),fixed24_counts=group_count(base),predicted_counts=group_count(c[c.eligible_t24]),common_counts=group_count(common),nonpredicted_candidates=group_count(c[~c.eligible_t24]),draws=[da,common_audit],cross_group_patients=cross,seed_aggregation='metrics then mean5; sampleSD ddof1; no probability ensemble',mixture_aggregation='patient probability-level mixed cohort; no combination macro metric',same_patients_and_draws_for_anchor_contrast=True,undefined='singleclass AUPRC/AUROC=NaN; Brier finite; empty cells NA',old_Table_A24_recomputed=False,internal251_access=False,model_fits=0,elapsed_seconds=time.perf_counter()-started)
 for name,digest in ph.items():check(sha(D/'predictions'/name)==digest,'Prediction changed during statistics')
 check(sha(lockpath)==json.loads((O/'RUN_START.json').read_text())['data_lock_sha256'],'Data lock changed')
 summary['outputs']={p.name:sha(p) for p in O.iterdir() if p.is_file()};dump(O/'STATISTICS_COMPLETE.json',summary)
 gate=dict(status='COMPLETE',data_lock_sha256=sha(lockpath),inference_lock_sha256=sha(ipath),statistics_sha256=sha(O/'STATISTICS_COMPLETE.json'),five_seeds_complete=True,all_requested_seven_masks_and000_reported=True,unavailable_extended_cohort='S02 fallback to original4345; see inventory evidence; not broad natural missingness confirmation',source_mainline_read_only=True,next_stage='S07',internal251_access=False)
 dump(D/'JOINT_VALIDATION_COMPLETE.json',gate)
 print(json.dumps({k:summary[k] for k in ['status','fixed24_counts','common_counts','cross_group_patients','elapsed_seconds']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
