"""S03 descriptive-only append: identical eligibility except historical-patient exclusion removed."""
from pathlib import Path
import sys,os,json,hashlib,importlib.util,time,argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
N=Path(__file__).resolve().parents[1];OLD=N.parent/'mounted_raw_recheck_v1'
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('registered_descriptive',OLD/'code/expanded_statistics.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);s.R=N

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,obj):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,default=str)
def save(rows,name):
 p=N/'statistics'/name;assert not p.exists();pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig')
def guard():
 def audit(event,args):
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1] or '';flags=args[2] or 0
  writing=any(x in str(mode) for x in 'wax+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
  if writing and not p.is_relative_to(N):raise PermissionError('Write outside S03 '+str(p))
  if not writing and ('internal251' in str(p).lower() or any(x.lower()=='test' for x in p.parts)):raise PermissionError('Internal test blocked')
 sys.addaudithook(audit)
def plan():
 # Verify reused formulas against explicit repeated patient rows, no real clinical data.
 x=np.array([1.,3.,6.,8.,9.]);g=np.array([0,0,1,1,1]);w=np.array([2,1,2,2,0]);out=[]
 for k in [0,1]:
  v=np.repeat(x[g==k],w[g==k]);out.append((v.mean(),v.var(ddof=1)))
 manual=(out[0][0]-out[1][0])/np.sqrt((out[0][1]+out[1][1])/2)
 assert np.isfinite(manual)
 sources=[OLD/'code/expanded_statistics.py',N.parent/'code/frozen_statistics.py',Path(r'E:\new topic1\mainline_retrain_v2\src\u14\statistics.py'),OLD/'data/admission_screening.parquet',OLD/'inventory/ADMISSION_BASE_LOCK.json']
 q=dict(status='LOCKED_BEFORE_NEW_MASK_RESULTS',code_sha256=sha(__file__),source_sha256={str(p):sha(p) for p in sources},scope='S03 descriptive cohort only; do not modify S02/S07/S05',eligibility='existing base_eligible; remove previous_evaluation_patient exclusion only',expected_admissions=107898,expected_patients=68264,expected_deaths=1960,mask_order=['CXR','ECG','Labs'],groups=['all_at_risk','all_nonempty','111','non111_nonempty','000','001','010','100','011','101','110'],comparison='111 minus non111 nonempty',bootstrap_reps=s.REPS,bootstrap_seed=s.BOOTSEED,sampling='Original unstratified patient cluster bootstrap; all admissions from sampled patient retained, shared counts across groups',summary='median/IQR and mean/SD; binary counts/proportions; means or proportions differences and SMD with percentile patient-cluster95%CI',SMD='signed mean/proportion difference / root mean of within-group variances; binary uses p(1-p); same original rule',constant_Brier='within-group retrospective pi*(1-pi), plus frozen development risk514/5416; no new model evaluation',model_prediction_or_training_runs=0,no_new_hypothesis_test_family=True,missing_values='feature-known denominator reported; unavailable contrast remains NE, no imputation',source_model_results_read=False,independent_evaluation_claim=False)
 dump(N/'config/S03_STATISTICS_PLAN.json',q);print(json.dumps(q,ensure_ascii=False),flush=True)
def run():
 threadpool_limits(1);guard();t=time.perf_counter();q=read(N/'config/S03_STATISTICS_PLAN.json');assert sha(__file__)==q['code_sha256']
 for p,h in q['source_sha256'].items():assert sha(p)==h,p
 gate=read(N/'inventory/S03_INPUT_COMPLETE.json');assert gate['status']=='PASS'
 p=N/'data/cohort_s03.parquet';assert sha(p)==gate['cohort_sha256']
 c=pd.read_parquet(p).sort_values(['subject_id','hadm_id'],kind='stable').reset_index(drop=True);c['mask']=c['mask'].astype(str).str.zfill(3);c['row_id']=np.arange(len(c));c['eligible_inference']=c['mask'].ne('000')
 assert c.hadm_id.is_unique and len(c)==q['expected_admissions'] and c.subject_id.nunique()==q['expected_patients'] and int(c.label.sum())==q['expected_deaths']
 assert c['mask'].isin(['000']+s.CODES).all() and (pd.to_datetime(c.t0)==pd.to_datetime(c.admittime)+pd.Timedelta(hours=24)).all()
 ref=pd.read_parquet(OLD/'data/admission_screening.parquet');ref=ref[ref.base_eligible].set_index('hadm_id').loc[c.hadm_id]
 for col in ['subject_id','label','t0','age','gender']:assert np.array_equal(c[col].to_numpy(),ref[col].to_numpy()),col
 pc,inv,ba=s.cluster_draws(c,'s03_all_eligible')
 desc,diff,audit=s.case_mix(c,'s03_descriptive_all107898',pc,inv)
 save(desc,'Table_A33_case_mix_descriptive.csv');save(diff,'Table_A33_case_mix_differences.csv')
 groups={'all_at_risk':np.ones(len(c),bool),'all_nonempty':c['mask'].ne('000').to_numpy(),'non111_nonempty':c['mask'].isin(s.CODES[:-1]).to_numpy(),**{k:c['mask'].eq(k).to_numpy() for k in ['000']+s.CODES}}
 counts=[];refs=[];arrays={};risk=s.DEV_RISK
 for name,sel in groups.items():
  g=c[sel];co=s.count(g);y=g.label.to_numpy(float);boot=np.full((s.REPS,3),np.nan)
  for st,w in s.weights(pc,inv,sel):
   pi=s.div(w@y,w.sum(1));boot[st:st+len(w)]=np.column_stack([pi,pi*(1-pi),risk*risk+(1-2*risk)*pi])
  pi=co['mortality'];point=[pi,pi*(1-pi),risk*risk+(1-2*risk)*pi];arrays[name]=boot
  counts.append(dict(group=name,**co,admission_fraction=len(g)/len(c),**s.interval(boot[:,0])))
  for k,m in enumerate(['mortality','retrospective_constant_Brier','fixed_development_Brier']):refs.append(dict(group=name,metric=m,value=point[k],fixed_development_risk=risk,**co,**s.interval(boot[:,k])))
  print('GROUP',name,co,flush=True)
 save(counts,'S03_group_counts.csv');save(refs,'constant_risk_Brier_references.csv')
 paired=[]
 for k,m in enumerate(['mortality','retrospective_constant_Brier','fixed_development_Brier']):
  by={v['group']:v['value'] for v in refs if v['metric']==m};paired.append(dict(contrast='111_minus_non111_nonempty',metric=m,value=by['111']-by['non111_nonempty'],**s.interval(arrays['111'][:,k]-arrays['non111_nonempty'][:,k])))
 save(paired,'constant_risk_Brier_differences.csv');np.savez_compressed(N/'statistics/S03_group_bootstrap_values.npz',**arrays)
 hist=c.old4345_patient.astype(bool) if 'old4345_patient' in c else c.hadm_id.isin(ref[ref.old4345_patient].index)
 prov=[dict(origin=name,group=group,**s.count(c[sel&gg])) for name,sel in [('historical_patient_admissions',np.asarray(hist)),('previous_new_base',~np.asarray(hist))] for group,gg in groups.items()]
 save(prov,'S03_group_source_composition.csv')
 result=dict(status='COMPLETE',counts=s.count(c),bootstrap=ba,case_mix=audit,source_model_results_read=False,new_model_inference_runs=0,new_model_training_runs=0,descriptive_not_independent_evaluation=True,old_S02_S07_S05_changed=False,input_gate_sha256=sha(N/'inventory/S03_INPUT_COMPLETE.json'),code_sha256=sha(__file__),seconds=time.perf_counter()-t,files={p.name:sha(p) for p in (N/'statistics').iterdir() if p.is_file()})
 dump(N/'inventory/S03_STATISTICS_COMPLETE.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('action',choices=['plan','run']);args=a.parse_args();plan() if args.action=='plan' else run()
