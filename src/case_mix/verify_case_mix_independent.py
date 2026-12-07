"""Independent S03 acceptance; no model predictions, no re-fit, no new bootstrap draws."""
from pathlib import Path
import ast,hashlib,json,traceback,time,sys,os
import numpy as np
import pandas as pd
N=Path(__file__).resolve().parents[1];O=N.parent/'mounted_raw_recheck_v1'
DRAWS=[0,1,9,999,1999]
CHECKS=[]

def req(v,msg):
 if not bool(v):raise AssertionError(msg)
 CHECKS.append(msg)

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def near(a,b,msg,tol=1e-9):
 a=np.asarray(a,float);b=np.asarray(b,float)
 req(a.shape==b.shape and np.allclose(a,b,atol=tol,rtol=tol,equal_nan=True),msg)

def groups(c):
 m=c['mask'].astype(str).str.zfill(3)
 return {'all_at_risk':np.ones(len(c),bool),'all_nonempty':m.ne('000').to_numpy(),'non111_nonempty':m.isin(['001','010','100','011','101','110']).to_numpy(),**{s:m.eq(s).to_numpy() for s in ['000','001','010','100','011','101','110','111']}}

def sample_stats(v,kind):
 v=np.asarray(v,float);v=v[np.isfinite(v)];n=len(v)
 if not n:return dict(known=0,mean=np.nan,sd=np.nan,q25=np.nan,median=np.nan,q75=np.nan,positive_count=np.nan)
 q=np.quantile(v,[.25,.5,.75]);return dict(known=n,mean=v.mean(),sd=v.std(ddof=1) if n>1 else np.nan,q25=q[0],median=q[1],q75=q[2],positive_count=v.sum() if kind=='binary' else np.nan)

def effect(x,a,b,kind,weights=None):
 va=np.asarray(x,float)[a];vb=np.asarray(x,float)[b]
 if weights is not None:
  va=np.repeat(va,weights[a]);vb=np.repeat(vb,weights[b])
 va=va[np.isfinite(va)];vb=vb[np.isfinite(vb)]
 if not len(va) or not len(vb):return [np.nan,np.nan]
 ma=va.mean();mb=vb.mean();difference=ma-mb
 if kind=='binary':den=np.sqrt((ma*(1-ma)+mb*(1-mb))/2)
 else:den=np.sqrt((va.var(ddof=1)+vb.var(ddof=1))/2) if len(va)>1 and len(vb)>1 else np.nan
 smd=0. if den==0 and difference==0 else difference/den if den>0 else np.nan
 return [difference,smd]

def main():
 started=time.perf_counter();ig=read(N/'inventory/S03_INPUT_COMPLETE.json');sg=read(N/'inventory/S03_STATISTICS_COMPLETE.json');plan=read(N/'config/S03_STATISTICS_PLAN.json')
 req(ig['status']=='PASS' and sg['status']=='COMPLETE','Both completed prerequisite gates')
 req(sha(N/'data/cohort_s03.parquet')==ig['cohort_sha256'],'Input cohort hash matches completed gate')
 req(sha(N/'code/analyze_s03.py')==plan['code_sha256'],'Statistics code matches prespecified plan')
 for p,h in plan['source_sha256'].items():req(sha(p)==h,'Pinned source unchanged: '+str(p))
 for name,h in sg['files'].items():req(sha(N/'statistics'/name)==h,'Saved statistic hash: '+name)
 c=pd.read_parquet(N/'data/cohort_s03.parquet').sort_values(['subject_id','hadm_id'],kind='stable').reset_index(drop=True);c['mask']=c['mask'].astype(str).str.zfill(3)
 a=pd.read_parquet(O/'data/admission_screening.parquet');r=a[a.base_eligible].sort_values(['subject_id','hadm_id'],kind='stable').reset_index(drop=True)
 req(len(c)==107898 and c.subject_id.nunique()==68264 and int(c.label.sum())==1960,'107898 admissions / 68264 patients / 1960 deaths')
 req(c.hadm_id.is_unique and set(c.hadm_id)==set(r.hadm_id),'Exact base_eligible hadm set; no modality-based selection')
 for key in ['hadm_id','subject_id','label','t0','admittime','dischtime','age','gender','old4345_patient']:
  req(np.array_equal(c[key].to_numpy(),r[key].to_numpy()),'Entire eligible census unchanged: '+key)
 req((pd.to_datetime(c.t0)==pd.to_datetime(c.admittime)+pd.Timedelta(hours=24)).all(),'t0 unchanged at exact admission plus24h')
 req((pd.to_datetime(c.dischtime)>pd.to_datetime(c.t0)).all(),'All still hospitalized after t0')
 req((pd.to_datetime(r.deathtime).isna()|pd.to_datetime(r.deathtime).gt(pd.to_datetime(r.t0))).all(),'All alive at t0')
 req(r.calendar_coverage_known.all() and r.age.ge(18).all() and r.label_known.all() and r.death_timestamp_known.all(),'Calendar / adult / outcome criteria unchanged')
 old=pd.read_parquet(O/'data/cohort_expanded.parquet');sub=c.set_index('hadm_id').loc[old.hadm_id]
 req(len(sub)==98293,'All previous98293 admissions retained')
 for key in ['subject_id','label','t0']:
  req(np.array_equal(sub[key].to_numpy(),old[key].to_numpy()),'Previous98293 unchanged: '+key)
 req(np.array_equal(sub['mask'].astype(str).str.zfill(3),old['mask'].astype(str).str.zfill(3)),'Previous98293 actual masks unchanged')
 for key in ['age','gender','labs_count','cxr_view','admission_type','cxr_hours','ecg_hours','lab_first_chart_hours','lab_last_chart_hours','lab_first_store_hours','lab_last_store_hours']:
  pd.testing.assert_series_equal(sub[key].reset_index(drop=True),old[key].reset_index(drop=True),check_names=False,check_dtype=False,check_exact=True)
  req(True,'Previous98293 clinical descriptors unchanged: '+key)
 hist=c.old4345_patient.to_numpy(bool);req(hist.sum()==9605 and c.loc[hist,'subject_id'].nunique()==3611 and int(c.loc[hist,'label'].sum())==204,'All9605 historical-patient admissions included')
 req(not set(c.loc[hist,'subject_id'])&set(c.loc[~hist,'subject_id']),'Historical and prior-new source partitions patient-exclusive')
 gs=groups(c);counts=pd.read_csv(N/'statistics/S03_group_counts.csv',dtype={'group':str}).set_index('group')
 req(set(counts.index)==set(gs),'All expected groups including000 reported')
 req(sum(int(gs[k].sum()) for k in ['000','001','010','100','011','101','110','111'])==len(c),'Eight actual mask cells close census')
 req(not (gs['000']&gs['non111_nonempty']).any(),'000 excluded from non111 contrast')
 req(np.array_equal(gs['all_nonempty'],gs['111']|gs['non111_nonempty']),'111 plus non111 nonempty closes all-nonempty')
 for key,sel in gs.items():
  v=c.loc[sel];row=counts.loc[key]
  near([len(v),v.subject_id.nunique(),v.label.sum()],[row.admissions,row.patients,row.deaths],'Independent group counts '+key,tol=0.)
  near([row.mortality,row.admission_fraction],[v.label.mean() if len(v) else np.nan,len(v)/len(c)],'Group mortality and fraction '+key)
 # Key descriptors and point contrasts: independent direct NumPy, without source helper.
 xs={'mortality':(c.label.to_numpy(float),'binary'),'age':(c.age.to_numpy(float),'continuous'),'labs_count':(c.labs_count.to_numpy(float),'continuous')}
 for level in sorted(c.gender.dropna().astype(str).unique()):xs['gender='+level]=(np.where(c.gender.isna(),np.nan,c.gender.astype(str).eq(level).astype(float)),'binary')
 desc=pd.read_csv(N/'statistics/Table_A33_case_mix_descriptive.csv',dtype={'group':str});diff=pd.read_csv(N/'statistics/Table_A33_case_mix_differences.csv')
 for key,(x,kind) in xs.items():
  for g,sel in gs.items():
   row=desc[(desc.group==g)&(desc.variable==key)];req(len(row)==1,'Descriptor unique '+g+'/'+key);row=row.iloc[0];vv=sample_stats(x[sel],kind)
   for field,value in vv.items():near(np.array(row[field]),np.array(value),'Descriptor '+g+'/'+key+'/'+field)
   near(np.array(row['missing']),np.array(sel.sum()-vv['known']),'Known+missing closes '+g+'/'+key)
  eff=effect(x,gs['111'],gs['non111_nonempty'],kind)
  for j,stat in enumerate(['mean_difference','SMD']):
   z=diff[(diff.variable==key)&(diff.statistic==stat)];req(len(z)==1,'Point contrast unique '+key+'/'+stat);near(np.array(z.iloc[0].value),np.array(eff[j]),'Independent point effect '+key+'/'+stat)
 # Reuse saved draws only. Five targeted source-function replays capture the actual SMD vectors.
 pc=np.load(N/'statistics/s03_all_eligible_patient_counts.npy',mmap_mode='r');mp=np.load(N/'statistics/s03_all_eligible_patient_mapping.npz');inv=mp['row_patient_inverse']
 req(pc.shape==(2000,68264) and np.array_equal(mp['hadm_id'],c.hadm_id.to_numpy()),'Saved common draws and admission order')
 req(np.array_equal(mp['patient_ids'][inv],c.subject_id.to_numpy()),'Patient mapping preserves all admissions per sampled subject')
 few=np.asarray(pc[DRAWS]);src=(O/'code/expanded_statistics.py').read_text(encoding='utf-8-sig');tree=ast.parse(src);wanted={'require','div','count','weights','interval','variables','case_mix'}
 ns={'np':np,'pd':pd,'REPS':len(DRAWS),'BATCH':len(DRAWS),'CODES':['001','010','100','011','101','110','111']};exec(compile(ast.Module(body=[z for z in tree.body if isinstance(z,ast.FunctionDef) and z.name in wanted],type_ignores=[]),str(O/'code/expanded_statistics.py'),'exec'),ns)
 capture=[];original_interval=ns['interval']
 def record(v):capture.append(np.array(v));return original_interval(v)
 ns['interval']=record
 _,part,_=ns['case_mix'](c,'five_saved_draw_check',few,inv)
 req(len(part)==len(capture),'Captured each five-draw contrast vector')
 captured={(v['variable'],v['statistic']):b for v,b in zip(part,capture)}
 maxerr=0.
 for key,(x,kind) in xs.items():
  explicit=np.array([effect(x,gs['111'],gs['non111_nonempty'],kind,np.asarray(pc[d,inv],dtype=int)) for d in DRAWS])
  for j,stat in enumerate(['mean_difference','SMD']):
   actual=captured[key,stat];near(actual,explicit[:,j],'Explicit repeated admissions vs registered five-draw '+key+'/'+stat)
   good=np.isfinite(actual)&np.isfinite(explicit[:,j]);maxerr=max(maxerr,float(np.max(np.abs(actual[good]-explicit[good,j]))) if good.any() else 0.)
 saved=np.load(N/'statistics/S03_group_bootstrap_values.npz');refs=pd.read_csv(N/'statistics/constant_risk_Brier_references.csv',dtype={'group':str});risk=514/5416
 for g,sel in gs.items():
  v=c.loc[sel,'label'].to_numpy(float);pi=v.mean() if len(v) else np.nan;values=[pi,pi*(1-pi),risk*risk+(1-2*risk)*pi]
  for k,metric in enumerate(['mortality','retrospective_constant_Brier','fixed_development_Brier']):
   z=refs[(refs.group==g)&(refs.metric==metric)];req(len(z)==1,'Risk reference unique '+g+'/'+metric);near(np.array(z.iloc[0].value),np.array(values[k]),'Independent constant risk point '+g+'/'+metric)
  for d in DRAWS:
   yy=np.repeat(v,np.asarray(pc[d,inv[sel]],dtype=int));p=yy.mean() if len(yy) else np.nan
   direct=[p,np.mean((yy-p)**2) if len(yy) else np.nan,np.mean((yy-risk)**2) if len(yy) else np.nan]
   near(saved[g][d],direct,'Explicit squared-error constant risk '+g+'/'+str(d),tol=1e-12)
 cross=len(set(c.loc[gs['111'],'subject_id'])&set(c.loc[gs['non111_nonempty'],'subject_id']))
 req(cross==sg['case_mix']['cross_group_patients'],'Cross-group patient overlap audited')
 return dict(status='PASS',scope='S03 only; exact census and frozen old masks; independent descriptors/SMD and five saved-draw arithmetic checks',checks=CHECKS,counts={'admissions':len(c),'patients':int(c.subject_id.nunique()),'deaths':int(c.label.sum()),'historical_patient_admissions':int(hist.sum()),'cross_111_non111_patients':cross},saved_draws_checked=DRAWS,maximum_SMD_replay_absolute_error=maxerr,new_bootstrap_draws=0,new_model_training=0,new_model_inference=0,model_predictions_read=False,internal251_artifacts_read=False,previous_S02_S07_S05_files_written=False,manual_scope='S03 full-census selection bias description; no independent unseen-cohort claim;000 coverage separate; retrospective constant risk only',reviewed_code_sha256=sha(N/'code/analyze_s03.py'),check_code_sha256=sha(__file__),input_gate_sha256=sha(N/'inventory/S03_INPUT_COMPLETE.json'),statistics_gate_sha256=sha(N/'inventory/S03_STATISTICS_COMPLETE.json'),seconds=time.perf_counter()-started)

if __name__=='__main__':
 target=N/'inventory/S03_INDEPENDENT_ACCEPTANCE.json';req(not target.exists(),'Do not overwrite acceptance')
 try:result=main()
 except Exception as e:
  result=dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),checks_passed=CHECKS)
  with target.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
  raise
 with target.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
 print(json.dumps({k:v for k,v in result.items() if k!='checks'},ensure_ascii=False),flush=True)
