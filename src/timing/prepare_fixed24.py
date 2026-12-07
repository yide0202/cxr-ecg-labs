"""S04 fixed-24h cohort preparation. Frozen preprocessing; no model inference."""
from pathlib import Path
import ast,hashlib,json,os,sys,pickle,time
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parents[1];TOP=D.parent
B=Path(r'E:\new topic1');S=B/'supplementary_validation_cxr_early_v1';I=B/'01_inventory/external_validation/all_admission_inventory_20260916';L=B/'03_processed/labs/v2_storetime'
Q2=Path(r'C:\Users\bjyid\Desktop\Topic1投稿\Topic1_问题2_3_补充验证')
sys.dont_write_bytecode=True

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def state(p):
 p=Path(p);s=p.stat();d=dict(path=str(p),size=s.st_size,mtime_ns=s.st_mtime_ns)
 if s.st_size<300_000_000:d['sha256']=sha(p)
 else:d['hash_scope']='size and mtime; finite-row/identity checks below; not full SHA256'
 return d
def dump(p,x):
 p=Path(p);assert p.resolve().is_relative_to(TOP.resolve());p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,default=str,allow_nan=False)
def guard():
 def hook(event,args):
  if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
   raw=os.fsdecode(args[0]);p=Path(raw).resolve();mode=args[1] or '';fl=args[2] or 0
   if raw.lower() in ('nul','\\\\.\\nul'):return
   if any(q in str(mode) for q in 'wax+') or fl & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
    if not p.is_relative_to(TOP):raise PermissionError('Outside independent write '+str(p))
   elif any(part.lower()=='test' for part in p.parts) or 'predictions' in p.parts or 'paired_predictions' in p.parts:raise PermissionError('No test or prediction access '+str(p))
 sys.addaudithook(hook)
def count(c):return dict(admissions=len(c),patients=int(c.subject_id.nunique()),deaths=int(c.hospital_expire_flag.sum()))

def main():
 guard();started=time.perf_counter();O=D/'data';O.mkdir(exist_ok=True)
 planpath=D/'PREPARATION_PLAN.json';plan=json.loads(planpath.read_text(encoding='utf-8'))
 assert plan['status']=='FROZEN_BEFORE_EXECUTION' and plan['script_sha256']==sha(__file__)
 assert not (O/'COHORT_INPUT_LOCK.json').exists(),'No overwrite of frozen outputs'
 src=[I/'candidates_all_0_24.csv',I/'cxr_in_admission_records.csv',I/'ecg_in_admission_records.csv',S/'prepared/ecg_selected.csv',S/'prepared/ecg_rejected_records.csv',S/'prepared/cxr_decode.csv',S/'prepared/labs_window.parquet',S/'prepared/cxr_candidates.npy',S/'prepared/ecg_candidates.npy',B/'01_inventory/external_validation/protocol_shift_early_0_24/metadata_complete_upper_bound.csv',L/'labs_unit_conversion.csv',L/'labs_scaler.pkl',L/'labs_clipping.json',B/'src/data/repair_g3_labs.py',S/'prepare.py',S/'data/cohort.parquet',Q2/'eligibility/retro_eligibility_842.csv']
 before={str(p):state(p) for p in src}
 c=pd.read_csv(src[0]).sort_values(['subject_id','hadm_id'],kind='stable').reset_index(drop=True)
 assert len(c)==4345 and c.hadm_id.is_unique;c['candidate_row']=np.arange(len(c));c['label']=c.hospital_expire_flag.astype(int)
 for k in ('admittime','dischtime','deathtime','observation_end','cxr_time','ecg_time'):c[k]=pd.to_datetime(c[k])
 assert c.hospital_expire_flag.isin([0,1]).all()
 assert c.observation_end.equals(c[['dischtime','deathtime']].min(axis=1))
 c['t0']=c.admittime+pd.Timedelta(hours=24)
 e=pd.read_csv(S/'prepared/ecg_selected.csv').set_index('hadm_id');r=pd.read_csv(S/'prepared/ecg_rejected_records.csv');cd=pd.read_csv(S/'prepared/cxr_decode.csv').set_index('hadm_id')
 # Earliest AP/PA CXR and cached identity, before any inference.
 cx=pd.read_csv(I/'cxr_in_admission_records.csv');cx['cxr_time']=pd.to_datetime(cx.cxr_time)
 cx=cx[cx.hadm_id.isin(c.hadm_id)&cx.cxr_time_hours.between(0,24)&cx.cxr_view.isin(['AP','PA'])]
 cx=cx.sort_values(['hadm_id','cxr_time','cxr_dicom_id'],kind='stable').drop_duplicates('hadm_id').set_index('hadm_id')
 assert c.cxr_path.tolist()==cx.loc[c.hadm_id,'cxr_path'].tolist()
 assert c.cxr_time.tolist()==cx.loc[c.hadm_id,'cxr_time'].tolist()
 assert c.cxr_path.tolist()==cd.loc[c.hadm_id,'cxr_path'].tolist()
 assert np.array_equal(c.candidate_row,cd.loc[c.hadm_id,'candidate_row'])
 ec=pd.read_csv(I/'ecg_in_admission_records.csv');ec['ecg_time']=pd.to_datetime(ec.ecg_time)
 ec=ec[ec.hadm_id.isin(c.hadm_id)&ec.ecg_time_hours.between(0,24)].sort_values(['hadm_id','ecg_time','ecg_study_id'],kind='stable')
 rejectkeys=set(zip(r.hadm_id,r.ecg_path));ecg_checks=[]
 for hadm,g in ec.groupby('hadm_id',sort=False):
  target=e.loc[hadm,'ecg_path'] if hadm in e.index else None
  found=False;rejected=0
  for row in g.itertuples(index=False):
   if row.ecg_path==target:found=True;break
   assert (hadm,row.ecg_path) in rejectkeys,('earlier ECG not accounted for',hadm,row.ecg_path)
   rejected+=1
  assert found==(target is not None)
  ecg_checks.append(dict(hadm_id=int(hadm),records_in_window=len(g),earlier_rejected=rejected,selected=found))
 pd.DataFrame(ecg_checks).to_csv(O/'ecg_earliest_quality_audit.csv',index=False)
 c['original_candidate_ecg_path']=c.ecg_path
 c['ecg_path']=c.hadm_id.map(e.ecg_path);c['ecg_study_id']=c.hadm_id.map(e.ecg_study_id)
 c['selected_ecg_time']=pd.to_datetime(c.hadm_id.map(e.ecg_time))
 c['cxr_available']=c.hadm_id.map(cd.success).fillna(False).astype(bool)&c.cxr_time.le(c.t0)&c.cxr_time.ge(c.admittime)
 c['ecg_available']=c.hadm_id.isin(e.index)&c.selected_ecg_time.le(c.t0)&c.selected_ecg_time.ge(c.admittime)
 assert np.array_equal(c.loc[c.ecg_available,'candidate_row'],e.loc[c.loc[c.ecg_available,'hadm_id'],'candidate_row'])
 for m,shape in [('cxr',(3,224,224)),('ecg',(12,5000))]:
  arr=np.load(S/f'prepared/{m}_candidates.npy',mmap_mode='r',allow_pickle=False);assert arr.shape==(4345,*shape) and arr.dtype==np.float32
  finite=np.zeros(4345,bool)
  for start in range(0,4345,32):
   batch=np.asarray(arr[start:start+32]);finite[start:start+len(batch)]=np.isfinite(batch).reshape(len(batch),-1).all(1)
  assert np.array_equal(finite,c[m+'_available'].to_numpy()),m
  del arr
 x=pd.read_parquet(S/'prepared/labs_window.parquet')
 assert not x.duplicated(['hadm_id','labevent_id']).any()
 assert np.allclose(x.harmonized_value.to_numpy(),(x.valuenum*x.multiplier+x.offset).to_numpy(),equal_nan=True)
 first=x.sort_values(['hadm_id','itemid','charttime','labevent_id'],kind='stable').drop_duplicates(['hadm_id','itemid'])
 c['labs_completion_time']=pd.to_datetime(c.hadm_id.map(first.groupby('hadm_id').charttime.max()))
 c['original_anchor']=c[['cxr_time','selected_ecg_time','labs_completion_time']].max(axis=1)
 old=pd.read_parquet(S/'data/cohort.parquet',columns=['subject_id','hadm_id','analysis_anchor'])
 q2=pd.read_csv(Q2/'eligibility/retro_eligibility_842.csv',usecols=['subject_id','hadm_id','analysis_anchor','availability_mask'],dtype={'availability_mask':str})
 old_all=pd.concat([old,q2[['subject_id','hadm_id','analysis_anchor']]],ignore_index=True).set_index('hadm_id')
 assert len(old_all)==4345 and old_all.index.is_unique
 assert np.array_equal(c.subject_id,old_all.loc[c.hadm_id,'subject_id'])
 assert np.array_equal(c.original_anchor.to_numpy(),pd.to_datetime(old_all.loc[c.hadm_id,'analysis_anchor']).to_numpy()),'Original anchor differs from previously frozen exact4345'
 c['analysis_anchor']=c.t0
 tree=ast.parse((B/'src/data/repair_g3_labs.py').read_text(encoding='utf-8'));node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='select_available')
 env={'np':np,'pd':pd};exec(compile(ast.Module(body=[node],type_ignores=[]),str(B/'src/data/repair_g3_labs.py'),'exec'),env)
 windows={};selections={}
 for tag,anchor in [('t24','t0'),('original','original_anchor')]:
  use=c[['hadm_id',anchor]].rename(columns={anchor:'analysis_anchor'})
  checked,selected=env['select_available'](x,use)
  checked['finite_value']=np.isfinite(checked.harmonized_value);checked['known_unit']=checked.multiplier.notna()&checked.offset.notna()
  checked['chart_in_0_24']=checked.hours_from_admit.between(0,24);checked['chart_by_anchor']=checked.charttime.le(checked.analysis_anchor)
  checked['storetime_known']=checked.storetime.notna();checked['store_by_anchor']=checked.storetime.le(checked.analysis_anchor)
  checked['selected_first_eligible']=checked.labevent_id.isin(selected.labevent_id)
  checked['reason']=np.select([~checked.finite_value,~checked.known_unit,~checked.chart_in_0_24,~checked.chart_by_anchor,~checked.storetime_known,~checked.store_by_anchor,checked.eligible&~checked.selected_first_eligible],['nonfinite_value','unknown_unit','chart_outside_window','chart_after_anchor','storetime_missing','storetime_after_anchor','later_duplicate_measurement'],default='selected')
  checked.to_parquet(O/f'labs_record_eligibility_{tag}.parquet',index=False);selected.to_parquet(O/f'labs_selected_{tag}.parquet',index=False)
  c[f'labs_count_{tag}']=c.hadm_id.map(selected.groupby('hadm_id').itemid.nunique()).fillna(0).astype(int)
  c[f'mask_{tag}']=c[['cxr_available','ecg_available']].assign(labs=c[f'labs_count_{tag}'].gt(0)).astype(int).astype(str).agg(''.join,axis=1)
  windows[tag]=checked;selections[tag]=selected
 assert c.mask_original.value_counts().to_dict()=={'111':3503,'110':834,'100':4,'101':4}
 assert c.set_index('hadm_id').loc[old.hadm_id,'mask_original'].eq('111').all()
 assert c.set_index('hadm_id').loc[q2.hadm_id,'mask_original'].tolist()==q2.availability_mask.tolist()
 c['label_known']=c.hospital_expire_flag.isin([0,1]);c['death_time_known_if_dead']=c.label.ne(1)|c.deathtime.notna()
 c['discharge_at_or_before_t24']=c.dischtime.le(c.t0);c['death_at_or_before_t24']=c.deathtime.notna()&c.deathtime.le(c.t0)
 c['at_risk_t24']=c.admittime.notna()&c.dischtime.notna()&c.dischtime.gt(c.t0)&c.death_time_known_if_dead&(c.label.ne(1)|c.deathtime.gt(c.t0))
 c['at_risk_original']=c.original_anchor.ge(c.admittime)&c.original_anchor.lt(c.observation_end)&c.death_time_known_if_dead
 c['eligible_original']=c.at_risk_original&c.label_known&c.mask_original.ne('000')
 c['eligible_t24']=c.at_risk_t24&c.label_known&c.mask_t24.ne('000');c['common_eligible']=c.eligible_original&c.eligible_t24
 c['exclusion_reason']=np.select([~c.label_known,~c.death_time_known_if_dead,c.death_at_or_before_t24,c.discharge_at_or_before_t24,~c.at_risk_t24,c.mask_t24.eq('000')],['outcome_unknown','death_timestamp_missing','death_at_or_before_t24','discharge_at_or_before_t24','at_risk_unknown','all_modalities_unavailable'],default='eligible')
 c['mask_changed']=c.mask_t24.ne(c.mask_original)
 c['anchor_change_hours']=(c.t0-c.original_anchor).dt.total_seconds()/3600
 c['cxr_hours']=(c.cxr_time-c.admittime).dt.total_seconds()/3600;c['ecg_hours']=(c.selected_ecg_time-c.admittime).dt.total_seconds()/3600
 clip=json.loads((L/'labs_clipping.json').read_text(encoding='utf-8'))
 with (L/'labs_scaler.pkl').open('rb') as f:scaler=pickle.load(f)
 ids=clip['feature_itemids'];assert scaler['feature_itemids']==ids and scaler['clipping_sha256']==sha(L/'labs_clipping.json')
 lo=np.array([v['lower_bound'] for v in clip['features']]);hi=np.array([v['upper_bound'] for v in clip['features']])
 raws={};features={};clips={}
 for tag in ['t24','original']:
  raw=selections[tag].pivot(index='hadm_id',columns='itemid',values='harmonized_value').reindex(index=c.hadm_id,columns=ids).to_numpy(float)
  observed=np.isfinite(raw);clipped=np.clip(raw,lo,hi)
  feat=np.concatenate([scaler['pipeline'].transform(clipped).astype('float32'),observed.astype('float32')],axis=1)
  assert feat.shape==(4345,100) and np.isfinite(feat).all() and np.array_equal(observed.sum(1),c[f'labs_count_{tag}'])
  raws[tag]=raw;features[tag]=feat;clips[tag]=dict(entries_clipped=int(((raw<lo)|(raw>hi)).sum()),observed_entries=int(observed.sum()))
  for name,value in [('raw',raw),('clipped',clipped),('features',feat)]:np.save(O/f'labs_{name}_{tag}.npy',value,allow_pickle=False)
  mask=np.asarray([[int(t) for t in s] for s in c[f'mask_{tag}']],dtype=bool);np.save(O/f'mask_{tag}.npy',mask,allow_pickle=False)
 c['labs_raw_values_changed']=~np.isclose(raws['t24'],raws['original'],equal_nan=True,rtol=0,atol=0).all(1)
 c['labs_model_inputs_changed']=np.any(features['t24']!=features['original'],axis=1)
 c['labs_changed_feature_count']=(~np.isclose(raws['t24'],raws['original'],equal_nan=True,rtol=0,atol=0)).sum(1)
 # Existing demographic metadata; no newly invented severity score.
 dem=pd.read_csv(B/'01_inventory/external_validation/protocol_shift_early_0_24/metadata_complete_upper_bound.csv',usecols=['subject_id','hadm_id','admittime','gender','anchor_age','anchor_year'])
 dem=dem.rename(columns={'admittime':'demo_admittime'})
 c=c.merge(dem,on=['subject_id','hadm_id'],how='left',validate='one_to_one',sort=False)
 assert c[['gender','anchor_age','anchor_year']].notna().all().all() and c.admittime.eq(pd.to_datetime(c.demo_admittime)).all()
 c['age']=c.anchor_age+c.admittime.dt.year-c.anchor_year
 c['sample_id_hash']=[hashlib.sha256(('SUPP24-'+str(h)).encode()).hexdigest() for h in c.hadm_id]
 c['split']='fixed24_retrospective_evaluation'
 assert np.array_equal(c.candidate_row,np.arange(4345))
 c.to_parquet(O/'cohort_4345.parquet',index=False);c.to_csv(O/'cohort_4345.csv',index=False,encoding='utf-8-sig')
 c[c.eligible_t24].to_parquet(O/'eligible_t24_cohort.parquet',index=False);c[c.common_eligible].to_parquet(O/'common_cohort.parquet',index=False)
 # Raw ID/date crosscheck only: this is NOT release provenance or a new cohort freeze.
 admission_path=Path(r'D:\BaiduNetdiskDownload\admissions .csv.gz')
 admission_status=dict(available=admission_path.exists(),release_provenance_confirmed=False)
 if admission_path.exists():
  a=pd.read_csv(admission_path,usecols=['subject_id','hadm_id','admittime','dischtime','deathtime','admission_type'])
  joined=c[['subject_id','hadm_id','admittime','dischtime','deathtime']].merge(a,on=['subject_id','hadm_id'],how='left',suffixes=('','_raw'),validate='one_to_one')
  exact={k:bool((pd.to_datetime(joined[k]).eq(pd.to_datetime(joined[k+'_raw']))|(joined[k].isna()&joined[k+'_raw'].isna())).all()) for k in ['admittime','dischtime','deathtime']}
  admission_status.update(file=str(admission_path),sha256=sha(admission_path),rows=len(a),matched_known_candidates=int(joined.admittime_raw.notna().sum()),date_matches=exact,claim='Matching existing dates cannot prove the release of an unlabelled downloaded file.')
  if all(exact.values()):
   c['admission_type']=c.hadm_id.map(a.set_index('hadm_id').admission_type)
   c.to_parquet(O/'cohort_4345.parquet',index=False);c.to_csv(O/'cohort_4345.csv',index=False,encoding='utf-8-sig');c[c.eligible_t24].to_parquet(O/'eligible_t24_cohort.parquet',index=False);c[c.common_eligible].to_parquet(O/'common_cohort.parquet',index=False)
 dump(O/'ADMISSIONS_SOURCE_CHECK.json',admission_status)
 steps=[dict(step='original_candidates',**count(c)),dict(step='label_and_times_known',**count(c[c.label_known&c.death_time_known_if_dead])),dict(step='at_risk_at_fixed24',**count(c[c.at_risk_t24&c.label_known])),dict(step='nonempty_actual_input',**count(c[c.eligible_t24])),dict(step='common_original_and_fixed24',**count(c[c.common_eligible]))]
 pd.DataFrame(steps).to_csv(O/'flow_counts.csv',index=False)
 groups=[]
 for tag in ['t24','original']:
  use=c[c.at_risk_t24] if tag=='t24' else c[c.at_risk_original]
  for comb in ['000','001','010','100','011','101','110','111']:groups.append(dict(anchor=tag,mask=comb,**count(use[use[f'mask_{tag}'].eq(comb)])))
 pd.DataFrame(groups).to_csv(O/'actual_mask_counts.csv',index=False)
 c[c.common_eligible].groupby(['mask_original','mask_t24']).agg(admissions=('hadm_id','size'),patients=('subject_id','nunique'),deaths=('hospital_expire_flag','sum')).reset_index().to_csv(O/'common_mask_transition.csv',index=False)
 after={str(p):state(p) for p in src};assert before==after
 summary=dict(status='COMPLETE_FIXED24_INPUTS',plan_sha256=sha(planpath),script_sha256=sha(__file__),original=count(c),eligible_t24=count(c[c.eligible_t24]),common=count(c[c.common_eligible]),exclusions=c.loc[~c.eligible_t24,'exclusion_reason'].value_counts().to_dict(),death_at_or_before_t24=count(c[c.death_at_or_before_t24]),discharge_at_or_before_t24=count(c[c.discharge_at_or_before_t24]),mask_counts=c.loc[c.eligible_t24,'mask_t24'].value_counts().to_dict(),input_changes=dict(common_mask_changes=int(c.loc[c.common_eligible,'mask_changed'].sum()),common_labs_input_changes=int(c.loc[c.common_eligible,'labs_model_inputs_changed'].sum())),clipping=clips,source_files_unchanged=True,sources=before,scaler_refits=0,model_inference=0,internal_test_access=False,scope='4345 historical triple-raw-check preselected candidates; not a broad natural-missing cohort',timestamp_note='CXR/ECG acquisition time remains proxy; storetime is database availability proxy, not verified clinical publication time',elapsed_seconds=time.perf_counter()-started)
 dump(O/'PREPARATION_COMPLETE.json',summary)
 files={p.name:sha(p) for p in O.iterdir() if p.is_file()}
 dump(O/'COHORT_INPUT_LOCK.json',dict(status='FROZEN_BEFORE_INFERENCE',summary=summary,files=files))
 print(json.dumps({k:summary[k] for k in ['status','eligible_t24','common','exclusions','mask_counts','input_changes','elapsed_seconds']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
