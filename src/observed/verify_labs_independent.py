"""Independent full-window Labs acceptance; frozen source AST and scaler, no fit."""
from pathlib import Path
import ast,json,hashlib,pickle,time,sys
import numpy as np,pandas as pd
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1];B=Path(r'E:\new topic1')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def require(v,m):
 if not v:raise RuntimeError(m)
def main():
 start=time.perf_counter();receipt=json.loads((R/'inventory/LABS_EXTRACTION_COMPLETE.json').read_text())
 for name,h in receipt['files'].items():require(sha(R/'data'/name)==h,'Changed Labs file '+name)
 sources=receipt['preprocessing_source_hashes']
 for k in ['labs_selection','labs_units','labs_scaler','labs_clipping','labs_dictionary']:
  require(sha(sources[k]['path'])==sources[k]['sha256'],'Changed frozen source '+k)
 ns={'np':np,'pd':pd};src=Path(sources['labs_selection']['path']);tree=ast.parse(src.read_text())
 nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='select_available'];require(len(nodes)==1,'Selector missing')
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(src),'exec'),ns)
 c=pd.read_parquet(R/'data/admission_base.parquet',columns=['row_id','subject_id','hadm_id','admittime','t0']).sort_values('row_id')
 cols=['labevent_id','subject_id','hadm_id','itemid','charttime','storetime','valuenum','valueuom','harmonized_value','hours_from_admit']
 w=pd.read_parquet(R/'data/labs_window_expanded.parquet',columns=cols)
 # Independently recompute units from frozen table, not from bridge output.
 units=pd.read_csv(sources['labs_units']['path'])
 u=w[['hadm_id','labevent_id','itemid','valuenum','valueuom']].copy()
 u['source_unit']=u.valueuom.fillna('<NOT_RECORDED>').astype(str).str.strip()
 u.loc[u.source_unit.eq(''),'source_unit']='<NOT_RECORDED>'
 u=u.merge(units[['itemid','source_unit','multiplier','offset']],on=['itemid','source_unit'],how='left',validate='many_to_one',sort=False)
 uv=u.valuenum*u.multiplier+u.offset
 require(np.array_equal(uv.to_numpy(),w.harmonized_value.to_numpy(),equal_nan=True),'Unit harmonization mismatch')
 del u,uv
 ca=c[['hadm_id','t0']].rename(columns={'t0':'analysis_anchor'})
 checked,expected=ns['select_available'](w,ca)
 require(checked['eligible'].equals(checked['eligible'].astype(bool)),'Invalid eligibility dtype')
 require(expected.hadm_id.isin(c.hadm_id).all(),'Unexpected admission')
 keys=['hadm_id','itemid','labevent_id']
 expected=expected.sort_values(keys).reset_index(drop=True)
 saved=pd.read_parquet(R/'data/labs_selected.parquet',columns=cols).sort_values(keys).reset_index(drop=True)
 require(expected[keys].equals(saved[keys]),'Selected keys differ from original AST selector')
 for k in ['subject_id','charttime','storetime','harmonized_value','hours_from_admit']:
  require(np.array_equal(expected[k].to_numpy(),saved[k].to_numpy(),equal_nan=True) if expected[k].dtype.kind in 'fc' else expected[k].equals(saved[k]),'Selected content mismatch '+k)
 selected_after=int((expected.charttime.gt(expected.analysis_anchor)|expected.storetime.gt(expected.analysis_anchor)|expected.storetime.isna()).sum())
 require(selected_after==0,'Post-anchor selected record')
 ct=c.set_index('hadm_id');require(np.array_equal(expected.subject_id,ct.loc[expected.hadm_id,'subject_id']),'Subject-hadm mismatch')
 hours=(expected.charttime.to_numpy()-ct.loc[expected.hadm_id,'admittime'].to_numpy())/np.timedelta64(1,'h')
 require(np.max(abs(hours-expected.hours_from_admit.to_numpy()))<1e-10,'hours mismatch')
 require(expected.hours_from_admit.between(0,24).all(),'Labs out of 0..24h')
 clip=json.loads(Path(sources['labs_clipping']['path']).read_text())
 with Path(sources['labs_scaler']['path']).open('rb') as f:scaler=pickle.load(f)
 require(clip['fit_split']=='train' and scaler['fit_split']=='train','Nontrain preprocessing source')
 require(scaler['clipping_sha256']==sources['labs_clipping']['sha256'],'Clipping identity mismatch')
 ids=clip['feature_itemids'];require(ids==scaler['feature_itemids'] and len(ids)==50,'Frozen feature order mismatch')
 present=c[c.hadm_id.isin(expected.hadm_id)]
 raw=expected.pivot(index='hadm_id',columns='itemid',values='harmonized_value').reindex(index=present.hadm_id,columns=ids).to_numpy(float)
 observed=np.isfinite(raw);require(observed.any(1).all(),'Empty modality treated as observed')
 lo=np.array([v['lower_bound'] for v in clip['features']]);hi=np.array([v['upper_bound'] for v in clip['features']])
 values=scaler['pipeline'].transform(np.clip(raw,lo,hi)).astype('float32')
 e=np.concatenate([values,observed.astype('float32')],1)
 savedx=np.load(R/'data/labs_features.npy',mmap_mode='r',allow_pickle=False)
 require(savedx.shape==(len(c),100) and savedx.dtype==np.float32 and np.isfinite(savedx).all(),'Invalid100dimarray')
 rows=present.row_id.to_numpy();maxerr=float(np.max(abs(savedx[rows]-e)))
 require(np.array_equal(savedx[rows],e),'Frozen scaler/features mismatch')
 absent=~c.hadm_id.isin(expected.hadm_id).to_numpy();require(np.count_nonzero(savedx[absent])==0,'Missingmodality placeholder notzero')
 require(np.array_equal(savedx[rows,50:],observed.astype('float32')),'Indicator mismatch')
 avail=pd.read_parquet(R/'data/labs_availability.parquet')
 expected_count=c.hadm_id.map(expected.groupby('hadm_id').itemid.nunique()).fillna(0).to_numpy(int)
 av=avail.set_index('hadm_id').loc[c.hadm_id]
 require(np.array_equal(av.observed_labs,expected_count),'Availabilitycount mismatch')
 output=dict(status='PASS',code_sha256=sha(__file__),source_selection_ast=stra(src),source_selection_sha256=sha(src),extraction_receipt_sha256=sha(R/'inventory/LABS_EXTRACTION_COMPLETE.json'),window_rows=len(w),selected_rows=len(expected),selected_key_mismatches=0,harmonized_value_mismatches=0,admissions=len(c),admissions_with_labs=len(present),admissions_missing_labs=int(absent.sum()),post_anchor_selected=selected_after,max_feature_absolute_difference=maxerr,indicator_exact_match=True,full100dim_exact_match=True,missing_modality_zero_placeholder=True,scaler_fit_split='train',new_fitting=False,internal251_access=False,original_files_changed=False,seconds=time.perf_counter()-start,checks_sources={k:sources[k] for k in ['labs_selection','labs_units','labs_scaler','labs_clipping','labs_dictionary']})
 for name,h in receipt['files'].items():require(sha(R/'data'/name)==h,'Labs changed during acceptance')
 with (R/'inventory/LABS_INDEPENDENT_ACCEPTANCE.json').open('x',encoding='utf8') as f:json.dump(output,f,ensure_ascii=False,indent=2)
 print(json.dumps(output,ensure_ascii=False),flush=True)
def stra(p):return str(p)
if __name__=='__main__':main()
