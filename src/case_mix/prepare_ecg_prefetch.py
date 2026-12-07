"""V2: original ordered_prefetch(workers=4,prefetch=16), same ECG science.
Reads completed extraction only; no rescan. Keeps V1 code/plan/log under attempt_v1.
"""
from pathlib import Path
import os,sys,json,ast,hashlib,time,shutil,traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
import prepare_raw_ecg_candidates as v1
from raw_preprocess_bridge import ECGPreprocessor,sha256
ROOT=v1.ROOT;DATA=v1.DATA;INV=v1.INV;LOG=v1.LOG
SOURCE=Path(r'E:\new topic1\src\data\ecg_batch_read.py')
tree=ast.parse(SOURCE.read_text(encoding='utf-8-sig'))
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='ordered_prefetch')
ns={'ThreadPoolExecutor':ThreadPoolExecutor,'deque':deque}
exec(compile(ast.Module(body=[fn],type_ignores=[]),str(SOURCE),'exec'),ns)
ordered_prefetch=ns['ordered_prefetch']

def emit(event,**kw):
 line=json.dumps({'time':time.strftime('%Y-%m-%dT%H:%M:%S'),'event':event,**kw},ensure_ascii=False)
 print(line,flush=True)
 with (LOG/'ecg_targeted_preparation_v2.jsonl').open('a',encoding='utf-8') as f:f.write(line+'\n')

def write(path,value):v1.write(path,value)

def main():
 if (INV/'ECG_SELECTION_COMPLETE.json').exists():raise FileExistsError('Existing complete quality selection will not be overwritten')
 c=v1.load_candidates();receipt=json.loads((INV/'ECG_EXTRACTION_COMPLETE.json').read_text())
 assert receipt['status']=='PASS' and receipt['candidate_sha256']==sha256(v1.CANDIDATES)
 assert receipt['source_files_sha256']==sha256(DATA/'ecg_source_files.parquet')
 files=pd.read_parquet(DATA/'ecg_source_files.parquet');lookup=files.set_index('relative_path')
 ecg=ECGPreprocessor();groups=[g for _,g in c.groupby('hadm_id',sort=False)]
 plan={'version':2,'change':'Only bounded concurrent source reading/processing using unchanged original ordered_prefetch(4,16); same chronological first-quality-pass rules, normalization and tensors',
       'source_prefetch':str(SOURCE),'source_prefetch_sha256':sha256(SOURCE),'v1_script_sha256':sha256(Path(v1.__file__)),
       'v2_script_sha256':sha256(Path(__file__)),'bridge_sha256':sha256(Path(__file__).with_name('raw_preprocess_bridge.py')),
       'candidate_sha256':sha256(v1.CANDIDATES),'extraction_receipt_sha256':sha256(INV/'ECG_EXTRACTION_COMPLETE.json'),
       'workers':4,'prefetch':16,'normalization_fit':False,'original_quality_rule_unchanged':True,'no_archive_rescan':True,
       'v1_process_stopped':25244,'v1_preserved_directory':str(ROOT/'attempt_v1'),
       'validation':'First1000 admission groups replayed sequentially using identical V1 body; compare all choices/rejections and normalized tensor SHA to ordered parallel result. Original V1 progress recorded987 selected in first1000.'}
 write(INV/'ECG_PREPARATION_V2_LOCK.json',plan)

def process_group_factory(c,files):
 lookup=files.set_index('relative_path');ecg=ECGPreprocessor()
 def process_group(group):
  rows=[];chosen=None;arr=None
  for r in group.itertuples(index=False):
   info={'hadm_id':int(r.hadm_id),'subject_id':int(r.subject_id),'ecg_study_id':int(r.ecg_study_id),'ecg_path':r.ecg_path,'ecg_time':r.ecg_time}
   if chosen is not None:
    rows.append({**info,'status':'not_read_after_earlier_quality_pass'});continue
   hea=lookup.loc[r.ecg_path+'.hea'];dat=lookup.loc[r.ecg_path+'.dat'];hp=Path(hea.local_path);dp=Path(dat.local_path)
   if hp.parent!=dp.parent:raise ValueError('Companion files do not share directory; preserve V1 same-source preparation before concurrency')
   if sha256(hp)!=hea.sha256 or sha256(dp)!=dat.sha256:raise ValueError('WFDB bytes changed after extraction')
   output,audit=ecg.read(hp.with_suffix(''),study_id=r.ecg_study_id,subject_id=r.subject_id,ecg_time=r.ecg_time)
   rows.append({**info,'status':'selected' if output is not None else 'hard_quality_rejected','finite':audit['finite'],
                'all_zero_leads':json.dumps(audit['all_zero_leads']),'original_length':audit['original_length'],
                'cropped_points_per_lead':audit['cropped_points_per_lead'],'padded_points_per_lead':audit['padded_points_per_lead'],
                'reason':audit.get('reason','')})
   if output is not None:
    chosen=r._asdict();chosen.update(local_record_path=str(hp.with_suffix('')),normalized_shape='12x5000',ecg_quality_pass=True,
                                     cropped_points_per_lead=audit['cropped_points_per_lead'],padded_points_per_lead=audit['padded_points_per_lead'])
    arr=output
  return rows,chosen,arr
 return process_group

def signature(value):
 rows,chosen,arr=value
 return {'quality_records':rows,'selected':chosen,'array_sha256':None if arr is None else hashlib.sha256(arr.tobytes()).hexdigest()}

def run():
 main()
 c=v1.load_candidates();files=pd.read_parquet(DATA/'ecg_source_files.parquet');groups=[g for _,g in c.groupby('hadm_id',sort=False)]
 processor=process_group_factory(c,files)
 # Sequential replay of exactly V1 source functions, not a claim of preserved RAM output.
 start=time.perf_counter();serial=[];few_arrays={}
 for i,g in enumerate(groups[:1000]):
  value=processor(g);serial.append(signature(value))
  if i<5 and value[2] is not None:few_arrays[i]=value[2].copy()
 serial_count=sum(x['selected'] is not None for x in serial)
 assert serial_count==987,'Sequential replay differs from V1 first1000 progress record'
 parallel=[];maxerr=0.
 for i,value in ordered_prefetch(lambda i:processor(groups[i]),range(1000),workers=4,prefetch=16):
  sig=signature(value);assert sig==serial[i],f'Parallel quality/tensor differs at group{i}'
  parallel.append(sig)
  if i in few_arrays:
   maxerr=max(maxerr,float(np.max(np.abs(few_arrays[i]-value[2]))));assert np.array_equal(few_arrays[i],value[2])
 write(INV/'ECG_V1_V2_EQUIVALENCE.json',{'status':'PASS','groups':1000,'selected':serial_count,'same_quality_decisions':True,
       'all_normalized_tensor_sha_equal':True,'elementwise_array_examples':len(few_arrays),'max_abs_error':maxerr,
       'seconds':time.perf_counter()-start,'v1_history_scope':'V1 only preserved aggregate progress; exact per-case V1 body was replayed sequentially now, not claimed as previously saved outputs'})
 pd.DataFrame([row for x in serial for row in x['quality_records']]).to_parquet(ROOT/'attempt_v1/first1000_sequential_replay_quality.parquet',index=False)
 emit('v1_v2_equivalence_pass',groups=1000,selected=serial_count,max_abs_error=maxerr)
 # Full ordered quality pass. Keep all normalized accepted arrays on disk in
 # admission-group order to avoid a second WFDB decoding pass. This is cache I/O only.
 maxbytes=len(groups)*12*5000*4
 usecache=maxbytes<=10*1024**3 and shutil.disk_usage(ROOT).free-maxbytes>=v1.HEADROOM
 partial=DATA/'ecg_selected_5000.partial.npy'
 if partial.exists():raise FileExistsError('Existing partial array must be retained and investigated')
 cache=np.lib.format.open_memmap(partial,mode='w+',dtype='float32',shape=(len(groups),12,5000)) if usecache else None
 rows=[];selected=[];start=time.perf_counter()
 for i,value in ordered_prefetch(lambda i:processor(groups[i]),range(len(groups)),workers=4,prefetch=16):
  q,chosen,arr=value;rows.extend(q)
  if chosen is not None:
   if cache is not None:
    cache[len(selected)]=arr;chosen['normalized_row']=len(selected)
   selected.append(chosen)
  if (i+1)%1000==0:emit('quality_v2_progress',admissions=i+1,selected=len(selected),seconds=time.perf_counter()-start)
 q=pd.DataFrame(rows);s=pd.DataFrame(selected)
 s=s.sort_values(['subject_id','hadm_id']).reset_index(drop=True);s['ecg_processed_row']=np.arange(len(s))
 if cache is not None:
  cache.flush();del cache
  final=DATA/'ecg_selected_5000.npy'
  if final.exists():raise FileExistsError('Completed normalized ECG cache exists')
  # Preserve allocated row count in header; only normalized_row-selected rows
  # are populated. No unselected/padded row can be read without an explicit map.
  os.rename(partial,final)
  cache_info={'path':str(final),'allocated_rows':len(groups),'populated_rows':len(s),'row_column':'normalized_row',
              'shape':[len(groups),12,5000],'unused_rows_never_model_inputs':True,'sha256':sha256(final)}
 else:cache_info=None
 q.to_parquet(DATA/'ecg_quality_records.parquet',index=False);s.to_parquet(DATA/'ecg_selected.parquet',index=False)
 q[q.status.eq('hard_quality_rejected')].to_csv(DATA/'ecg_rejected_records.csv',index=False)
 missing=sorted(set(c.hadm_id)-set(s.hadm_id))
 pd.DataFrame({'hadm_id':missing,'reason':'all_0_24h_candidates_fail_original_quality'}).to_csv(DATA/'ecg_no_usable_admissions.csv',index=False)
 receipt={'status':'PASS','version':2,'candidate_sha256':sha256(v1.CANDIDATES),'candidate_rows':len(c),
          'admissions_with_candidates':int(c.hadm_id.nunique()),'selected_admissions':len(s),
          'hard_quality_rejected_records':int(q.status.eq('hard_quality_rejected').sum()),
          'not_read_after_earlier_quality_pass':int(q.status.eq('not_read_after_earlier_quality_pass').sum()),
          'no_usable_ecg_admissions':len(missing),'normalized_cache_written':usecache,'cache':cache_info,
          'selected_sha256':sha256(DATA/'ecg_selected.parquet'),'quality_sha256':sha256(DATA/'ecg_quality_records.parquet'),
          'elapsed_seconds':time.perf_counter()-start,'workers':4,'prefetch':16,'model_inference_performed':False,'training_performed':False,'labels_accessed':False,
          'source_files_manifest_sha256':sha256(DATA/'ecg_source_files.parquet'),
          'equivalence_receipt_sha256':sha256(INV/'ECG_V1_V2_EQUIVALENCE.json')}
 write(INV/'ECG_SELECTION_COMPLETE.json',receipt);emit('quality_v2_complete',**receipt)
if __name__=='__main__':
 try:run()
 except Exception:
  write(INV/'ECG_PREPARATION_V2_FAILURE.json',{'status':'STOPPED','traceback':traceback.format_exc()})
  raise
