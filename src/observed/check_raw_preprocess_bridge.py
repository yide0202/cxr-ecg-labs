"""Preprocessing-only equivalence checks; no model, prediction, or outcome access."""
from pathlib import Path
import os, sys, json, zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
for key,name in [('TEMP','tmp'),('TMP','tmp'),('MPLCONFIGDIR','mpl'),('TORCH_HOME','torch')]:
 p=ROOT/'runtime'/name;p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
import numpy as np
import pandas as pd
import torch
from types import SimpleNamespace
import raw_preprocess_bridge as b

def write(name,obj):
 p=ROOT/'inventory'/name
 p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
 torch.set_num_threads(2)
 before=b.source_manifest()
 write('PREPROCESS_SOURCE_HASHES.json',{'sources':before,'bridge_sha256':b.sha256(Path(b.__file__))})
 records=[]
 s=b.BASE/'supplementary_validation_cxr_early_v1'
 mapping=pd.read_csv(s/'prepared/cxr_decode.csv',usecols=['candidate_row','hadm_id','cxr_path','success'])
 assert len(mapping)==4345 and mapping.candidate_row.is_unique and mapping.hadm_id.is_unique
 cache=np.load(s/'prepared/cxr_candidates.npy',mmap_mode='r')
 cxr=b.CXRPreprocessor()
 for prefix in ['p10','p14','p19']:
  row=mapping[mapping.cxr_path.str.startswith('files/'+prefix+'/')].iloc[0]
  folder=Path(r'F:\mimic-cxr-jpg_2.0.0\files_P10-P12') if prefix in ['p10','p11'] else Path(r'G:\files_P13-P19')
  with zipfile.ZipFile(folder/(prefix+'.zip')) as z:
   raw=z.read(row.cxr_path.removeprefix('files/'))
  actual,audit=cxr.read_jpg(raw);repeat,_=cxr.read_jpg(raw)
  expected=cache[int(row.candidate_row)]
  diff=float(np.max(np.abs(actual-expected)))
  records.append({'modality':'cxr','hadm_id':int(row.hadm_id),'candidate_row':int(row.candidate_row),
                  'cxr_path':row.cxr_path,'raw_sha256':__import__('hashlib').sha256(raw).hexdigest(),
                  'reference_path':str(s/'prepared/cxr_candidates.npy'),'max_abs_error':diff,
                  'bitwise_equal':bool(np.array_equal(actual,expected)),
                  'repeat_bitwise_equal':bool(np.array_equal(actual,repeat)),**audit})
  assert np.array_equal(actual,expected) and np.array_equal(actual,repeat)
 # Frozen selected Labs inputs in their saved admission order: no outcomes read.
 order=pd.read_parquet(s/'data/cohort.parquet',columns=['hadm_id']).hadm_id.tolist()
 selected=pd.read_parquet(s/'data/labs_selected.parquet',columns=['hadm_id','itemid','harmonized_value'])
 labs=b.LabsPreprocessor();a,audit=labs.transform(selected,order)
 expected=np.load(s/'data/labs.npy',mmap_mode='r')
 records.append({'modality':'labs','rows':len(order),'max_abs_error':float(np.max(np.abs(a-expected))),
                 'bitwise_equal':bool(np.array_equal(a,expected)),'input_columns':['hadm_id','itemid','harmonized_value'],
                 'reference_path':str(s/'data/labs.npy'),'fit_performed':False})
 assert np.array_equal(a,expected)
 # Synthetic edge cases test original reorder/crop/pad/hard-quality behavior.
 ecg=b.ECGPreprocessor();rng=np.random.default_rng(9701)
 names=['I','II','III','aVR','aVF','aVL','V1','V2','V3','V4','V5','V6']
 for length in [4800,5000,5200]:
  record=SimpleNamespace(units=['mV']*12,sig_name=names,p_signal=rng.normal(0,.1,(length,12)).astype('float32'),fs=500,sig_len=length)
  output,audit=ecg.transform_record(record)
  permutation=[names.index(n) for n in b.ORDER]
  physical=record.p_signal[:,permutation].T.copy()
  expected=np.pad(physical,((0,0),(0,max(0,5000-length))),constant_values=0)[:,:5000]
  expected=np.ascontiguousarray(ecg.scaler.transform(expected.T.astype(np.float64)).T,dtype=np.float32)
  records.append({'modality':'ecg_synthetic','length':length,'max_abs_error':float(np.max(np.abs(output-expected))),**audit})
  assert np.array_equal(output,expected)
 for failure in ['nan','zero_lead']:
  record=SimpleNamespace(units=['mV']*12,sig_name=names,p_signal=rng.normal(0,.1,(5000,12)).astype('float32'),fs=500,sig_len=5000)
  if failure=='nan':record.p_signal[100,1]=np.nan
  else:record.p_signal[:,1]=0
  output,audit=ecg.transform_record(record)
  assert output is None and not audit['quality_pass']
  records.append({'modality':'ecg_synthetic','failure':failure,**audit})
 # Three newly copied header/dat samples: import/lead/scaling compatibility only.
 for hp in sorted((ROOT/'inventory/ecg_samples').rglob('*.hea')):
  import wfdb
  rp=hp.with_suffix('');r=wfdb.rdrecord(str(rp),physical=True,return_res=32)
  output,audit=ecg.read(rp,study_id=int(r.record_name),ecg_time=r.base_datetime)
  expected=ecg.normalize(ecg.ns['fixed_length'](ecg.ns['reorder'](r),r.fs)[0],ecg.scaler)
  assert output is not None and np.array_equal(output,expected)
  records.append({'modality':'ecg_raw_sample','record_path':str(rp),'max_abs_error':float(np.max(np.abs(output-expected))),
                  'comparison':'same original functions; not old supplementary waveform cache reproduction',**audit})
 # Exact original time gate: before/equal known storetime kept; later/unknown not used.
 item=labs.ids[0];anchor=pd.Timestamp('2200-01-02')
 win=pd.DataFrame({'hadm_id':[1]*4,'itemid':[item]*4,'harmonized_value':[1.,2.,3.,4.],
                   'hours_from_admit':[1.,2.,3.,4.],'charttime':[anchor-pd.Timedelta(hours=4-i) for i in range(4)],
                   'storetime':[anchor+pd.Timedelta(hours=1),pd.NaT,anchor,anchor-pd.Timedelta(hours=1)],
                   'labevent_id':[1,2,3,4]})
 check,selected=labs.select(win,pd.DataFrame({'hadm_id':[1],'analysis_anchor':[anchor]}))
 assert selected.labevent_id.tolist()==[3]
 records.append({'modality':'labs_synthetic_time_gate','eligible_labevents':check.loc[check.eligible,'labevent_id'].tolist(),
                 'selected_earliest_labevent':3,'late_and_missing_storetime_excluded':True})
 after=b.source_manifest();assert before==after
 result={'status':'PASS','scope':'preprocessing only; no encoder/model loaded; no label/metric/prediction accessed',
         'checks':records,'source_files_unchanged':True,
         'old_supplement_ECG_cache_exact_reproduction':'not performed: original 4337 source files absent from local partial extraction; requires targeted archive extraction after cohort selection',
         'old_supplement_CXR_mapping':'prepared/cxr_decode.csv explicit candidate_row/path; not unsorted candidate CSV row',
         'bridge_sha256':b.sha256(Path(b.__file__)),'check_code_sha256':b.sha256(Path(__file__))}
 write('PREPROCESS_BRIDGE_CHECK.json',result)
 print(json.dumps({'status':result['status'],'checks':len(records),'cxr_max_abs_error':max(x['max_abs_error'] for x in records if x['modality']=='cxr'),
                   'labs_max_abs_error':next(x['max_abs_error'] for x in records if x['modality']=='labs')},ensure_ascii=False))
if __name__=='__main__':main()
