"""Targeted raw-ECG extraction and unchanged supplementary quality selection.
No model, label, prediction or evaluation use. One sequential archive scan.
"""
from __future__ import annotations
import sys, os, json, time, hashlib, shutil, tarfile, traceback
from pathlib import Path, PurePosixPath
ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
for key,name in [('TEMP','tmp'),('TMP','tmp')]:
 p=ROOT/'runtime'/name;p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
import numpy as np
import pandas as pd
from isal import igzip
from raw_preprocess_bridge import ECGPreprocessor, sha256
DATA=ROOT/'data'; INV=ROOT/'inventory'; LOG=ROOT/'logs'
CANDIDATES=DATA/'ecg_records_0_24.parquet'
ARCHIVE=Path(r'E:\new topic1\00_raw_readonly\mimic-iv-ecg-1.0.tar.gz')
DEST=DATA/'raw_ecg'
OLD_ROOTS=[Path(r'E:\new topic1\03_processed\ecg\v1\source_wfdb'),Path(r'E:\new topic1\03_processed\ecg\v1\quality_resolution\source_wfdb')]
EXPECTED_ARCHIVE_SHA='a3d813970c2d5f9dfb1ba24836daceabd88440d222e8039662743557603e831b'
HEADROOM=30*1024**3

def write(path,value):
 path=Path(path)
 if not path.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Write outside new experiment root')
 path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def emit(event,**kw):
 line=json.dumps({'time':time.strftime('%Y-%m-%dT%H:%M:%S'),'event':event,**kw},ensure_ascii=False)
 print(line,flush=True)
 with (LOG/'ecg_targeted_preparation.jsonl').open('a',encoding='utf-8') as f:f.write(line+'\n')

class HashingInput:
 def __init__(self,handle):self.handle=handle;self.sha=hashlib.sha256();self.count=0
 def read(self,n=-1):
  data=self.handle.read(n);self.sha.update(data);self.count+=len(data);return data
 def readinto(self,buffer):
  data=self.read(len(buffer));buffer[:len(data)]=data;return len(data)
 def tell(self):return self.count

def target(rel):
 pp=PurePosixPath(rel)
 if pp.is_absolute() or '..' in pp.parts or not rel.startswith('files/') or pp.suffix not in ['.hea','.dat']:
  raise ValueError('Unsafe ECG target '+rel)
 p=DEST.joinpath(*pp.parts).resolve()
 if not p.is_relative_to(DEST.resolve()):raise ValueError('Target escape')
 return p

def load_candidates():
 c=pd.read_parquet(CANDIDATES)
 required=['subject_id','hadm_id','ecg_study_id','ecg_time','ecg_path','admittime','t0']
 if not all(x in c for x in required):raise ValueError('Candidate schema differs')
 if c.duplicated(['hadm_id','ecg_study_id']).any():raise ValueError('Duplicate candidate admission/study')
 for key in ['ecg_time','admittime','t0']:c[key]=pd.to_datetime(c[key])
 if not (c.ecg_time.ge(c.admittime)&c.ecg_time.le(c.t0)).all():raise ValueError('ECG candidate outside fixed window')
 if not ((c.t0-c.admittime)==pd.Timedelta(hours=24)).all():raise ValueError('Candidate anchor not fixed24')
 return c.sort_values(['hadm_id','ecg_time','ecg_study_id'],kind='stable').reset_index(drop=True)

def prepare(c):
 if (INV/'ECG_EXTRACTION_COMPLETE.json').exists():
  receipt=json.loads((INV/'ECG_EXTRACTION_COMPLETE.json').read_text())
  if receipt['candidate_sha256']!=sha256(CANDIDATES):raise ValueError('Candidates changed since extraction')
  f=pd.read_parquet(DATA/'ecg_source_files.parquet')
  for r in f.itertuples():
   if Path(r.local_path).stat().st_size!=r.bytes:raise ValueError('Reused source size mismatch')
  emit('reusing_completed_targeted_extraction',files=len(f));return f
 needed={p+ext for p in c.ecg_path.unique() for ext in ['.hea','.dat']}
 files=[];missing=set()
 for rel in sorted(needed):
  target(rel)
  found=next((root/rel for root in OLD_ROOTS if (root/rel).is_file()),None)
  if found is None:missing.add(rel)
  else:files.append({'relative_path':rel,'local_path':str(found),'bytes':found.stat().st_size,'sha256':sha256(found),'source':'existing_readonly_partial_extraction'})
 estimated=sum(120000 if rel.endswith('.dat') else 2048 for rel in missing)
 free=shutil.disk_usage(ROOT).free
 if free-estimated<HEADROOM:raise RuntimeError(f'Expected {estimated} bytes would violate 30GiB headroom; free={free}')
 DEST.mkdir(parents=True,exist_ok=True)
 plan={'candidate_sha256':sha256(CANDIDATES),'candidate_rows':len(c),'unique_ecg_paths':int(c.ecg_path.nunique()),'admissions':int(c.hadm_id.nunique()),
       'required_files':len(needed),'existing_readonly_files':len(files),'to_extract_files':len(missing),'estimated_output_bytes':estimated,
       'free_bytes_at_start':free,'minimum_free_bytes':HEADROOM,'archive':str(ARCHIVE),'expected_archive_sha256':EXPECTED_ARCHIVE_SHA,
       'quality_rule':'original supplementary: finite and no all-zero lead after canonical reorder/fixed5000; mV and500Hz; train normalization unchanged',
       'later_candidate_policy':'extract all candidates once; decode chronological candidates only until first quality pass per admission',
       'script_sha256':sha256(Path(__file__)),'bridge_sha256':sha256(Path(__file__).with_name('raw_preprocess_bridge.py'))}
 write(INV/'ECG_TARGETED_PREPARATION_PLAN.json',plan)
 emit('extract_start',**{k:plan[k] for k in ['candidate_rows','unique_ecg_paths','admissions','existing_readonly_files','to_extract_files','estimated_output_bytes']})
 start=time.perf_counter();last=start;seen=set();count=0;bytes_written=0;stat_before=ARCHIVE.stat()
 with ARCHIVE.open('rb') as raw:
  hashed=HashingInput(raw)
  with igzip.IGzipFile(fileobj=hashed,mode='rb') as decomp:
   with tarfile.open(fileobj=decomp,mode='r|',bufsize=1024*1024) as tar:
    for member in tar:
     count+=1
     if count%512==0:tar.members.clear()
     rel=member.name.removeprefix('mimic-iv-ecg-1.0/')
     if rel in missing:
      if rel in seen or not member.isfile() or member.size<=0 or member.size>64*1024*1024:raise ValueError('Invalid target member '+member.name)
      if shutil.disk_usage(ROOT).free-member.size<HEADROOM:raise RuntimeError('30GiB disk headroom reached')
      payload=tar.extractfile(member).read()
      if len(payload)!=member.size:raise ValueError('Truncated target '+rel)
      p=target(rel);h=hashlib.sha256(payload).hexdigest()
      if p.exists():
       if sha256(p)!=h:raise ValueError('Existing extracted bytes differ '+rel)
      else:
       p.parent.mkdir(parents=True,exist_ok=True)
       with p.open('xb') as f:f.write(payload)
       bytes_written+=len(payload)
      files.append({'relative_path':rel,'local_path':str(p),'bytes':len(payload),'sha256':h,'source':'mounted_archive_targeted_copy'})
      seen.add(rel)
     now=time.perf_counter()
     if now-last>=60:
      emit('extract_progress',members=count,files_extracted=len(seen),files_target=len(missing),compressed_GiB=hashed.count/1024**3,seconds=now-start)
      last=now
   # Finish gzip trailer and any compressed source bytes for full archive digest.
   while decomp.read(8*1024*1024):pass
  while hashed.read(8*1024*1024):pass
  actual=hashed.sha.hexdigest();compressed=hashed.count
 if actual!=EXPECTED_ARCHIVE_SHA:raise ValueError('Mounted ECG archive SHA differs from historical source identity')
 stat_after=ARCHIVE.stat()
 if (stat_before.st_size,stat_before.st_mtime_ns)!=(stat_after.st_size,stat_after.st_mtime_ns):raise ValueError('Archive changed during extraction')
 if seen!=missing:raise ValueError('Missing ECG targets: '+repr(sorted(missing-seen)[:20]))
 f=pd.DataFrame(files).sort_values('relative_path')
 assert len(f)==len(needed) and f.relative_path.is_unique
 f.to_parquet(DATA/'ecg_source_files.parquet',index=False)
 result={**plan,'status':'PASS','archive_sha256':actual,'archive_compressed_bytes_read':compressed,'archive_members_scanned':count,
         'files_present':len(f),'new_bytes_written':bytes_written,'elapsed_seconds':time.perf_counter()-start,
         'source_files_sha256':sha256(DATA/'ecg_source_files.parquet')}
 write(INV/'ECG_EXTRACTION_COMPLETE.json',result);emit('extract_complete',files=len(f),seconds=result['elapsed_seconds'],archive_sha256=actual)
 return f

def select(c,files):
 if (INV/'ECG_SELECTION_COMPLETE.json').exists():raise FileExistsError('Selection already complete; do not overwrite')
 ecg=ECGPreprocessor();lookup=files.set_index('relative_path');rows=[];selected=[];start=time.perf_counter()
 for n,(hadm,group) in enumerate(c.groupby('hadm_id',sort=False)):
  chosen=False
  for r in group.itertuples(index=False):
   info={'hadm_id':int(r.hadm_id),'subject_id':int(r.subject_id),'ecg_study_id':int(r.ecg_study_id),'ecg_path':r.ecg_path,'ecg_time':r.ecg_time}
   if chosen:
    rows.append({**info,'status':'not_read_after_earlier_quality_pass'});continue
   hea=lookup.loc[r.ecg_path+'.hea'];dat=lookup.loc[r.ecg_path+'.dat'];hp=Path(hea.local_path);dp=Path(dat.local_path)
   # WFDB companion files must share a directory. If partial reuse split the pair,
   # copy only that pair into this new root, preserving and checking bytes.
   if hp.parent!=dp.parent:
    for rel,source in [(r.ecg_path+'.hea',hp),(r.ecg_path+'.dat',dp)]:
     dest=target(rel)
     if not dest.exists():
      dest.parent.mkdir(parents=True,exist_ok=True)
      with source.open('rb') as src,dest.open('xb') as out:shutil.copyfileobj(src,out)
     if sha256(dest)!=sha256(source):raise ValueError('Companion copy mismatch')
    hp=target(r.ecg_path+'.hea');dp=target(r.ecg_path+'.dat')
   if sha256(hp)!=hea.sha256 or sha256(dp)!=dat.sha256:raise ValueError('WFDB bytes changed after extraction')
   output,audit=ecg.read(hp.with_suffix(''),study_id=r.ecg_study_id,subject_id=r.subject_id,ecg_time=r.ecg_time)
   flat={**info,'status':'selected' if output is not None else 'hard_quality_rejected',
         'finite':audit['finite'],'all_zero_leads':json.dumps(audit['all_zero_leads']),
         'original_length':audit['original_length'],'cropped_points_per_lead':audit['cropped_points_per_lead'],
         'padded_points_per_lead':audit['padded_points_per_lead'],'reason':audit.get('reason','')}
   rows.append(flat)
   if output is not None:
    chosen=True;d=r._asdict();d.update(local_record_path=str(hp.with_suffix('')),normalized_shape='12x5000',ecg_quality_pass=True,
                                     cropped_points_per_lead=audit['cropped_points_per_lead'],padded_points_per_lead=audit['padded_points_per_lead'])
    selected.append(d)
  if (n+1)%1000==0:emit('quality_progress',admissions=n+1,selected=len(selected),seconds=time.perf_counter()-start)
 q=pd.DataFrame(rows);s=pd.DataFrame(selected)
 if len(s):
  s=s.sort_values(['subject_id','hadm_id']).reset_index(drop=True);s['ecg_processed_row']=np.arange(len(s))
 q.to_parquet(DATA/'ecg_quality_records.parquet',index=False);s.to_parquet(DATA/'ecg_selected.parquet',index=False)
 q[q.status.eq('hard_quality_rejected')].to_csv(DATA/'ecg_rejected_records.csv',index=False)
 missing=sorted(set(c.hadm_id)-set(s.hadm_id if len(s) else []))
 pd.DataFrame({'hadm_id':missing,'reason':'all_0_24h_candidates_fail_original_quality'}).to_csv(DATA/'ecg_no_usable_admissions.csv',index=False)
 total_bytes=len(s)*12*5000*4
 # Keep source waveform+row mapping if tensor would exceed10GiB or headroom.
 cache_written=False
 if total_bytes<=10*1024**3 and shutil.disk_usage(ROOT).free-total_bytes>=HEADROOM:
  p=DATA/'ecg_selected_5000.npy'
  if p.exists():raise FileExistsError('New normalized ECG cache already exists')
  arr=np.lib.format.open_memmap(p,mode='w+',dtype='float32',shape=(len(s),12,5000))
  for i,r in enumerate(s.itertuples(index=False)):
   arr[i],audit=ecg.read(r.local_record_path,study_id=r.ecg_study_id,subject_id=r.subject_id,ecg_time=r.ecg_time)
   assert audit['quality_pass']
  arr.flush();del arr;cache_written=True
  s['normalized_row']=np.arange(len(s));s.to_parquet(DATA/'ecg_selected.parquet',index=False)
 receipt={'status':'PASS','candidate_sha256':sha256(CANDIDATES),'candidate_rows':len(c),'admissions_with_candidates':int(c.hadm_id.nunique()),
          'selected_admissions':len(s),'hard_quality_rejected_records':int(q.status.eq('hard_quality_rejected').sum()),
          'not_read_after_earlier_quality_pass':int(q.status.eq('not_read_after_earlier_quality_pass').sum()),
          'no_usable_ecg_admissions':len(missing),'normalized_cache_bytes_if_written':total_bytes,'normalized_cache_written':cache_written,
          'cache_policy':'if >10GiB or would break30GiB headroom, retain original local_record_path plus ecg_processed_row for later batch encoding',
          'selected_sha256':sha256(DATA/'ecg_selected.parquet'),'quality_sha256':sha256(DATA/'ecg_quality_records.parquet'),
          'elapsed_seconds':time.perf_counter()-start,'model_inference_performed':False,'training_performed':False,'labels_accessed':False}
 write(INV/'ECG_SELECTION_COMPLETE.json',receipt);emit('quality_complete',**receipt)

def main():
 LOG.mkdir(exist_ok=True)
 c=load_candidates();files=prepare(c);select(c,files)
if __name__=='__main__':
 try:main()
 except Exception:
  write(INV/'ECG_PREPARATION_FAILURE.json',{'status':'STOPPED','traceback':traceback.format_exc(),'time':time.strftime('%Y-%m-%dT%H:%M:%S')})
  raise
